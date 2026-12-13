"""Graph-safe inference experts using shared integer CUDA operators."""
import torch
from twinquant.adapters.moe import Experts
from twinquant.inference.linear import NativeInt4Linear
from twinquant.kernels.moe import extension
from twinquant.kernels.runtime import _device, quantize_pack

class GroupedExperts(Experts):
    """Preserve checkpoint names while replacing the Python expert loop.

    Runtime descriptors contain device pointers and are rebuilt after device
    moves. They are never serialized. Temporary storage scales with routed
    tokens plus bounded tile padding, rather than experts times token count.
    """

    chunk_tokens = 8192
    fuse_activation = None

    def __init__(self, experts):
        super().__init__(experts)
        self.register_buffer("_descriptors", None, persistent=False)

    def _apply(self, fn, recurse=True):
        self._descriptors = None
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._descriptors = None
        return super()._load_from_state_dict(*args, **kwargs)

    @torch.no_grad()
    def prepare(self):
        first = self[0].gate_proj
        if not isinstance(first, NativeInt4Linear) or not first.e_qweight.is_cuda:
            raise ValueError("Grouped experts require materialized CUDA integer projections")
        device = first.e_qweight.device
        _device(device.index)
        extension()
        rows = []
        self.hidden, self.intermediate, self.rank = first.in_features, first.out_features, first.rank
        self.down_bits = self[0].down_proj.weight_bits
        self.native = first.numerical_mode == "qwen"
        if any(width % 32 for width in (self.hidden, self.intermediate, self.rank)):
            raise ValueError("Grouped expert widths must be divisible by 32")
        for expert in self:
            row = []
            for name in ("gate_proj", "up_proj", "down_proj"):
                module = getattr(expert, name)
                down = name == "down_proj"
                expected = (self.intermediate, self.hidden) if down else (self.hidden, self.intermediate)
                if (
                    not isinstance(module, NativeInt4Linear)
                    or (module.in_features, module.out_features) != expected
                    or module.rank != self.rank
                    or module.weight_bits != (self.down_bits if down else 4)
                    or module.numerical_mode != first.numerical_mode
                    or any(t.device != device for t in module.buffers())
                ):
                    raise ValueError("Grouped experts must share shapes, arithmetic and device")
                if down:
                    if module.smoothing is not None:
                        raise ValueError("Grouped down projections cannot have input smoothing")
                elif (module.smoothing is None) != (first.smoothing is None) or (
                    module.smoothing is not None and not torch.equal(module.smoothing, first.smoothing)
                ):
                    raise ValueError("Gate and up projections must share input smoothing")
                row.append([
                    module.e_qweight.data_ptr(), module.e_scales.data_ptr(),
                    module.rtl2_qweight.data_ptr(), module.rtl2_scales.data_ptr(),
                    module.l1r_qweight.data_ptr(), module.l1r_scales.data_ptr(),
                    0 if module.bias is None else module.bias.data_ptr(),
                ])
            rows.append(row)
        self._descriptors = torch.tensor(rows, dtype=torch.int64, device=device)
        return self

    def forward(self, inputs, indices, weights):
        self[0].gate_proj._check_input(inputs)
        if self._descriptors is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Prepare grouped expert descriptors before graph capture")
            self.prepare()
        if not inputs.shape[0]:
            return torch.empty_like(inputs)
        outputs = []
        for start in range(0, inputs.shape[0], self.chunk_tokens):
            stop = start + self.chunk_tokens
            chunk = inputs[start:stop]
            xq, xs = quantize_pack(chunk, smoothing=self[0].gate_proj.smoothing)
            # Small routed batches benefit from the fused activation path.
            # Larger tiles keep gate/up CTAs independent for more parallelism.
            fused = chunk.shape[0] <= 128 if self.fuse_activation is None else self.fuse_activation
            outputs.append(extension().experts(
                xq, xs, indices[start:stop].contiguous(), weights[start:stop].contiguous(),
                self._descriptors, self.hidden, self.intermediate, self.rank, self.down_bits, self.native, fused,
            ))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def install_grouped_experts(model):
    """Enable only fully materialized MoE models; dense models are unchanged."""
    if model.config.model_type != "qwen3_moe":
        return model
    for layer in model.model.layers:
        if not isinstance(layer.mlp.experts, GroupedExperts):
            layer.mlp.experts = GroupedExperts(layer.mlp.experts).eval()
    return model
