"""Inference-only low-rank projections backed by native grouped integer GEMM."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from .shared_inputs import _current as _shared_scope


class NativeInt4Linear(nn.Module):
    """Keep the two-branch quantization contract without dense weight caches.

    ``numerical_mode`` distinguishes the native QAT model's BF16/FP16 branch
    boundaries from the retained packed model's FP32 accumulation contract.
    Both modes use integer GEMM for every quantized projection.
    """

    integer_backend = True
    rotations_fused = True
    group_size = 32

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        bits: int,
        numerical_mode: str,
        parts: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
        smoothing: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        group_size: int = 32,
    ):
        super().__init__()
        from twinquant.kernels.projection import PackedProjection

        operands = PackedProjection(in_features, out_features, rank, bits,
                                    numerical_mode, parts, smoothing, bias, group_size)
        self.in_features, self.out_features, self.rank = int(in_features), int(out_features), int(rank)
        self.weight_bits = self.activation_bits = self.hidden_bits = int(bits)
        self.packed_weight_bits = int(bits)
        self.numerical_mode = numerical_mode
        self.group_size = self.activation_group_size = self.hidden_group_size = group_size
        for part, (packed, scales) in operands.parts.items():
            self.register_buffer(part + "_qweight", packed)
            self.register_buffer(part + "_scales", scales)
        self.register_buffer("smoothing", operands.smoothing)
        self.register_buffer("bias", operands.bias)
        self.eval()

    def _apply(self, fn, recurse=True):
        # A model-wide BF16 cast must not round the saved FP16 scales or FP32
        # smoothing values. Preserve their values, following only device moves.
        preserved = {
            name: value
            for name, value in self._buffers.items()
            if value is not None and (name.endswith("_scales") or name in ("smoothing", "bias"))
        }
        super()._apply(fn, recurse=recurse)
        for name, original in preserved.items():
            setattr(self, name, original.to(device=getattr(self, name).device))
        return self

    def specification(self):
        return {
            "in_features": self.in_features,
            "out_features": self.out_features,
            "rank": self.rank,
            "bits": self.weight_bits,
            "numerical_mode": self.numerical_mode,
            **({"group_size": self.group_size} if self.group_size != 32 else {}),
        }

    @classmethod
    def from_state(cls, specification, state, *, prefix=""):
        return cls(
            **specification,
            parts={
                part: (state[prefix + part + "_qweight"], state[prefix + part + "_scales"])
                for part in ("l1r", "rtl2", "e")
            },
            smoothing=state.get(prefix + "smoothing"),
            bias=state.get(prefix + "bias"),
        )

    def storage_nbytes(self):
        return sum(value.numel() * value.element_size() for value in self.buffers())

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, bits={self.weight_bits}, group_size={self.group_size}, "
            f"numerical_mode={self.numerical_mode}"
        )

    def _check_input(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError("Input width does not match the integer projection")
        if x.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError("Native integer projections require FP16 or BF16 activations")
        if self.training or (torch.is_grad_enabled() and x.requires_grad):
            raise RuntimeError("Native integer projections support frozen inference only")

    def forward(self, x):
        from twinquant.kernels.projection import integer_forward
        self._check_input(x)
        scope = _shared_scope.get()
        if scope is not None and not (type(x) is torch.Tensor and x.is_cuda
                                      and x.numel() <= 128 * self.in_features):
            quantized = scope.quantize(self, x)
            if quantized is not None:
                return self._forward_shared(x, scope, quantized)
        return integer_forward(
            x, in_features=self.in_features, out_features=self.out_features,
            rank=self.rank, bits=self.weight_bits, numerical_mode=self.numerical_mode,
            parts={"l1r": (self.l1r_qweight, self.l1r_scales),
                   "rtl2": (self.rtl2_qweight, self.rtl2_scales),
                   "e": (self.e_qweight, self.e_scales)},
            smoothing=self.smoothing, bias=self.bias, group_size=self.group_size,
        )

    def _forward_shared(self, x, scope, quantized):
        from twinquant.kernels.projection import _shared_integer_forward

        hidden = scope.hidden(self, x, quantized)
        return _shared_integer_forward(
            x, quantized=quantized, hidden=hidden,
            in_features=self.in_features, out_features=self.out_features,
            rank=self.rank, bits=self.weight_bits, numerical_mode=self.numerical_mode,
            parts={"l1r": (self.l1r_qweight, self.l1r_scales),
                   "rtl2": (self.rtl2_qweight, self.rtl2_scales),
                   "e": (self.e_qweight, self.e_scales)},
            bias=self.bias, group_size=self.group_size,
        )

    def forward_unfused(self, x):
        """Separate integer stages for numerical validation, never floating QDQ."""
        from twinquant.kernels.runtime import grouped_gemm, quantize_pack

        self._check_input(x)
        bits = self.weight_bits
        xq, xs = quantize_pack(x, bits=bits, smoothing=self.smoothing, group_size=self.group_size)
        hidden = grouped_gemm(
            xq, xs, self.rtl2_qweight, self.rtl2_scales,
            bits=bits, n=self.rank, k=self.in_features, group_size=self.group_size,
            output_dtype=x.dtype if self.numerical_mode == "qwen" else torch.float16,
        ).half()
        hq, hs = quantize_pack(hidden, bits=bits, group_size=self.group_size)
        lowrank = grouped_gemm(
            hq, hs, self.l1r_qweight, self.l1r_scales,
            bits=bits, n=self.out_features, k=self.rank, group_size=self.group_size,
            output_dtype=torch.float16 if self.numerical_mode == "qwen" else torch.float32,
        )
        residual = grouped_gemm(
            xq, xs, self.e_qweight, self.e_scales,
            bits=bits, n=self.out_features, k=self.in_features, group_size=self.group_size,
            output_dtype=x.dtype if self.numerical_mode == "qwen" else torch.float32,
        )
        output = lowrank.to(x.dtype) + residual if self.numerical_mode == "qwen" else lowrank + residual
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output.to(x.dtype).reshape(*x.shape[:-1], self.out_features)
