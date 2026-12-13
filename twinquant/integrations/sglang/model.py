"""Packed dense decoder with explicit TwinQuant numerical boundaries.

There is no scheduler, KV allocator, or floating replacement for integer projections.
"""
import torch
from torch import nn
from torch.nn import functional as F

from twinquant.inference.model import FrozenRotation
from .shared_projection import qkv_candidate_eligible


class State:
    def __init__(self, tensors, device, dtype):
        self.tensors = dict(tensors)
        self.device, self.dtype = device, dtype

    def take(self, name, shape, dtype=None):
        value = self.tensors.pop(name)
        if tuple(value.shape) != tuple(shape) or value.dtype != (dtype or self.dtype):
            raise ValueError(f"Invalid tensor shape/dtype: {name}")
        return value.to(self.device)

    def finish(self):
        if self.tensors:
            raise ValueError(f"Unexpected checkpoint tensors: {sorted(self.tensors)}")


class RMSNorm(nn.Module):
    def __init__(self, weight, eps, *, weight_multiply_fp32=False):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.variance_epsilon = eps
        self.weight_multiply_fp32 = weight_multiply_fp32
        self.rowwise = False

    def forward(self, value):
        if self.rowwise:
            from twinquant.kernels.row_norm import row_norm
            return row_norm(value, self.weight, self.variance_epsilon)
        fp32 = value.float()
        normalized = fp32 * torch.rsqrt(fp32.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        if self.weight_multiply_fp32:
            return (self.weight.float() * normalized).to(value.dtype)
        return self.weight * normalized.to(value.dtype)


class RotatedLMHead(nn.Module):
    """Apply the saved inverse rotation to the actual head rows, as native does."""
    def __init__(self, original, rotation):
        super().__init__()
        self.weight, self.bias = original.weight, original.bias
        self.in_features, self.out_features = original.in_features, original.out_features
        self.input_rotation = rotation

    def prepare_hidden(self, hidden):
        return self.input_rotation(hidden, transpose=True)

    def forward(self, hidden):
        return F.linear(self.prepare_hidden(hidden), self.weight, self.bias)


class SavedRoPE(nn.Module):
    def __init__(self, inv_freq, dtype, *, max_cached_positions=0):
        super().__init__()
        if inv_freq.ndim != 1 or inv_freq.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("Invalid saved RoPE frequencies")
        if not torch.isfinite(inv_freq).all() or not (inv_freq > 0).all():
            raise ValueError("Nonfinite or nonpositive saved RoPE frequencies")
        self.register_buffer("inv_freq", inv_freq)
        self.dtype = dtype
        cos, sin = None, None
        if max_cached_positions > 0 and inv_freq.is_cuda:
            pos = torch.arange(max_cached_positions, device=inv_freq.device, dtype=torch.int64)
            cos, sin = self._compute(pos)
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)

    def _compute(self, positions):
        with torch.autocast(device_type=positions.device.type, enabled=False):
            phase = self.inv_freq.float()[None, :, None] @ positions.float()[None, None, :]
            phase = phase.transpose(1, 2).squeeze(0)
            phase = torch.cat((phase, phase), dim=-1)
            return phase.cos().to(self.dtype)[:, None, :], phase.sin().to(self.dtype)[:, None, :]

    def forward(self, positions):
        if self.cos_cache is not None:
            return self.cos_cache[positions], self.sin_cache[positions]
        return self._compute(positions)


def rotate(value, cos, sin):
    first, second = value.chunk(2, dim=-1)
    return value * cos + torch.cat((-second, first), dim=-1) * sin


def projection(state, name, shape, specs, bias):
    width, height = shape
    if name in specs:
        spec = specs[name]
        keys = [name + "." + part + suffix
                for part in ("l1r", "rtl2", "e") for suffix in ("_qweight", "_scales")]
        keys += [name + "." + k for k in ("smoothing", "bias") if name + "." + k in state.tensors]
        tensors = {key: state.tensors.pop(key) for key in keys}
        for key, value in tensors.items():
            if key.endswith((".smoothing", ".bias")) and value.dtype != torch.float32:
                raise ValueError(f"Expected FP32 auxiliary projection tensor: {key}")
            if key.endswith("_scales") and (not torch.isfinite(value).all() or (value < 0).any()):
                raise ValueError(f"Invalid projection scales: {key}")
        from .projection import StageAIntegerLinear
        module = StageAIntegerLinear.from_state(spec, tensors, prefix=name + ".")
        module.workspace_role = name
        if (module.bias is not None) != bool(bias):
            raise ValueError(f"Projection bias disagrees with config: {name}")
        return module.to(state.device)
    with torch.device("meta"):
        module = nn.Linear(width, height, bias=bias)
    module.weight = nn.Parameter(state.take(name + ".weight", (height, width)), requires_grad=False)
    if bias:
        module.bias = nn.Parameter(state.take(name + ".bias", (height,)), requires_grad=False)
    return module


def radix_attention(**kwargs):
    from sglang.srt.layers.radix_attention import RadixAttention
    return RadixAttention(**kwargs)


class PackedAttention(nn.Module):
    def __init__(self, checkpoint, state, specs, layer_id, attention_factory):
        super().__init__()
        c = checkpoint.config
        self.heads, self.kv_heads, self.head_dim = (
            c["num_attention_heads"], c["num_key_value_heads"], checkpoint.head_dim
        )
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            path = "self_attn." + name
            setattr(self, name, projection(state, path, checkpoint.shapes[path], specs, c.get("attention_bias", False)))
        self.q_norm = self.k_norm = nn.Identity()
        if c["model_type"] == "qwen3":
            self.q_norm = RMSNorm(state.take("self_attn.q_norm.weight", (self.head_dim,)), c["rms_norm_eps"])
            self.k_norm = RMSNorm(state.take("self_attn.k_norm.weight", (self.head_dim,)), c["rms_norm_eps"])
        self.layer_id = layer_id
        self.shared_qkv = None
        self.adaptive_fast = False
        self.qk_norm_rope_calls = 0
        self.attn = attention_factory(
            num_heads=self.heads, head_dim=self.head_dim,
            scaling=self.head_dim ** -0.5, num_kv_heads=self.kv_heads,
            layer_id=layer_id,
        )

    def _finish_qkv(self, qvalue, kvalue, vvalue, embeddings, batch):
        rows = qvalue.shape[0]
        v = vvalue.view(rows, self.kv_heads, self.head_dim)
        cos, sin = embeddings
        if self.adaptive_fast and isinstance(self.q_norm, RMSNorm) and isinstance(self.k_norm, RMSNorm):
            from twinquant.kernels.row_norm import qk_norm_rope
            from twinquant.kernels.workspace import operator_role
            from .execution import CAPTURING
            with operator_role("self_attn.qk_norm_rope"):
                q, k = qk_norm_rope(
                    qvalue, kvalue, self.q_norm.weight, self.k_norm.weight, cos, sin,
                    heads=self.heads, kv_heads=self.kv_heads, head_dim=self.head_dim,
                    epsilon=self.q_norm.variance_epsilon,
                )
            self.qk_norm_rope_calls += int(not CAPTURING.get())
        else:
            q = self.q_norm(qvalue.view(rows, self.heads, self.head_dim))
            k = self.k_norm(kvalue.view(rows, self.kv_heads, self.head_dim))
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        output = self.attn(q.reshape(rows, -1), k, v, batch)
        return self.o_proj(output.reshape(rows, self.heads * self.head_dim))

    def forward_from_residual(self, x, norm, embeddings, batch):
        from twinquant.kernels.row_norm import rms_norm_quantize
        from twinquant.kernels.workspace import operator_role
        from .projection import scratch_rows
        rows = x.shape[0]
        branches = self.shared_qkv.modules
        limit = min(
            scratch_rows(m.in_features, m.out_features, m.rank, m.weight_bits, m.group_size, x.element_size())
            for m in branches
        )
        first = branches[0]
        if rows <= limit:
            with operator_role("self_attn.norm_quantize"):
                xq, xs = rms_norm_quantize(
                    x, norm.weight, norm.variance_epsilon,
                    bits=first.weight_bits, smoothing=first.smoothing, group_size=first.group_size,
                )
            qvalue, kvalue, vvalue = self.shared_qkv.forward_quantized(xq, xs, dtype=x.dtype)
        else:
            qvalue = x.new_empty((rows, branches[0].out_features))
            kvalue = x.new_empty((rows, branches[1].out_features))
            vvalue = x.new_empty((rows, branches[2].out_features))
            for start in range(0, rows, limit):
                chunk = x[start:start + limit]
                with operator_role("self_attn.norm_quantize"):
                    xq, xs = rms_norm_quantize(
                        chunk, norm.weight, norm.variance_epsilon,
                        bits=first.weight_bits, smoothing=first.smoothing, group_size=first.group_size,
                    )
                qc, kc, vc = self.shared_qkv.forward_quantized(xq, xs, dtype=x.dtype)
                qvalue[start:start + limit].copy_(qc)
                kvalue[start:start + limit].copy_(kc)
                vvalue[start:start + limit].copy_(vc)
        return self._finish_qkv(qvalue, kvalue, vvalue, embeddings, batch)

    def forward(self, x, embeddings, batch):
        rows = x.shape[0]
        if self.shared_qkv is not None and qkv_candidate_eligible(rows, adaptive=self.adaptive_fast):
            qvalue, kvalue, vvalue = self.shared_qkv(x)
        else:
            qvalue, kvalue, vvalue = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        return self._finish_qkv(qvalue, kvalue, vvalue, embeddings, batch)


class PackedMLP(nn.Module):
    def __init__(self, checkpoint, state, specs):
        super().__init__()
        self.shared_pair = None
        self.adaptive_fast = False
        self.fused_silu_quantize_calls = 0
        for name in ("gate_proj", "up_proj", "down_proj"):
            path = "mlp." + name
            setattr(self, name, projection(state, path, checkpoint.shapes[path], specs,
                                           checkpoint.config.get("mlp_bias", False)))

    def _forward_fused_quantized(self, x, *, norm=None):
        from twinquant.kernels.activation import silu_multiply_quantize
        from twinquant.kernels.row_norm import rms_norm_quantize
        from twinquant.kernels.workspace import operator_role
        from .execution import CAPTURING
        from .projection import NATIVE_WORKSPACE_RESERVE, available_scratch_bytes, scratch_rows
        from .shared_projection import gate_up_scratch_rows

        rows = x.shape[0]
        elem = x.element_size()
        budget = available_scratch_bytes()
        hidden_reserve = 32 * 1024**2
        g_groups = (self.gate_proj.in_features + self.gate_proj.group_size - 1) // self.gate_proj.group_size
        d_groups = (self.down_proj.in_features + self.down_proj.group_size - 1) // self.down_proj.group_size
        in_q_bytes = g_groups * (self.gate_proj.group_size * self.gate_proj.weight_bits // 8 + 2)
        down_q_bytes = d_groups * (self.down_proj.group_size * self.down_proj.weight_bits // 8 + 2)
        gu_out_bytes = 2 * self.gate_proj.out_features * elem
        down_out_bytes = self.down_proj.out_features * elem + 128

        if rows > 8 and budget > NATIVE_WORKSPACE_RESERVE + 64 * 1024**2:
            net = budget - hidden_reserve
            single_shot = net // (in_q_bytes + gu_out_bytes + down_q_bytes)
            inner_row_bytes = gu_out_bytes + down_q_bytes
            min_inner_rows = min(2048, max(512, (((net // 3) // inner_row_bytes) // 128) * 128))
            outer_limit = max(
                128,
                (((net - min_inner_rows * inner_row_bytes) // (in_q_bytes + down_q_bytes + down_out_bytes)) // 128) * 128,
            )
        else:
            single_shot = min(
                gate_up_scratch_rows(self.gate_proj, self.up_proj, elem),
                scratch_rows(
                    self.down_proj.in_features, self.down_proj.out_features,
                    self.down_proj.rank, self.down_proj.weight_bits,
                    self.down_proj.group_size, elem,
                ),
            )
            outer_limit = single_shot

        def run_outer(value):
            m_rows = value.shape[0]
            if m_rows <= single_shot:
                if norm is not None:
                    with operator_role("mlp.norm_quantize"):
                        iq, isc = rms_norm_quantize(
                            value, norm.weight, norm.variance_epsilon,
                            bits=self.gate_proj.weight_bits, smoothing=self.gate_proj.smoothing,
                            group_size=self.gate_proj.group_size,
                        )
                    gate, up = self.shared_pair.forward_quantized(iq, isc, dtype=value.dtype)
                    del iq, isc
                else:
                    gate, up = self.shared_pair(value)
                with operator_role("mlp.silu_quantize"):
                    xq, xs = silu_multiply_quantize(
                        gate, up, bits=self.down_proj.weight_bits,
                        smoothing=self.down_proj.smoothing, group_size=self.down_proj.group_size,
                    )
                del gate, up
                self.fused_silu_quantize_calls += int(not CAPTURING.get())
                return self.down_proj.forward_quantized(xq, xs, dtype=value.dtype)

            slice_rows = max(
                128,
                (((budget - hidden_reserve - m_rows * (in_q_bytes + down_q_bytes)) // (gu_out_bytes + down_q_bytes)) // 128) * 128,
            )
            xq_dtype = torch.uint8 if self.down_proj.weight_bits == 4 else torch.int8
            xq = torch.empty(
                (m_rows, d_groups * (self.down_proj.group_size * self.down_proj.weight_bits // 8)),
                device=value.device, dtype=xq_dtype,
            )
            xs = torch.empty((m_rows, d_groups), device=value.device, dtype=torch.float16)
            if norm is not None:
                with operator_role("mlp.norm_quantize"):
                    iq, isc = rms_norm_quantize(
                        value, norm.weight, norm.variance_epsilon,
                        bits=self.gate_proj.weight_bits, smoothing=self.gate_proj.smoothing,
                        group_size=self.gate_proj.group_size,
                    )
                for s in range(0, m_rows, slice_rows):
                    e = min(m_rows, s + slice_rows)
                    gate_s, up_s = self.shared_pair.forward_quantized(iq[s:e], isc[s:e], dtype=value.dtype)
                    with operator_role("mlp.silu_quantize"):
                        q_s, sc_s = silu_multiply_quantize(
                            gate_s, up_s, bits=self.down_proj.weight_bits,
                            smoothing=self.down_proj.smoothing, group_size=self.down_proj.group_size,
                        )
                    del gate_s, up_s
                    xq[s:e].copy_(q_s)
                    xs[s:e].copy_(sc_s)
                    del q_s, sc_s
                del iq, isc
            else:
                for s in range(0, m_rows, slice_rows):
                    e = min(m_rows, s + slice_rows)
                    gate_s, up_s = self.shared_pair(value[s:e])
                    with operator_role("mlp.silu_quantize"):
                        q_s, sc_s = silu_multiply_quantize(
                            gate_s, up_s, bits=self.down_proj.weight_bits,
                            smoothing=self.down_proj.smoothing, group_size=self.down_proj.group_size,
                        )
                    del gate_s, up_s
                    xq[s:e].copy_(q_s)
                    xs[s:e].copy_(sc_s)
                    del q_s, sc_s
            self.fused_silu_quantize_calls += int(not CAPTURING.get())
            return self.down_proj.forward_quantized(xq, xs, dtype=value.dtype)

        if rows <= outer_limit:
            return run_outer(x)
        output = x.new_empty((rows, self.down_proj.out_features))
        for start in range(0, rows, outer_limit):
            output[start:start + outer_limit].copy_(run_outer(x[start:start + outer_limit]))
        return output

    def forward(self, x):
        if self.adaptive_fast and self.shared_pair is not None and qkv_candidate_eligible(x.shape[0], adaptive=True):
            return self._forward_fused_quantized(x)
        gate, up = self.gate_proj(x), self.up_proj(x)
        return self.down_proj(F.silu(gate) * up)


class PackedLayer(nn.Module):
    def __init__(self, checkpoint, tensors, device, layer_id, attention_factory):
        super().__init__()
        c = checkpoint.config
        state = State(tensors, device, getattr(torch, checkpoint.manifest["dtype"]))
        specs = checkpoint.manifest["layers"][layer_id]["modules"]
        self.self_attn = PackedAttention(checkpoint, state, specs, layer_id, attention_factory)
        self.mlp = PackedMLP(checkpoint, state, specs)
        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(state.take("input_layernorm.weight", (c["hidden_size"],)), c["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(
            state.take("post_attention_layernorm.weight", (c["hidden_size"],)), c["rms_norm_eps"]
        )
        self.attn_norm_quant_eligible = False
        self.mlp_norm_quant_eligible = False
        for key in ("self_attn.rotary_emb.inv_freq", "self_attn.rotary_emb.original_inv_freq"):
            if key in state.tensors:
                value = state.tensors.pop(key)
                if tuple(value.shape) != (checkpoint.head_dim // 2,):
                    raise ValueError("Invalid per-layer saved RoPE shape")
                SavedRoPE(value, state.dtype)
        state.finish()

    def forward(self, x, embeddings, batch):
        rows = x.shape[0]
        fast = qkv_candidate_eligible(rows, adaptive=True)
        if fast and self.attn_norm_quant_eligible:
            x = x + self.self_attn.forward_from_residual(x, self.input_layernorm, embeddings, batch)
        else:
            x = x + self.self_attn(self.input_layernorm(x), embeddings, batch)
        if fast and self.mlp_norm_quant_eligible:
            return x + self.mlp._forward_fused_quantized(x, norm=self.post_attention_layernorm)
        return x + self.mlp(self.post_attention_layernorm(x))


class PackedDecoder(nn.Module):
    def __init__(self, checkpoint, *, device, attention_factory=radix_attention,
                 load_layers=True, r1_fusion="none", adaptive_fast=False):
        super().__init__()
        self.checkpoint = checkpoint
        self.config = checkpoint.config
        c, m = checkpoint.config, checkpoint.manifest
        self.activation_dtype = getattr(torch, m["dtype"])
        state = State(checkpoint.read(m["root"]), device, self.activation_dtype)
        self.embed_tokens = nn.Embedding.from_pretrained(
            state.take("model.embed_tokens.weight", (c["vocab_size"], c["hidden_size"])),
            freeze=True, padding_idx=c.get("pad_token_id"),
        )
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False, device="meta")
        self.lm_head.weight = nn.Parameter(
            state.take("lm_head.weight", (c["vocab_size"], c["hidden_size"])), requires_grad=False
        )
        self.norm = RMSNorm(state.take("model.norm.weight", (c["hidden_size"],)), c["rms_norm_eps"])
        self.R1 = None
        if "R1.weight" in state.tensors:
            weight = state.tensors.pop("R1.weight")
            if tuple(weight.shape) != (c["hidden_size"], c["hidden_size"]) or not torch.isfinite(weight).all():
                raise ValueError("Invalid saved R1 rotation")
            expected = torch.float32 if m["rotation_fp32"] else self.activation_dtype
            if weight.dtype != expected:
                raise ValueError("Saved R1 dtype disagrees with rotation arithmetic")
            with torch.device("meta"):
                self.R1 = FrozenRotation(c["hidden_size"], m["rotation_fp32"])
            self.R1.weight = weight.to(device)
        freq = state.tensors.pop("model.rotary_emb.inv_freq")
        if tuple(freq.shape) != (checkpoint.head_dim // 2,):
            raise ValueError("Invalid root saved RoPE shape")
        original = state.tensors.pop("model.rotary_emb.original_inv_freq", freq)
        if original.dtype != freq.dtype or not torch.equal(original, freq):
            raise ValueError("Static RoPE frequencies disagree with original_inv_freq")
        max_cached = c.get("max_position_embeddings", 40960) if adaptive_fast else 0
        self.rotary_emb = SavedRoPE(freq.to(device), self.activation_dtype, max_cached_positions=max_cached)
        state.finish()
        from .r1_fusion import prepare
        prepare(self, r1_fusion)
        self.layers = nn.ModuleList()
        for index, entry in enumerate(m["layers"] if load_layers else []):
            self.layers.append(PackedLayer(checkpoint, checkpoint.read(entry), device, index, attention_factory))
        from .projection import StageAIntegerLinear
        if adaptive_fast and load_layers and torch.device(device).type == "cuda":
            from twinquant.kernels.activation import _extension as activation_extension
            from twinquant.kernels.qkv import extension as qkv_extension
            from twinquant.kernels.row_norm import extension as row_norm_extension
            from .shared_projection import JointQKV, SharedProjection
            row_norm_extension()
            activation_extension()
            qkv_extension()
            for module in self.modules():
                if isinstance(module, RMSNorm):
                    module.rowwise = True
            for layer in self.layers:
                layer.self_attn.adaptive_fast = True
                layer.mlp.adaptive_fast = True
                if layer.self_attn.shared_qkv is None:
                    layer.self_attn.shared_qkv = JointQKV(
                        (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj),
                        max_joint_rows=4,
                    )
                mlp_mods = (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
                if all(isinstance(mod, StageAIntegerLinear) for mod in mlp_mods):
                    layer.mlp.shared_pair = SharedProjection((layer.mlp.gate_proj, layer.mlp.up_proj))
                if (layer.self_attn.shared_qkv is not None
                        and len(layer.self_attn.shared_qkv.groups) == 1
                        and isinstance(layer.self_attn.q_proj, StageAIntegerLinear)
                        and layer.self_attn.q_proj.group_size in (32, 64)
                        and not layer.input_layernorm.weight_multiply_fp32):
                    layer.attn_norm_quant_eligible = True
                if (layer.mlp.shared_pair is not None
                        and len(layer.mlp.shared_pair.groups) == 1
                        and layer.mlp.gate_proj.group_size in (32, 64)
                        and not layer.post_attention_layernorm.weight_multiply_fp32):
                    layer.mlp_norm_quant_eligible = True
        self.eval().requires_grad_(False)

    def forward(self, input_ids, positions, batch, input_embeds=None):
        x = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        if x.ndim != 2 or x.dtype != self.activation_dtype:
            raise ValueError("Expected packed [tokens, hidden] inputs with checkpoint dtype")
        if positions.ndim != 1 or positions.shape[0] != x.shape[0]:
            raise ValueError("Packed positions disagree with token rows")
        if self.R1 is not None and (input_embeds is not None or self.r1_mode == "none"):
            x = self.R1(x)
        embeddings = self.rotary_emb(positions)
        for layer in self.layers:
            x = layer(x, embeddings, batch)
        return self.norm(x)
