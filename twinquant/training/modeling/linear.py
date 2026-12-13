"""Native decoders with TwinQuant training projections (no inference ABI)."""

from __future__ import annotations

import contextlib
import math
import weakref

import torch
from torch import nn
from torch.nn import functional as F

from twinquant.training.quantization.linear import TrainingLinear
from twinquant.training.rotations.algebra import RotateModule, PolarRotateModule
from twinquant.training.quantization.scales import LearnedPackedScaleMaster

from twinquant.adapters import resolve_adapter


class InputScale(nn.Module):
    """Persistent scale in the rotated residual-stream coordinate system."""

    def __init__(self, width, device):
        super().__init__()
        self.log_delta = nn.Parameter(
            torch.zeros(width, device=device, dtype=torch.float32)
        )

    def forward(self):
        return self.log_delta.clamp(-math.log(4), math.log(4)).exp()


class NativeLinear(TrainingLinear):
    """Shared rotation algebra with QDQ or integer final-QAT forward arithmetic."""

    def _clear_training_cache(self):
        cache = getattr(self, "_training_weight_cache", None)
        if cache is not None:
            cache.clear()
        if getattr(self, "_training_residual_cache", None) is not None:
            self._training_residual_cache.clear()
        if getattr(self, "_moe_fused_lsq", False):
            for master in getattr(self, "_v12_weight_scale_masters", {}).values():
                master.__dict__.pop("_moe_frozen_scale", None)

    def _apply(self, fn, recurse=True):
        self._clear_training_cache()
        return super()._apply(fn, recurse=recurse)

    def train(self, mode=True):
        if mode:
            self._clear_training_cache()
        return super().train(mode)

    def bind(self, r1, r2, smooth, transpose):
        # Owners register shared parameters exactly once. FSDP unshards the
        # decoder before any projection accesses its scale or head rotation.
        object.__setattr__(self, "_r1_ref", weakref.ref(r1))
        object.__setattr__(self, "_r2_ref", weakref.ref(r2) if r2 is not None else None)
        object.__setattr__(
            self, "_smooth_ref", weakref.ref(smooth) if smooth is not None else None
        )
        self.transpose = transpose
        self.weight_coordinates = "native"
        self.collect_factor_loss = False
        self.factor_loss = None
        self.collect_branch_loss = False
        self.branch_loss = None
        self.branch_recon_tokens = 128
        self.branch_valid_mask = None
        self._training_residual_cache = None
        self.qat_arithmetic = "qdq"

    def rotations(self):
        return self._r1_ref(), self._r2_ref() if self._r2_ref else None

    def factors(self, scale=None):
        if self.weight_coordinates == "effective":
            transform = getattr(self, "_qat_transform", None)
            return (
                transform.factors(self, scale)
                if transform is not None
                else (self.L1, self.L2)
            )
        r1, r2 = self.rotations()
        a, b = self._fuse_lowrank_external(self.L1, self.L2, r1, r2, self.transpose)
        r, inv = self._get_R_and_inv(dtype=torch.float32, device=a.device)
        a, b = a.float() @ r, inv @ b.float()
        if scale is not None:
            b = b * scale[None, :]
        return a, b

    def residual_rows(self, start, end, scale=None):
        if self.weight_coordinates == "effective":
            transform = getattr(self, "_qat_transform", None)
            ratio = transform.ratio(scale) if transform is not None else None
            return (
                self.weight[start:end]
                if ratio is None
                else self.weight[start:end] * ratio[None, :]
            )
        r1, r2 = self.rotations()
        weight = self.weight if self.weight.requires_grad else self.weight.detach()
        if self.transpose:
            result = r1.weight.T[start:end].float() @ weight.float()
            if r2 is not None:
                result = self._fuse_R2_right_lastdim(result, r2)
        else:
            result = weight[start:end].float()
            if r2 is not None:
                result = self._fuse_R2_left_inv_firstdim(result, r2)
            result = result @ r1.weight.float()
        if scale is not None:
            result = result * scale[None, :]
        return result

    def quantize(self, value, part, start=0):
        if self.packed_weight_bits == 16:
            return value
        if (
            not getattr(self, "use_learned_scales", True)
            and not self._force_identity_qdq
        ):
            from twinquant.training.quantization.reference import symmetric_quant_ste

            return symmetric_quant_ste(
                value, bits=self.packed_weight_bits, group_size=(self.packed_residual_group_size if part == "e" else self.packed_lowrank_group_size), block_size=1
            )
        if getattr(self, "_moe_fused_lsq", False) and not self._force_identity_qdq:
            from twinquant.training.kernels.frozen_lsq import frozen_lsq

            result = frozen_lsq(self._v12_weight_scale_masters[part], value, start)
            if result is not None:
                return result
        return self.weight_qdq(value, part=part, row_start=start)

    def residual_quantized(self, start, end, scale):
        if getattr(self, "_moe_preparation_graph", False):
            from twinquant.training.kernels.preparation_graph import prepare

            values = prepare(self, scale, part="residual", start=start, end=end)
            if values is not None:
                return values[0]
        cache = self._training_residual_cache
        enabled = (
            cache is not None
            and not torch.is_grad_enabled()
            and not self._force_identity_qdq
            and self.packed_weight_bits < 16
            and getattr(self, "use_learned_scales", True)
        )
        if enabled and start in cache:
            from twinquant.training.quantization.packing import dequantize_packed_quant

            codes, scales = cache[start]
            return dequantize_packed_quant(
                codes,
                scales,
                bits=self.packed_weight_bits,
                shape=(end - start, self.in_features),
                group_size=self.packed_residual_group_size,
                block_size=1,
                dtype=torch.float32,
            )
        effective = self.residual_rows(start, end, scale)
        quantized = self.quantize(effective, "e", start)
        if enabled:
            master = self._v12_weight_scale_masters["e"]
            scales = master.exported_scales()
            codes = master._codes_from_scale(effective, scales.float(), row_start=start)
            cache[start] = (master._pack_codes(codes), scales[start:end].clone())
        return quantized

    def forward(self, x, *_rotation_args, **_rotation_kwargs):
        cache = getattr(self, "_training_weight_cache", None)
        if cache is not None:
            output = cache.forward(self, x)
            if output is not None:
                return output
        if (
            self.qat_arithmetic == "integer"
            and self.packed_weight_bits < 16
            and not self._force_identity_qdq
        ):
            from twinquant.training.modeling.integer import forward

            return forward(self, x)
        from twinquant.training.modeling.losses import lowrank_product_nmse, normalized_mse

        scale = self._smooth_ref()() if self._smooth_ref else None
        scaled = (x.float() / scale).to(x.dtype) if scale is not None else x
        xq = self.activation_qdq(scaled, self.train_act_groupsize)
        prepared = None
        if getattr(self, "_moe_preparation_graph", False):
            from twinquant.training.kernels.preparation_graph import prepare

            prepared = prepare(self, scale)
        if prepared is None:
            a, b = self.factors(scale)
            aq, bq = self.quantize(a, "l1r"), self.quantize(b, "rtl2")
            if self.collect_factor_loss:
                # Run inside the decoder's FSDP unshard context.
                self.factor_loss = (
                    normalized_mse(aq, a)
                    + normalized_mse(bq, b)
                    + lowrank_product_nmse(aq, bq, a, b)
                )
        else:
            aq, bq = prepared[:2]
            if self.collect_factor_loss:
                self.factor_loss = prepared[2]
        hidden = F.linear(xq, bq.to(x.dtype))
        if self.packed_weight_bits < 16 and not self._force_identity_qdq:
            hidden = hidden.to(torch.float16)
        hidden = self.activation_qdq(hidden, self.train_hidden_groupsize)
        output = F.linear(hidden, aq.to(hidden.dtype)).to(x.dtype)
        if self.collect_branch_loss and self.packed_weight_bits == 4:
            self.branch_loss = self.reconstruction_loss(xq, output, scale)
        # Concatenation preserves autograd without retaining a second dense
        # dequantized weight. Chunks align with head rotations and GS32.
        chunks = []
        for start in range(0, self.out_features, self.residual_chunk_rows):
            end = min(start + self.residual_chunk_rows, self.out_features)
            eq = self.residual_quantized(start, end, scale)
            chunks.append(F.linear(xq, eq.to(x.dtype)))
        return output + torch.cat(chunks, dim=-1)

    def reconstruction_loss(self, xq, output, scale):
        """Compare the actual QDQ branch with a fixed prepared FP32 reference."""
        positions = reconstruction_positions(
            xq.shape[:-1], self.branch_recon_tokens, xq.device, self.branch_valid_mask
        )
        if positions.numel() == 0:
            return output.sum() * 0
        with torch.no_grad():
            r1, r2 = self.rotations()
            a, b = self._fuse_lowrank_external(
                self._branch_reference_l1,
                self._branch_reference_l2,
                r1,
                r2,
                self.transpose,
            )
            if scale is not None:
                b = b * scale.float()[None, :]
            inputs = xq.detach().reshape(-1, self.in_features)[positions].float()
            reference = F.linear(F.linear(inputs, b.float()), a.float())
            denominator = reference.square().mean().clamp_min(1e-8)
        actual = output.reshape(-1, self.out_features)[positions].float()
        return (actual - reference).square().mean() / denominator

    @torch.no_grad()
    def initialize_scales(self):
        if self.packed_weight_bits == 16:
            return
        a, b = self.factors()
        # Initialization is one projection at a time, before FSDP wrapping.
        e = torch.cat(
            [
                self.residual_rows(
                    i, min(i + self.residual_chunk_rows, self.out_features)
                )
                for i in range(0, self.out_features, self.residual_chunk_rows)
            ]
        )
        self._v12_weight_scale_masters = nn.ModuleDict(
            {
                name: LearnedPackedScaleMaster(
                    value,
                    bits=self.packed_weight_bits,
                    group_size=(self.packed_residual_group_size if name == "e" else self.packed_lowrank_group_size),
                    block_size=1,
                    code_mode="dynamic_lsq",
                )
                for name, value in (("l1r", a), ("rtl2", b), ("e", e))
            }
        )
        # Dynamic LSQ regenerates codes; persistent packed codes would only
        # replicate unused storage on every FSDP rank.
        for master in self._v12_weight_scale_masters.values():
            master.qweight = torch.empty(0, dtype=torch.uint8, device=a.device)


def iter_linears(model):
    for name, module in model.named_modules():
        if isinstance(module, NativeLinear):
            yield name, module


def reconstruction_positions(shape, limit, device, valid_mask=None):
    """Deterministic, evenly spaced positions per sequence; never sample padding."""
    if limit <= 0:
        raise ValueError("branch reconstruction token count must be positive")
    width = shape[-1]
    rows = math.prod(shape[:-1])
    if valid_mask is None:
        indices = torch.linspace(0, width - 1, min(width, limit), device=device).long()
        return (torch.arange(rows, device=device)[:, None] * width + indices).flatten()
    if tuple(valid_mask.shape) != tuple(shape):
        raise ValueError("branch reconstruction mask must match the input token shape")
    positions = []
    for row, mask in enumerate(
        valid_mask.to(device=device, dtype=torch.bool).reshape(rows, width)
    ):
        valid = mask.nonzero().flatten()
        if valid.numel():
            selected = torch.linspace(
                0, valid.numel() - 1, min(valid.numel(), limit), device=device
            ).long()
            positions.append(valid[selected] + row * width)
    return (
        torch.cat(positions)
        if positions
        else torch.empty(0, dtype=torch.long, device=device)
    )

