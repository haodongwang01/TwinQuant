"""FP32 scale masters and packed quantization codes."""

from __future__ import annotations
import hashlib
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
from twinquant.training.quantization.packing import (
    PackedQuantizedTensor,
    _pack_uint4,
    unpack_int4,
)
from twinquant.training.quantization.reference import (
    INT4_STORAGE_OFFSET,
    quant_bounds,
    symmetric_quant_reference,
)

CODE_MODES = ("fixed", "dynamic_lsq")


class LearnedPackedScaleMaster(nn.Module):
    """FP32 log-scale master for fixed or dynamically regenerated INT4 codes.

    ``fixed`` generates the quantized code tensor once and exactly preserves
    the v12 forward/state/export behavior.  ``dynamic_lsq`` computes code from
    the supplied current fused value and an FP16-rounded scale STE.  ``qweight``
    remains a buffer so materialized checkpoints keep the existing ABI; it is
    never registered as a trainable Parameter.
    """

    def __init__(
        self,
        value: torch.Tensor,
        *,
        group_size: int = 64,
        block_size: int = 1,
        min_multiplier: float = 0.5,
        max_multiplier: float = 2.0,
        code_mode: str = "fixed",
        bits: int = 4,
        initial_scale: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if value.dim() != 2:
            raise ValueError(f"Weight-scale QAT expects a 2-D tensor, got {tuple(value.shape)}")
        if not (0.0 < min_multiplier < 1.0 < max_multiplier):
            raise ValueError("Scale multiplier bounds must satisfy 0 < min < 1 < max")
        code_mode = str(code_mode).strip().lower()
        if code_mode not in CODE_MODES:
            raise ValueError(
                f"Unsupported scale-master code mode {code_mode!r}; "
                f"expected one of {CODE_MODES}"
            )
        self.bits = int(bits)
        self.qmin, self.qmax = quant_bounds(self.bits)
        reference = symmetric_quant_reference(
            value.detach(),
            bits=self.bits,
            group_size=group_size,
            block_size=block_size,
            output_dtype=value.dtype,
        )
        self.shape = tuple(int(item) for item in reference.matrix_shape)
        self.group_size = int(reference.group_size)
        self.block_size = int(reference.block_size)
        self.min_multiplier = float(min_multiplier)
        self.max_multiplier = float(max_multiplier)
        self.code_mode = code_mode

        if initial_scale is None:
            initial = reference.scales.to(
                device=value.device,
                dtype=torch.float32,
            )
        else:
            expected_shape = tuple(int(item) for item in reference.scales.shape)
            if tuple(initial_scale.shape) != expected_shape:
                raise ValueError(
                    "Initial scale shape mismatch: "
                    f"expected {expected_shape}, got {tuple(initial_scale.shape)}"
                )
            if not torch.is_floating_point(initial_scale):
                raise TypeError(
                    "Initial scale must be floating point, got " f"{initial_scale.dtype}"
                )
            initial = (
                initial_scale.detach()
                .to(
                    device=value.device,
                    dtype=torch.float16,
                )
                .float()
            )
            if not bool(torch.isfinite(initial).all()) or bool((initial <= 0).any()):
                raise ValueError("Initial scale must be finite and strictly positive")

        initial_codes = self._codes_from_scale(
            value.detach(),
            initial,
            row_start=0,
        )
        self.register_buffer(
            "qweight",
            self._pack_codes(initial_codes).to(device=value.device).contiguous(),
        )
        self.register_buffer("initial_scale", initial.contiguous())
        self.log_scale = nn.Parameter(initial.log())

    @classmethod
    def from_state(cls, state, *, shape, bits, group_size=32, block_size=1):
        """Reconstruct a dynamic master without requantizing a dense weight."""
        module = cls.__new__(cls)
        nn.Module.__init__(module)
        module.bits = int(bits)
        module.qmin, module.qmax = quant_bounds(module.bits)
        module.shape = tuple(shape)
        module.group_size, module.block_size = int(group_size), int(block_size)
        module.min_multiplier, module.max_multiplier = 0.5, 2.0
        module.code_mode = "dynamic_lsq"
        module.register_buffer("qweight", state["qweight"])
        module.register_buffer("initial_scale", state["initial_scale"])
        module.log_scale = nn.Parameter(state["log_scale"])
        return module

    def _pack_codes(self, codes: torch.Tensor) -> torch.Tensor:
        if self.bits == 4:
            q_u4 = (codes.to(torch.int16) + INT4_STORAGE_OFFSET).to(torch.uint8)
            return _pack_uint4(q_u4).contiguous()
        if codes.dtype != torch.int8:
            codes = codes.to(torch.int8)
        return codes.contiguous()

    def _value_row_range(
        self,
        value: torch.Tensor,
        *,
        row_start: int,
    ) -> Tuple[int, int]:
        if value.dim() != 2:
            raise ValueError(f"Scale-master forward expects 2-D input, got {tuple(value.shape)}")
        rows, cols = self.shape
        current_rows, current_cols = int(value.shape[0]), int(value.shape[1])
        if current_cols != cols:
            raise ValueError(f"Scale-master column mismatch: expected {cols}, got {current_cols}")
        row_start = int(row_start)
        row_end = row_start + current_rows
        if row_start < 0 or row_end < row_start or row_end > rows:
            raise ValueError(
                f"Invalid scale-master row slice [{row_start}, {row_end}) " f"for {rows} rows"
            )
        return row_start, row_end

    def _expanded_scale(
        self,
        scale: torch.Tensor,
        *,
        row_start: int,
        row_end: int,
        device: torch.device,
    ) -> torch.Tensor:
        row_ids = torch.arange(
            int(row_start),
            int(row_end),
            device=device,
            dtype=torch.long,
        )
        scale_rows = scale.to(device=device).index_select(
            0,
            row_ids // self.block_size,
        )
        return scale_rows.repeat_interleave(
            self.group_size,
            dim=1,
        )[:, : self.shape[1]]

    def _codes_from_scale(
        self,
        value: torch.Tensor,
        scale: torch.Tensor,
        *,
        row_start: int,
    ) -> torch.Tensor:
        row_start, row_end = self._value_row_range(value, row_start=row_start)
        expanded = self._expanded_scale(
            scale,
            row_start=row_start,
            row_end=row_end,
            device=value.device,
        )
        return torch.round(
            torch.clamp(value.float() / expanded, float(self.qmin), float(self.qmax))
        ).to(torch.int8)

    def _bounded_scale(self) -> torch.Tensor:
        scale = self.log_scale.float().exp()
        lower = self.initial_scale * self.min_multiplier
        upper = self.initial_scale * self.max_multiplier
        return torch.maximum(lower, torch.minimum(scale, upper))

    def fp16_scale_ste(self) -> torch.Tensor:
        bounded = self._bounded_scale()
        rounded = bounded.to(torch.float16).float()
        return bounded + (rounded - bounded).detach()

    @torch.no_grad()
    def exported_scales(self) -> torch.Tensor:
        return self._bounded_scale().to(torch.float16).contiguous()

    @torch.no_grad()
    def multiplier(self) -> torch.Tensor:
        return (self._bounded_scale() / self.initial_scale).contiguous()

    @torch.no_grad()
    def clamp_(self) -> None:
        lower = (self.initial_scale * self.min_multiplier).log()
        upper = (self.initial_scale * self.max_multiplier).log()
        self.log_scale.copy_(torch.maximum(lower, torch.minimum(self.log_scale, upper)))

    @torch.no_grad()
    def saturation_ratio(self) -> float:
        multiplier = self.multiplier()
        saturated = (multiplier <= self.min_multiplier) | (multiplier >= self.max_multiplier)
        return float(saturated.float().mean().cpu())

    def _row_codes(
        self,
        *,
        row_start: int,
        row_end: int,
        device: torch.device,
    ) -> torch.Tensor:
        rows, cols = self.shape
        if row_start < 0 or row_end < row_start or row_end > rows:
            raise ValueError(
                f"Invalid scale-master row slice [{row_start}, {row_end}) " f"for {rows} rows"
            )
        if self.bits == 4:
            packed = self.qweight[row_start:row_end].to(device=device)
            return unpack_int4(
                packed,
                (row_end - row_start, cols),
            ).to(dtype=torch.float32)
        return self.qweight[row_start:row_end].to(device=device, dtype=torch.float32)

    def forward(
        self,
        value: torch.Tensor,
        *,
        row_start: int = 0,
    ) -> torch.Tensor:
        row_start, row_end = self._value_row_range(value, row_start=row_start)
        if self.code_mode == "dynamic_lsq":
            scale = self.fp16_scale_ste()
            expanded = self._expanded_scale(
                scale,
                row_start=row_start,
                row_end=row_end,
                device=value.device,
            )
            z = torch.clamp(value.float() / expanded, float(self.qmin), float(self.qmax))
            q_ste = z + (torch.round(z) - z).detach()
            return (q_ste * expanded).to(dtype=value.dtype)

        codes = self._row_codes(
            row_start=row_start,
            row_end=row_end,
            device=value.device,
        )
        expanded = self._expanded_scale(
            self.fp16_scale_ste(),
            row_start=row_start,
            row_end=row_end,
            device=value.device,
        )
        return (codes * expanded).to(dtype=value.dtype)

    @torch.no_grad()
    def packed_codes(
        self,
        value: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.code_mode == "fixed":
            return self.qweight.detach().clone()
        if value is None:
            raise ValueError("dynamic_lsq code materialization requires the current fused value")
        if tuple(value.shape) != self.shape:
            raise ValueError(
                f"Dynamic materialization shape mismatch: expected {self.shape}, "
                f"got {tuple(value.shape)}"
            )
        codes = self._codes_from_scale(
            value.detach(),
            self.exported_scales().float().to(device=value.device),
            row_start=0,
        )
        return self._pack_codes(codes)

    @staticmethod
    def _hash_packed_codes(qweight: torch.Tensor) -> str:
        tensor = qweight.detach().cpu().contiguous()
        digest = hashlib.sha256()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
        return digest.hexdigest()

    @torch.no_grad()
    def code_hash(self, value: Optional[torch.Tensor] = None) -> str:
        return self._hash_packed_codes(self.packed_codes(value))

    @torch.no_grad()
    def materialize_code_(self, value: torch.Tensor) -> str:
        packed = self.packed_codes(value)
        self.qweight.copy_(packed.to(device=self.qweight.device))
        return self._hash_packed_codes(packed)

    @torch.no_grad()
    def code_diagnostics(
        self,
        value: torch.Tensor,
        *,
        previous_qweight: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        packed = self.packed_codes(value)
        return self._diagnostics_from_packed(
            packed,
            previous_qweight=previous_qweight,
        )

    @torch.no_grad()
    def _diagnostics_from_packed(
        self,
        packed: torch.Tensor,
        *,
        previous_qweight: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        codes = unpack_int4(packed, self.shape) if self.bits == 4 else packed.to(torch.int8)
        previous = self.qweight if previous_qweight is None else previous_qweight
        previous_codes = (
            unpack_int4(previous.to(device=packed.device), self.shape)
            if self.bits == 4
            else previous.to(device=packed.device, dtype=torch.int8)
        )
        endpoints = (codes == self.qmin) | (codes == self.qmax)
        gradient = self.log_scale.grad
        return {
            "scale_bound_saturation": self.saturation_ratio(),
            "int4_endpoint_ratio": float(endpoints.float().mean().cpu()),
            "code_churn": float((codes != previous_codes).float().mean().cpu()),
            "scale_gradient_norm": (
                0.0 if gradient is None else float(gradient.detach().float().norm().cpu())
            ),
        }

    @torch.no_grad()
    def materialize_code_with_diagnostics_(
        self,
        value: torch.Tensor,
    ) -> Tuple[str, Dict[str, float]]:
        packed = self.packed_codes(value)
        diagnostics = self._diagnostics_from_packed(packed)
        self.qweight.copy_(packed.to(device=self.qweight.device))
        return self._hash_packed_codes(packed), diagnostics

    @torch.no_grad()
    def to_packed_tensor(
        self,
        value: Optional[torch.Tensor] = None,
    ) -> PackedQuantizedTensor:
        return PackedQuantizedTensor(
            qweight=self.packed_codes(value).detach().cpu().contiguous(),
            scales=self.exported_scales().detach().cpu().contiguous(),
            shape=self.shape,
            group_size=self.group_size,
            block_size=self.block_size,
            bits=self.bits,
        )
