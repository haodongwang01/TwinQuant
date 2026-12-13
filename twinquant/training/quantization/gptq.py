"""GPTQ error feedback with static symmetric groups and FP16 scale rounding.

Algorithm: Frantar et al., https://arxiv.org/abs/2210.17323. Columns retain
their original order so the result uses the existing contiguous GS32 layout.
"""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from twinquant.training.quantization.reference import quant_bounds, SCALE_EPS


@dataclass
class GPTQResult:
    weight: torch.Tensor
    master: torch.Tensor
    scales: torch.Tensor
    error: float
    dead_columns: int


class GPTQ:
    """Collect 2 X^T X / n, then reuse its inverse factor for shared inputs."""

    def __init__(self, columns, device, *, damp=0.01, block_size=128, fused_columns=False):
        if columns <= 0 or block_size <= 0 or not math.isfinite(damp) or damp <= 0:
            raise ValueError("GPTQ dimensions, block_size and damping must be positive")
        self.columns, self.damp, self.block_size = columns, damp, block_size
        self.hessian = torch.zeros(columns, columns, dtype=torch.float32, device=device)
        self.hessian_diag = None
        self.tokens = 0
        self.inverse_factor = self.dead = None
        self.factorization = "cholesky_inverse"
        self.fused_columns = fused_columns

    @torch.no_grad()
    def add_batch(self, inputs):
        if self.inverse_factor is not None:
            raise RuntimeError("Cannot add calibration data after GPTQ quantization")
        if inputs.shape[-1] != self.columns:
            raise ValueError("GPTQ input width does not match its Hessian")
        value = inputs.detach().reshape(-1, self.columns).float()
        if not value.numel() or not torch.isfinite(value).all():
            raise ValueError("GPTQ calibration inputs must be nonempty and finite")
        total = self.tokens + value.shape[0]
        self.hessian.mul_(self.tokens / total)
        self.hessian.addmm_(value.T, value, alpha=2 / total)
        self.tokens = total

    @torch.no_grad()
    def _factor(self):
        if self.inverse_factor is not None:
            return
        if not self.tokens:
            raise ValueError("GPTQ requires calibration inputs")
        matrix = self.hessian
        self.dead = matrix.diagonal() == 0
        self.hessian_diag = matrix.diagonal().detach().float().clamp_min(1e-12).clone()
        matrix.diagonal()[self.dead] = 1
        matrix.diagonal().add_(self.damp * matrix.diagonal().mean())
        # Damping makes rank-deficient calibration data positive definite.
        lower, info = torch.linalg.cholesky_ex(matrix)
        if int(info):
            raise ValueError("GPTQ Hessian is not positive definite; increase --gptq-damp")
        inverse = torch.cholesky_inverse(lower)
        factor, info = torch.linalg.cholesky_ex(inverse, upper=True)
        if int(info):
            # A wide, ill-conditioned FP32 inverse can lose positive
            # definiteness even though the damped Hessian is positive definite.
            # H = K K^T with upper K (reverse Cholesky), so H^-1 = U^T U
            # for U = K^-1. This avoids explicitly forming the inverse.
            del lower, inverse, factor
            reverse, info = torch.linalg.cholesky_ex(matrix.flip((0, 1)))
            if int(info):
                reverse = torch.linalg.cholesky(matrix.double().flip((0, 1)))
            upper = reverse.flip((0, 1))
            factor = torch.linalg.solve_triangular(
                upper, torch.eye(self.columns, dtype=upper.dtype, device=upper.device), upper=True
            ).float()
            self.factorization = "reverse_cholesky_" + str(upper.dtype).split(".")[-1]
        self.inverse_factor = factor
        self.hessian = None

    @staticmethod
    @torch.no_grad()
    def _optimal_group_scales(group_weight, qmin, qmax, clip_grid, col_weights=None):
        """Search per-row FP16 clipping scales minimizing Hessian-weighted group MSE."""
        rows, cols = group_weight.shape
        base = (group_weight.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(SCALE_EPS)
        ratios = torch.linspace(
            0.75, 1.0, clip_grid, device=group_weight.device, dtype=torch.float32
        )
        weights = (
            torch.ones(cols, device=group_weight.device, dtype=torch.float32)
            if col_weights is None
            else col_weights.to(device=group_weight.device, dtype=torch.float32)
        )
        best = torch.empty(rows, device=group_weight.device, dtype=torch.float16)
        chunk_rows = max(1, min(rows, 2048))
        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            w_chunk = group_weight[r0:r1]
            cand = (base[r0:r1] * ratios[None, :]).clamp_min(SCALE_EPS).half()
            cand_f = cand.float()
            q = (w_chunk[:, None, :] / cand_f[:, :, None]).round().clamp(qmin, qmax) * cand_f[:, :, None]
            err = ((q - w_chunk[:, None, :]).square() * weights[None, None, :]).sum(dim=-1)
            idx = err.argmin(dim=-1)
            best[r0:r1] = cand[torch.arange(r1 - r0, device=group_weight.device), idx]
        return best

    @torch.no_grad()
    def quantize(self, weight, *, bits=4, group_size=32, clip_grid=0):
        if weight.ndim != 2 or weight.shape[1] != self.columns or group_size <= 0:
            raise ValueError(
                "GPTQ expects a matrix with matching columns and a positive group size"
            )
        if clip_grid < 0 or type(clip_grid) is not int:
            raise ValueError("clip_grid must be a nonnegative integer")
        if not torch.isfinite(weight).all():
            raise ValueError("GPTQ weight must be finite")
        qmin, qmax = quant_bounds(bits)
        self._factor()
        work = weight.detach().float().clone()
        work[:, self.dead] = 0
        rows, columns = work.shape
        padded = F.pad(work, (0, (-columns) % group_size))
        scales = (
            (padded.reshape(rows, -1, group_size).abs().amax(-1) / qmax).clamp_min(SCALE_EPS).half()
        )
        if not torch.isfinite(scales).all():
            raise ValueError("GPTQ scale overflows FP16")
        del padded
        result = torch.empty_like(work)
        masters = torch.empty_like(work)
        loss = work.new_zeros(())
        inverse = self.inverse_factor
        for start in range(0, columns, self.block_size):
            end = min(start + self.block_size, columns)
            block = work[:, start:end].clone()
            errors = torch.zeros_like(block)
            local_inverse = inverse[start:end, start:end]
            if (
                clip_grid == 0
                and self.fused_columns
                and work.is_cuda
                and bits in (4, 8)
                and end - start <= 256
            ):
                from twinquant.kernels.gptq import quantize_columns

                master, quantized, errors = quantize_columns(
                    block, local_inverse, scales, start, group_size, bits
                )
                masters[:, start:end] = master
                result[:, start:end] = quantized
                # This diagnostic is not an optimization objective. Only its
                # reduction order changes; masters, codes and scales stay exact.
                loss.add_(errors.square().sum() / 2)
                work[:, end:].sub_(errors @ inverse[start:end, end:])
                continue
            for offset in range(end - start):
                col = start + offset
                if clip_grid > 0 and col % group_size == 0:
                    g_end = min(col + group_size, columns)
                    if g_end <= end:
                        g_weight = block[:, offset : offset + (g_end - col)]
                    else:
                        g_weight = torch.cat((block[:, offset:], work[:, end:g_end]), dim=1)
                    col_w = self.hessian_diag[col:g_end] if self.hessian_diag is not None else None
                    scales[:, col // group_size] = self._optimal_group_scales(
                        g_weight, qmin, qmax, clip_grid, col_weights=col_w
                    )
                value = block[:, offset]
                masters[:, col] = value
                scale = scales[:, col // group_size].float()
                quantized = (value / scale).round().clamp(qmin, qmax) * scale
                result[:, col] = quantized
                error = (value - quantized) / local_inverse[offset, offset]
                loss.add_(error.square().sum() / 2)
                block[:, offset:].sub_(error[:, None] * local_inverse[offset, offset:][None, :])
                errors[:, offset] = error
            work[:, end:].sub_(errors @ inverse[start:end, end:])
        if not torch.isfinite(result).all() or not torch.isfinite(scales).all():
            raise FloatingPointError("Non-finite GPTQ output")
        return GPTQResult(result, masters, scales, float(loss), int(self.dead.sum()))
