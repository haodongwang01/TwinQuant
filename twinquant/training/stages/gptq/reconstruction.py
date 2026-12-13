"""Offline transform folding and streaming whole-projection ridge reconstruction."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from twinquant.training.modeling import iter_linears


def signed_hadamard(name, rank, device):
    if rank < 1 or rank & (rank - 1):
        raise ValueError("Rank mixing requires a power-of-two rank")
    h = torch.ones(1, 1)
    while len(h) < rank:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    seed = int.from_bytes(
        hashlib.sha256(("rank_mix_probe_v1/" + name).encode()).digest()[:8], "little"
    ) % (2**63 - 1)
    signs = torch.randint(2, (rank,), generator=torch.Generator().manual_seed(seed)) * 2 - 1
    return (signs[:, None] * h / rank**0.5).to(device)


@dataclass
class ProjectionReference:
    # Owned clones made BEFORE GPTQ installs any error-compensated masters.
    a: torch.Tensor
    b: torch.Tensor
    e: torch.Tensor

    def output(self, inputs):
        x = inputs.float()
        return F.linear(F.linear(x, self.b), self.a) + F.linear(x, self.e)


@torch.no_grad()
def fold_projection(module, name, *, mix=False, references=False):
    """Fold one frozen projection, enabling sequential training/calibration."""
    if any(p.requires_grad for p in module.parameters()):
        raise ValueError("Transform folding requires frozen parameters")
    if module.weight_coordinates != "native":
        raise ValueError("Projection transforms have already been folded")
    scale = module._smooth_ref()() if module._smooth_ref else None
    a, b = module.factors(scale)
    e = torch.cat(
        [
            module.residual_rows(i, min(i + module.residual_chunk_rows, module.out_features), scale)
            for i in range(0, module.out_features, module.residual_chunk_rows)
        ]
    )
    # A deterministic bounded FP32 check of the complete projection, including E.
    generator = torch.Generator(device=a.device).manual_seed(0)
    probe = torch.randn(8, module.in_features, generator=generator, device=a.device)
    expected = F.linear(F.linear(probe, b), a) + F.linear(probe, e)
    if mix and module.packed_weight_bits == 4:
        h = signed_hadamard(name, module.rank, a.device)
        a, b = a @ h, h.T @ b
    module.L1.copy_(a)
    module.L2.copy_(b)
    module.weight.copy_(e)
    module.weight_coordinates = "effective"
    actual = F.linear(F.linear(probe, module.L2), module.L1) + F.linear(probe, module.weight)
    relative_error = float((actual - expected).norm() / expected.norm().clamp_min(1e-12))
    if not torch.isfinite(actual).all() or relative_error > 1e-5:
        raise FloatingPointError(f"Transform folding changed {name}: {relative_error}")
    check = {
        "projection": name,
        "fp32_relative_error": relative_error,
        "rank_mixed": bool(mix and module.packed_weight_bits == 4),
    }
    reference = None
    if references and module.packed_weight_bits == 4:
        reference = ProjectionReference(
            module.L1.detach().clone(), module.L2.detach().clone(), module.weight.detach().clone()
        )
    # Effective mode already includes the input-side SmoothScale in B and E.
    module.initialize_scales()
    module.requires_grad_(False)
    module._clear_training_cache()
    return reference, check


@torch.no_grad()
def fold_layer(layer, index, *, mix=False, references=False):
    """The caller loads original factors and frozen learned transforms first."""
    if any(p.requires_grad for p in layer.parameters()):
        raise ValueError("Transform folding requires frozen parameters")
    router = getattr(getattr(layer, "mlp", None), "gate", None)
    if hasattr(router, "fold"):
        router.fold()
    refs, checks = {}, []
    for role, module in iter_linears(layer):
        reference, check = fold_projection(
            module, f"model.layers.{index}.{role}", mix=mix, references=references
        )
        check["projection"] = role
        checks.append(check)
        if reference is not None:
            refs[role] = reference
    return refs, checks


class OutputReconstruction:
    """Sufficient statistics only: O(rank*out + rank^2), independent of tokens."""

    def __init__(
        self,
        reference,
        prior_a=None,
        *,
        reference_name="immutable_pre_gptq_whole_projection_before_input_a4",
    ):
        self.reference_name = reference_name
        self.reference = reference
        self.prior_a = reference.a if prior_a is None else prior_a.detach().clone()
        a = self.prior_a
        self.zz = torch.zeros(a.shape[1], a.shape[1], device=a.device, dtype=torch.float64)
        self.zt = torch.zeros(a.shape[1], a.shape[0], device=a.device, dtype=torch.float64)
        self.tt = torch.zeros((), device=a.device, dtype=torch.float64)
        self.yy = torch.zeros_like(self.tt)
        self.tokens = 0
        self.probe = None

    @torch.no_grad()
    def add_batch(self, z, target, reference_output, *, residual=None, output_dtype=None):
        z, target, reference_output = (
            z.reshape(-1, z.shape[-1]),
            target.reshape(-1, target.shape[-1]),
            reference_output.reshape(-1, reference_output.shape[-1]),
        )
        if not all(torch.isfinite(v).all() for v in (z, target, reference_output)):
            raise FloatingPointError("Non-finite whole-projection reconstruction sample")
        self.zz.add_((z.float().T @ z.float()).double())
        self.zt.add_((z.float().T @ target.float()).double())
        self.tt.add_(target.double().square().sum())
        self.yy.add_(reference_output.double().square().sum())
        self.tokens += z.shape[0]
        if self.probe is None and residual is not None:
            self.probe = (
                z[:128].clone(),
                residual.reshape(-1, residual.shape[-1])[:128].clone(),
                reference_output[:128].clone(),
                output_dtype,
            )

    def error(self, a):
        a = a.double()
        squared = ((a @ self.zz) * a).sum() - 2 * (a.T * self.zt).sum() + self.tt
        return float(squared.clamp_min(0) / self.yy.clamp_min(1e-12))

    @torch.no_grad()
    def solve(self):
        if self.tokens <= 0:
            raise ValueError("Output reconstruction requires calibration tokens")
        if not all(
            torch.isfinite(v).all() for v in (self.zz, self.zt, self.tt, self.yy, self.prior_a)
        ):
            raise FloatingPointError("Non-finite ridge statistics or original reference")
        covariance, cross = self.zz / self.tokens, self.zt / self.tokens
        ridge = max(1e-12, 0.01 * float(covariance.diag().mean()))
        system = covariance + ridge * torch.eye(
            len(covariance), device=covariance.device, dtype=covariance.dtype
        )
        rhs = cross + ridge * self.prior_a.double().T
        fitted = torch.linalg.solve(system, rhs).T.float().contiguous()
        if not torch.isfinite(fitted).all():
            raise FloatingPointError("Non-finite ridge solution")
        return fitted, {
            "tokens": self.tokens,
            "lambda": ridge,
            "reference": self.reference_name,
            "fp32_accumulation_nmse_before": self.error(self.prior_a),
            "fp32_accumulation_nmse_fitted": self.error(fitted),
        }

    def actual_probe_error(self, a):
        if self.probe is None:
            return None
        z, residual, reference, output_dtype = self.probe
        # Reproduce the two branch roundings and the final BF16 addition.
        actual = (F.linear(z, a.to(z.dtype)).to(output_dtype) + residual.to(output_dtype)).float()
        return float(
            (actual - reference).square().sum() / reference.square().sum().clamp_min(1e-12)
        )
