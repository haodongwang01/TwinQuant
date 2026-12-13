"""Bounded projection-local learning of the existing native polar transform."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import time

import torch
from torch.nn import functional as F

from twinquant.training.quantization.reference import symmetric_quant_qdq
from twinquant.training.stages.telemetry import polar_statistics
from twinquant.training.stages.gptq.reconstruction import ProjectionReference


@dataclass(frozen=True)
class RankTrainingConfig:
    steps: int = 128
    q_only_steps: int = 96
    batch_tokens: int = 256
    train_blocks: int = 24
    validation_blocks: int = 8
    validation_tokens: int = 128
    interval: int = 16
    step_start: float = 0.02
    step_end: float = 0.002
    a_lr: float = 2e-4
    alpha_lr: float = 5e-5
    spread_weight: float = 0.0
    s_regularization: float = 1e-3
    seed: int = 0

    def __post_init__(self):
        if (
            min(
                self.steps,
                self.batch_tokens,
                self.train_blocks,
                self.validation_blocks,
                self.validation_tokens,
                self.interval,
            )
            <= 0
            or not 0 <= self.q_only_steps <= self.steps
        ):
            raise ValueError("Rank training sizes and step counts must be positive")
        values = (
            self.step_start,
            self.step_end,
            self.a_lr,
            self.alpha_lr,
            self.spread_weight,
            self.s_regularization,
        )
        if not all(math.isfinite(v) and v >= 0 for v in values) or min(values[:4]) <= 0:
            raise ValueError("Rank training rates must be finite and positive")


def qdq_ste(value, bits=4, group_size=32):
    # Exact reference forward, identity backward; unlike x+(qdq-x).detach(),
    # subtraction/addition in FP16 cannot perturb the quantized forward value.
    result = symmetric_quant_qdq(value, bits=bits, group_size=group_size, block_size=1)
    return result + (value - value.detach()) if torch.is_grad_enabled() else result


def concentration(hidden, group_size=32):
    group_size = min(group_size, hidden.shape[-1])
    value = F.pad(hidden.float(), (0, (-hidden.shape[-1]) % group_size))
    groups = value.reshape(-1, value.shape[-1] // group_size, group_size)
    energy = groups.square().mean(-1, keepdim=True)
    normalized_square = groups.square() / energy.clamp_min(1e-12)
    return normalized_square.square().mean()


@torch.no_grad()
def cayley_step(q, gradient, step):
    # Only the 64x64 optimizer algebra uses FP64. Repeated FP32 solves of
    # near-identity systems drift systematically away from orthogonality.
    q64, g64 = q.double(), gradient.double()
    tangent = 0.5 * (q64.T @ g64 - g64.T @ q64)
    norm = tangent.norm()
    before = q.clone()
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite Q tangent gradient")
    if float(norm) > 1e-12:
        tangent = tangent / (norm / math.sqrt(len(q)))
        eye = torch.eye(len(q), device=q.device, dtype=torch.float64)
        update = torch.linalg.solve(eye + 0.5 * step * tangent, eye - 0.5 * step * tangent)
        q.copy_((q64 @ update).to(q.dtype))
    return {
        "gradient_norm": float(gradient.norm()),
        "tangent_gradient_norm": float(norm),
        "q_relative_step": float((q - before).norm() / before.norm().clamp_min(1e-12)),
    }


@torch.no_grad()
def native_reference(module):
    if module.weight_coordinates != "native":
        raise ValueError("Rank learning must start from native original floating factors")
    scale = module._smooth_ref()() if module._smooth_ref else None
    a, b = module.factors(scale)
    e = torch.cat(
        [
            module.residual_rows(i, min(i + module.residual_chunk_rows, module.out_features), scale)
            for i in range(0, module.out_features, module.residual_chunk_rows)
        ]
    )
    return ProjectionReference(a.clone(), b.clone(), e.clone())


class LocalProjection:
    """Fixed inputs/targets and residual; only QS participates in backward."""

    def __init__(self, module, scaled_blocks, reference, residual, config):
        if len(scaled_blocks) != config.train_blocks + config.validation_blocks:
            raise ValueError(
                "Local training must have separate train/validation calibration blocks"
            )
        self.module, self.reference = module, reference
        self.scale = module._smooth_ref()() if module._smooth_ref else None
        if self.scale is not None:
            self.scale = self.scale.detach()
        r1, r2 = module.rotations()
        a, b = module._fuse_lowrank_external(module.L1, module.L2, r1, r2, module.transpose)
        self.a0, self.b0 = a.detach(), b.detach()
        self.s0 = module.R.S().detach().clone()
        self.s_energy = self.s0.square().sum().clamp_min(1e-12)
        self.train = self._data(scaled_blocks[: config.train_blocks], residual)
        validation = [
            x.reshape(-1, x.shape[-1])[
                torch.linspace(
                    0,
                    x.numel() // x.shape[-1] - 1,
                    min(config.validation_tokens, x.numel() // x.shape[-1]),
                    device=x.device,
                ).long()
            ]
            for x in scaled_blocks[config.train_blocks :]
        ]
        self.validation = self._data(validation, residual)
        self.spread_normalizer = 1.0
        with torch.no_grad():
            _, h, _ = self.forward(
                self.train,
                torch.arange(min(config.batch_tokens, len(self.train[0])), device=a.device),
            )
            self.spread_normalizer = float(concentration(h, self.module.train_hidden_groupsize).clamp_min(1e-12))

    @torch.no_grad()
    def _data(self, blocks, residual):
        inputs, targets, errors = [], [], []
        for block in blocks:
            x = block.reshape(-1, block.shape[-1])
            # Routed experts may receive zero tokens in individual blocks.
            # Split boundaries were fixed before this point; do not let empty
            # blocks enter a quantizer or move tokens across that boundary.
            if not x.numel():
                continue
            xq = symmetric_quant_qdq(x, bits=4, group_size=self.module.train_act_groupsize)
            inputs.append(xq)
            targets.append(self.reference.output(x))
            errors.append(
                torch.cat(
                    [
                        F.linear(
                            xq,
                            residual[start : start + self.module.residual_chunk_rows].to(xq.dtype),
                        )
                        for start in range(
                            0, self.module.out_features, self.module.residual_chunk_rows
                        )
                    ],
                    -1,
                )
            )
        return tuple(torch.cat(items) for items in (inputs, targets, errors))

    def forward(self, data, indices):
        x, target, residual = (v[indices] for v in data)
        rotation = self.module.R
        a, b = self.a0 @ rotation.R(), rotation.R_inv() @ self.b0
        if self.scale is not None:
            b = b * self.scale[None, :]
        aq, bq = (qdq_ste(v, group_size=self.module.packed_lowrank_group_size) for v in (a, b))
        hidden = F.linear(x, bq.to(x.dtype)).half()
        hq = qdq_ste(hidden, group_size=self.module.train_hidden_groupsize)
        output = F.linear(hq, aq.half()).to(x.dtype) + residual
        loss = (output.float() - target).square().sum() / target.square().sum().clamp_min(1e-12)
        return loss, hidden, hq

    @torch.no_grad()
    def measure(self):
        indices = torch.arange(len(self.validation[0]), device=self.a0.device)
        loss, hidden, hq = self.forward(self.validation, indices)
        return {
            "output_nmse": float(loss),
            "hidden_nmse": float(
                (hidden.float() - hq.float()).square().sum()
                / hidden.float().square().sum().clamp_min(1e-12)
            ),
            "concentration": float(concentration(hidden, self.module.train_hidden_groupsize)),
            "zero_fraction": float((hq == 0).float().mean()),
        }


def train_projection(
    module, scaled_blocks, reference, residual, config, *, name, stop_requested=None,
    use_graph=False,
):
    if module.weight_coordinates != "native" or module.packed_weight_bits != 4:
        raise ValueError("Local QS learning requires a native W4 projection")
    if any(p.requires_grad for p in module.parameters()):
        raise ValueError("Local training owns the complete trainable whitelist")
    started = time.monotonic()
    with torch.no_grad():
        local = LocalProjection(module, scaled_blocks, reference, residual, config)
    rotation = module.R
    initial = {k: p.detach().clone() for k, p in rotation.state_dict().items()}
    best_state = {k: p.clone() for k, p in initial.items()}
    baseline = local.measure()
    best, best_step = baseline, 0
    history = [{"step": 0, **baseline, "transform": polar_statistics(rotation)}]
    seed = config.seed + int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
    generator = torch.Generator(device=rotation.Q.device).manual_seed(seed)
    optimizer = torch.optim.Adam(
        [
            {"params": [rotation.A], "lr": config.a_lr},
            {"params": [rotation.log_alpha], "lr": config.alpha_lr},
        ]
    )
    failure = None
    gradient_components = {}
    graph, graph_builds, graph_seconds = None, 0, 0.0

    def objective(indices):
        output_loss, hidden, _ = local.forward(local.train, indices)
        spread = concentration(hidden, module.train_hidden_groupsize) / local.spread_normalizer
        regularizer = (rotation.S() - local.s0).square().sum() / local.s_energy
        loss = output_loss + config.spread_weight * spread + config.s_regularization * regularizer
        return loss, output_loss, spread

    try:
        rotation.Q.requires_grad_(True)
        permutation, cursor = None, 0
        for step in range(1, config.steps + 1):
            if stop_requested and stop_requested():
                raise InterruptedError("Local rank training reached its deadline")
            if step == config.q_only_steps + 1:
                graph = None
                rotation.A.requires_grad_(True)
                rotation.log_alpha.requires_grad_(True)
            if permutation is None or cursor + config.batch_tokens > len(permutation):
                permutation = torch.randperm(
                    len(local.train[0]), device=rotation.Q.device, generator=generator
                )
                cursor = 0
            indices = permutation[cursor : cursor + config.batch_tokens]
            cursor += config.batch_tokens
            optimizer.zero_grad(set_to_none=True)
            rotation.Q.grad = None
            with torch.enable_grad():
                if use_graph and step > 1:
                    

                    if graph is None:
                        graph = LocalGraph(objective, indices, rotation.parameters())
                        graph_builds += 1
                        graph_seconds += graph.setup_seconds
                    loss, output_loss, spread = graph(indices)
                else:
                    loss, output_loss, spread = objective(indices)
                if step == 1:
                    for label, component in (("output", output_loss), ("spread", spread)):
                        grad = torch.autograd.grad(component, rotation.Q, retain_graph=True)[0]
                        tangent = 0.5 * (rotation.Q.T @ grad - grad.T @ rotation.Q)
                        gradient_components[label] = {
                            "raw_norm": float(grad.norm()),
                            "tangent_norm": float(tangent.detach().norm()),
                        }
                if not use_graph or step == 1:
                    loss.backward()
            if not torch.isfinite(loss) or any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for p in rotation.parameters()
            ):
                failure = "nonfinite_loss_or_gradient"
                break
            eta = config.step_end + 0.5 * (config.step_start - config.step_end) * (
                1 + math.cos(math.pi * (step - 1) / max(1, config.steps - 1))
            )
            update = cayley_step(rotation.Q, rotation.Q.grad, eta)
            if step > config.q_only_steps:
                optimizer.step()
            # No eager autograd node may cross into a later graph-capture phase.
            del loss, output_loss, spread
            if step == 1:
                del component, grad, tangent
            if step % config.interval == 0 or step == config.steps:
                stats = polar_statistics(rotation)
                if stats["q_orthogonality_error"] > 1e-5 or stats["condition"] > 10:
                    failure = "invalid_transform"
                    break
                value = local.measure()
                history.append({"step": step, **value, **update, "transform": stats})
                if (
                    all(math.isfinite(v) for v in value.values())
                    and value["output_nmse"] < best["output_nmse"]
                ):
                    best, best_step = value, step
                    best_state = {k: p.detach().clone() for k, p in rotation.state_dict().items()}
    finally:
        with torch.no_grad():
            rotation.load_state_dict(best_state)
        rotation.requires_grad_(False)
        for p in rotation.parameters():
            p.grad = None
    return {
        "config": asdict(config),
        "projection": name,
        "baseline": baseline,
        "best": best,
        "best_step": best_step,
        "history": history,
        "gradient_components": gradient_components,
        "transform": polar_statistics(rotation),
        "failure": failure,
        "elapsed_seconds": time.monotonic() - started,
        **({"execution": {"backend": "cuda_graph", "captures": graph_builds,
                          "capture_seconds": graph_seconds}} if use_graph else {}),
        "relative_output_improvement": 1
        - best["output_nmse"] / max(baseline["output_nmse"], 1e-12),
    }


# --- Merged CUDA Graph helper (formerly local_graph.py) ---

import time

import torch


class LocalGraph:
    """Sampling, optimizers and validation remain outside this stable subgraph."""

    def __init__(self, objective, indices, parameters):
        started = time.perf_counter()
        self.indices = indices.clone()
        self.parameters = tuple(parameters)
        self.graph = torch.cuda.CUDAGraph()
        device = indices.device
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with torch.cuda.device(device), torch.cuda.stream(stream), torch.enable_grad():
            # Release each autograd graph before capture so AccumulateGrad does
            # not retain a producer from a different stream or previous step.
            for _ in range(3):
                for parameter in self.parameters:
                    parameter.grad = None
                values = objective(self.indices)
                values[0].backward()
                del values
            for parameter in self.parameters:
                parameter.grad = None
            with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
                values = objective(self.indices)
                values[0].backward()
            self.values = tuple(value.detach() for value in values)
            self.gradients = tuple(parameter.grad for parameter in self.parameters)
            del values
        current.wait_stream(stream)
        stream.synchronize()
        self.setup_seconds = time.perf_counter() - started

    def __call__(self, indices):
        if indices.shape != self.indices.shape or indices.device != self.indices.device:
            raise ValueError("Local graph sampling shape/device changed")
        with torch.cuda.device(self.indices.device):
            self.indices.copy_(indices)
            self.graph.replay()
        for parameter, gradient in zip(self.parameters, self.gradients):
            parameter.grad = gradient
        return self.values
