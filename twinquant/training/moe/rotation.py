"""Batched expert SGDG candidate with the original per-parameter state layout."""

from collections import defaultdict

import torch

from twinquant.training.rotations.optimizers import SGDG, _param_wants_stiefel, qr_retraction


def _mm(left, right):
    # cuBLAS batched FP32 GEMMs use a different accumulation order from mm.
    # Preserve the native CUDA products while batching elementwise algebra.
    if left.is_cuda:
        return torch.stack([torch.mm(a, b) for a, b in zip(left.unbind(), right.unbind())])
    return left @ right


def stiefel_update(unity, gradient, velocity, momentum, rate):
    """The unchanged five-iteration update, also used inside pilot graphs."""
    velocity.mul_(momentum).add_(gradient, alpha=-1.0)
    mx = _mm(velocity, unity)
    xmx = _mm(unity, mx)
    xxmx = _mm(unity.transpose(-1, -2), xmx)
    w_hat = mx - 0.5 * xxmx
    w = w_hat - w_hat.transpose(-1, -2)
    maximum = w.abs().sum(dim=-2).amax(dim=-1)
    alpha = (1.0 / (maximum + 1e-8)).clamp_max(rate)[:, None, None]
    x = unity.transpose(-1, -2)
    result = x + alpha * velocity
    for _ in range(5):
        result = x + alpha * _mm(w, 0.5 * (x + result))
    return result.transpose(-1, -2), _mm(w, x)


class BatchedSGDG(SGDG):
    """Batch independent rank-64 updates; keep global rotations on native SGDG."""

    @torch.no_grad()
    def step(self, closure=None):
        if self._debug or any(group.get("group_name") for group in self.param_groups):
            return super().step(closure)
        loss = closure() if closure is not None else None
        original, native, batches = self.param_groups, [], []
        for group in original:
            candidates, remaining = [], []
            for parameter in group["params"]:
                override = _param_wants_stiefel(parameter)
                enabled = group["stiefel"] if override is None else override
                eligible = (enabled and parameter.shape == (64, 64)
                            and parameter.dtype == torch.float32
                            and parameter.is_contiguous()
                            and group.get("retraction_interval") is not None)
                (candidates if eligible else remaining).append(parameter)
            if remaining:
                native.append({**group, "params": remaining})
            if candidates:
                batches.append((group, candidates))
        try:
            self.param_groups = native
            super().step()
        finally:
            self.param_groups = original
        for group, candidates in batches:
            by_device = defaultdict(list)
            for parameter in candidates:
                if parameter.grad is not None:
                    by_device[parameter.device].append(parameter)
            for parameters in by_device.values():
                self._batch(group, parameters)
        return loss

    def _batch(self, group, parameters):
        by_retraction = defaultdict(list)
        for parameter in parameters:
            state = self.state[parameter]
            state["retraction_step"] = state.get("retraction_step", 0) + 1
            interval = group["retraction_interval"]
            by_retraction[interval > 0 and state["retraction_step"] % interval == 0].append(parameter)
        for retract, selected in by_retraction.items():
            value = torch.stack(selected)
            unity = value / value.norm(p=2, dim=-1, keepdim=True).add(1e-8)
            if retract:
                # Large batched QR differs at near-zero entries on real weights.
                # Preserve each native factorization at the periodic boundary.
                unity = torch.stack([qr_retraction(matrix) for matrix in unity.unbind()])
            buffers = []
            for parameter in selected:
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros((64, 64), device=parameter.device,
                                                            dtype=torch.float32)
                buffers.append(state["momentum_buffer"])
            velocity = torch.stack(buffers)
            gradient = torch.stack([p.grad for p in selected]).transpose(-1, -2)
            if getattr(self, "_moe_update_graphs", False) and unity.is_cuda:
                from twinquant.training.kernels.rotation_update_graph import update

                # QR remains above this boundary, with its original batch size.
                for start in range(0, len(selected), 256):
                    end = start + 256
                    result, next_velocity = update(unity[start:end], gradient[start:end],
                                                   velocity[start:end], group["momentum"], group["lr"])
                    torch._foreach_copy_(selected[start:end], list(result.unbind()))
                    torch._foreach_copy_(buffers[start:end], list(next_velocity.unbind()))
            else:
                result, velocity = stiefel_update(unity, gradient, velocity, group["momentum"], group["lr"])
                torch._foreach_copy_(selected, list(result.unbind()))
                torch._foreach_copy_(buffers, list(velocity.unbind()))


def install_batched_rotation(optimizers, *, graphs=False):
    """Retain optimizer objects, parameter groups and checkpoint state keys."""
    for optimizer in optimizers:
        if type(optimizer) is SGDG:
            optimizer.__class__ = BatchedSGDG
        if type(optimizer) is BatchedSGDG:
            optimizer._moe_update_graphs = graphs
