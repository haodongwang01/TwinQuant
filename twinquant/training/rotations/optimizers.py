# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# This code is originally from: https://github.com/JunLi-Galios/Optimization-on-Stiefel-Manifold-via-Cayley-Transform/blob/master/stiefel_optimizer.py
import random
import torch
from torch.optim.optimizer import Optimizer


def unit(v, dim: int = 1, eps: float = 1e-8):
    vnorm = norm(v, dim)
    return v / vnorm.add(eps), vnorm


def norm(v, dim: int = 1):
    assert len(v.size()) == 2
    return v.norm(p=2, dim=dim, keepdim=True)


def matrix_norm_one(W):
    out = torch.abs(W)
    out = torch.sum(out, dim=0)
    out = torch.max(out)
    return out


def Cayley_loop(X, W, tan_vec, t):  #
    [n, p] = X.size()
    Y = X + t * tan_vec
    for _ in range(5):
        Y = X + t * torch.matmul(W, 0.5 * (X + Y))
    return Y.t()


def qr_retraction(tan_vec):  # tan_vec, p-by-n, p <= n
    [p, n] = tan_vec.size()
    tan_vec = tan_vec.t()
    q, r = torch.linalg.qr(tan_vec)
    d = torch.diag(r, 0)
    ph = d.sign()
    q = q * ph.expand_as(q)
    q = q.t()
    return q


episilon = 1e-8


def _rank0() -> bool:
    try:
        import torch.distributed as dist

        return (not dist.is_available()) or (not dist.is_initialized()) or (dist.get_rank() == 0)
    except Exception:
        return True


# -----------------------------
# Select the manifold per parameter.
# Either parameter annotation can override the group default:
#   1) p._is_stiefel = True/False
#   2) p._manifold = "stiefel" / "euclid"
# Otherwise use the group stiefel flag and parameter shape.
# -----------------------------
def _param_wants_stiefel(p) -> bool | None:
    flag = getattr(p, "_is_stiefel", None)
    if flag is not None:
        return bool(flag)

    m = getattr(p, "_manifold", None)
    if m is None:
        return None
    m = str(m).lower()
    if m in ("stiefel", "orth", "orthogonal", "cayley"):
        return True
    if m in ("euclid", "euc", "sgd", "adam", "none"):
        return False
    return None


class SGDG(Optimizer):
    def __init__(
        self,
        params,
        lr,
        momentum=0,
        dampening=0,
        weight_decay=0,
        nesterov=False,
        stiefel=False,
        # ---- DEBUG flags ----
        debug: bool = False,
        debug_every: int = 1,
        debug_max_params: int = 16,
        debug_print_ortho: bool = False,
        retraction_interval: int | None = None,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
            stiefel=stiefel,
            retraction_interval=retraction_interval,
        )
        super().__init__(params, defaults)

        self._debug = debug
        self._debug_every = max(int(debug_every), 1)
        self._debug_max_params = max(int(debug_max_params), 1)
        self._debug_print_ortho = bool(debug_print_ortho)
        self._debug_step = 0
        self._last_grad_stats = {}

    def _capture_group_grad_stats(self):
        stats = {}
        for group in self.param_groups:
            group_name = group.get("group_name")
            if not group_name:
                continue
            sum_sq = 0.0
            max_abs = 0.0
            count = 0
            tangent_sum_sq = 0.0
            tangent_count = 0
            for param in group.get("params", []):
                if param.grad is None:
                    continue
                grad = param.grad.detach().float()
                sum_sq += float(grad.pow(2).sum().item())
                max_abs = max(max_abs, float(grad.abs().max().item()))
                count += 1
                wants_stiefel = _param_wants_stiefel(param)
                if wants_stiefel is None:
                    wants_stiefel = bool(group.get("stiefel", False))
                if wants_stiefel and param.ndim >= 2:
                    x = param.detach().float().reshape(param.shape[0], -1)
                    g = grad.reshape_as(x)
                    # SGDG constrains rows (X X^T = I), so project the raw
                    # gradient into T_X St using G - sym(GX^T)X.
                    gx_t = g @ x.transpose(0, 1)
                    symmetric = 0.5 * (gx_t + gx_t.transpose(0, 1))
                    tangent = g - symmetric @ x
                    tangent_sum_sq += float(tangent.square().sum().item())
                    tangent_count += 1
            stats[f"grad_{group_name}_l2"] = float(sum_sq**0.5)
            stats[f"grad_{group_name}_max_abs"] = float(max_abs)
            stats[f"grad_{group_name}_count"] = float(count)
            stats[f"projected_tangent_{group_name}_l2"] = float(tangent_sum_sq**0.5)
            stats[f"projected_tangent_{group_name}_count"] = float(tangent_count)
        self._last_grad_stats = stats

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        self._capture_group_grad_stats()

        if self._debug:
            self._debug_step += 1
            do_print = _rank0() and (self._debug_step % self._debug_every == 0)
        else:
            do_print = False

        for group in self.param_groups:
            momentum = group["momentum"]
            stiefel_default = group["stiefel"]

            printed = 0

            for p in group["params"]:
                if p.grad is None:
                    continue

                # View the parameter as a matrix.
                p_view = p.data.view(p.size()[0], -1)

                # -----------------------------
                # Choose the parameter update rule.
                # Prefer parameter annotations; otherwise use the group flag and shape.
                # -----------------------------
                override = _param_wants_stiefel(p)
                if override is None:
                    unity, _ = unit(p_view)
                    use_stiefel = bool(stiefel_default and (unity.size(0) <= unity.size(1)))
                else:
                    use_stiefel = bool(override)
                    # The identity matrix is only needed for a Stiefel update.
                    if use_stiefel:
                        unity, _ = unit(p_view)

                branch = "STIEFEL(Cayley)" if use_stiefel else "SGD"

                # ---- DEBUG PRINT ----
                if do_print and printed < self._debug_max_params:
                    name = getattr(p, "_debug_name", "<unnamed>")
                    cls = p.__class__.__name__
                    msg = (
                        f"[SGDG][step={self._debug_step}] {name} "
                        f"class={cls} p.shape={tuple(p.shape)} view.shape={tuple(p_view.shape)} "
                        f"group.stiefel={stiefel_default} override={override} -> branch={branch}"
                    )

                    if self._debug_print_ortho and use_stiefel:
                        # For p <= n, the Stiefel constraint is X @ X.T = I_p.
                        X = p_view.float()
                        rdim, cdim = X.shape
                        I = torch.eye(rdim, device=X.device, dtype=X.dtype)
                        err = (X @ X.t() - I).abs().max().item()
                        msg += f"  max|XXt-I|={err:.6g}"

                    print(msg)
                    printed += 1

                if use_stiefel:
                    lr = group["lr"]
                    compute_dtype = torch.float32

                    unity_fp32 = unity.to(dtype=compute_dtype)
                    g = p.grad.data.view(p.size()[0], -1).to(dtype=compute_dtype)

                    # Periodically retract onto the manifold with QR.
                    param_state = self.state[p]
                    param_state["retraction_step"] = param_state.get("retraction_step", 0) + 1
                    interval = group.get("retraction_interval")
                    retract = (
                        random.randint(1, 101) == 1
                        if interval is None
                        else interval > 0 and param_state["retraction_step"] % interval == 0
                    )
                    if retract:
                        unity_fp32 = qr_retraction(unity_fp32)
                    if "momentum_buffer" not in param_state:
                        param_state["momentum_buffer"] = torch.zeros(
                            g.t().size(), device=g.device, dtype=compute_dtype
                        )

                    V = param_state["momentum_buffer"]  # fp32
                    V.mul_(momentum).add_(g.t(), alpha=-1.0)

                    MX = torch.mm(V, unity_fp32)
                    XMX = torch.mm(unity_fp32, MX)
                    XXMX = torch.mm(unity_fp32.t(), XMX)
                    W_hat = MX - 0.5 * XXMX
                    W = W_hat - W_hat.t()

                    t = 0.5 * 2 / (matrix_norm_one(W) + episilon)
                    alpha = min(t, lr)

                    p_new = Cayley_loop(unity_fp32.t(), W, V, alpha)
                    V_new = torch.mm(W, unity_fp32.t())

                    p.data.copy_(p_new.view(p.size()).to(dtype=p.data.dtype))
                    V.copy_(V_new)

                else:
                    d_p = p.grad.data

                    weight_decay = group.get("weight_decay", 0.0)
                    if weight_decay != 0:
                        d_p = d_p.add(p.data, alpha=weight_decay)

                    if momentum != 0:
                        dampening = group["dampening"]
                        nesterov = group["nesterov"]

                        param_state = self.state[p]
                        if "momentum_buffer" not in param_state:
                            buf = param_state["momentum_buffer"] = d_p.clone()
                        else:
                            buf = param_state["momentum_buffer"]
                            # -----------------------------
                            # Use the current in-place addition signature.
                            # -----------------------------
                            buf.mul_(momentum).add_(d_p, alpha=(1.0 - dampening))

                        if nesterov:
                            d_p = d_p.add(buf, alpha=momentum)
                        else:
                            d_p = buf

                    # -----------------------------
                    # Apply the Euclidean update in place.
                    # -----------------------------
                    p.data.add_(d_p, alpha=-group["lr"])

        return loss
