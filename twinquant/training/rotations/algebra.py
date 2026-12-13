"""Orthogonal and invertible polar rotations."""

import torch
import torch.nn as nn


class RotateModule(nn.Module):
    def __init__(self, R_init: torch.Tensor, trainable: bool = True, compute_fp32: bool = True):
        super().__init__()
        self.compute_fp32 = compute_fp32
        self.weight = nn.Parameter(R_init, requires_grad=trainable)

    def forward(self, x: torch.Tensor, transpose: bool = False):
        # Right-multiply batch vectors; transpose=True uses weight.T.
        w = self.weight
        if self.compute_fp32:
            x_f = x.float()
            w_f = w.float()
            w_use = w_f.t() if transpose else w_f
            y_f = x_f @ w_use
            return y_f.to(dtype=x.dtype)
        else:
            w_use = w.t() if transpose else w
            return x @ w_use


class PolarRotateModule(nn.Module):
    def __init__(self, k: int, dtype: torch.dtype, device: torch.device, compute_fp32: bool = True):
        super().__init__()
        self.k = int(k)
        self.compute_fp32 = bool(compute_fp32)

        self.Q = nn.Parameter(torch.eye(self.k, dtype=dtype, device=device))  # Stiefel
        self.A = nn.Parameter(torch.zeros(self.k, self.k, dtype=dtype, device=device))  # Euclid
        self.log_alpha = nn.Parameter(torch.zeros(1, dtype=dtype, device=device))  # Euclid

    def _compute_tensor(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype in (torch.float16, torch.bfloat16):
            return x.float()
        return x

    def _chol_L(self):
        L = torch.tril(self._compute_tensor(self.A))
        d = torch.diagonal(L, 0)
        L = L - torch.diag(d) + torch.diag(torch.exp(d))  # diag positive
        return L

    def S(self):
        L = self._chol_L()
        alpha = torch.exp(self.log_alpha.to(dtype=L.dtype))[0]  # scalar
        return alpha * (L @ L.transpose(-1, -2))

    def S_inv(self):
        L = self._chol_L()
        I = torch.eye(self.k, device=L.device, dtype=L.dtype)
        Sinv = torch.cholesky_solve(I, L)
        alpha = torch.exp(self.log_alpha.to(dtype=L.dtype))[0]  # scalar
        return Sinv / alpha

    def R(self):
        if getattr(self, "_moe_polar_graph", False):
            from twinquant.training.kernels.polar_graph import polar

            values = polar(self)
            if values is not None:
                return values[0]
        S = self.S()
        return self.Q.to(dtype=S.dtype) @ S

    def R_inv(self):
        # (Q S)^{-1} = S^{-1} Q^T
        Sinv = self.S_inv()
        return Sinv @ self.Q.to(dtype=Sinv.dtype).transpose(-1, -2)
