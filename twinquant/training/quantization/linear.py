"""Training-only projection state, STE quantization and weight-domain rotations."""

from typing import Optional, Tuple, Union
import torch
from torch import Tensor, nn
from twinquant.training.rotations.algebra import RotateModule
from twinquant.training.quantization.reference import symmetric_quant_qdq, symmetric_quant_ste

RotLike = Union[nn.Module, Tensor]


class _LocalTensorSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        data = getattr(value, "data", None)
        if torch.is_tensor(data):
            return data.clone()
        return value.clone() if torch.is_tensor(value) else value

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class TrainingLinear(nn.Linear):
    """State and rotation algebra used by NativeLinear's training forward.

    Input projections fuse R2 inverse @ W @ R1; output projections fuse
    R1 inverse @ W @ R2. Quantization follows the current GS32 training
    contract. Inference projections are independent NativeInt4Linear modules.
    """

    def __init__(self, in_features, out_features, bias=True, rank=64):
        super().__init__(in_features, out_features, bias=bias)
        self.rank = int(rank)
        self.register_buffer("L1", None)
        self.register_buffer("L2", None)
        self.R = RotateModule(
            torch.eye(self.rank, dtype=self.weight.dtype, device=self.weight.device),
            trainable=False,
            compute_fp32=True,
        )
        self.residual_chunk_rows = 256
        self.packed_weight_bits = self.train_act_bits = 4
        self.train_act_groupsize = self.train_hidden_groupsize = 32
        self.packed_lowrank_group_size = self.packed_residual_group_size = 32
        self.packed_lowrank_block_size = self.packed_residual_block_size = 1
        self._force_identity_qdq = False

    def activation_qdq(self, value: Tensor, group_size: int) -> Tensor:
        if self._force_identity_qdq or self.train_act_bits >= 16 or value.numel() == 0:
            return value
        if getattr(self, "_moe_activation_qdq", False):
            from twinquant.training.kernels.activation_qdq import activation_qdq

            result = activation_qdq(value, self.train_act_bits, group_size,
                                    self.training and torch.is_grad_enabled())
            if result is not None:
                return result
        fn = (
            symmetric_quant_ste
            if self.training and torch.is_grad_enabled()
            else symmetric_quant_qdq
        )
        return fn(value, bits=self.train_act_bits, group_size=group_size, block_size=1)

    def weight_qdq(self, value: Tensor, *, part: str, row_start: int = 0) -> Tensor:
        if self._force_identity_qdq:
            return value
        masters = getattr(self, "_v12_weight_scale_masters", None)
        if isinstance(masters, nn.ModuleDict) and part in masters:
            return masters[part](value, row_start=row_start)
        if part in ("l1r", "rtl2"):
            group_size, block_size = (
                self.packed_lowrank_group_size,
                self.packed_lowrank_block_size,
            )
        elif part == "e":
            group_size, block_size = (
                self.packed_residual_group_size,
                self.packed_residual_block_size,
            )
        else:
            raise ValueError(f"Unsupported training weight part: {part}")
        fn = (
            symmetric_quant_ste
            if self.training and torch.is_grad_enabled()
            else symmetric_quant_qdq
        )
        return fn(
            value,
            bits=self.packed_weight_bits,
            group_size=group_size,
            block_size=block_size,
        )

    def _get_R_and_inv(self, dtype: torch.dtype, device: torch.device):
        if getattr(self, "_moe_polar_graph", False) and dtype == torch.float32:
            from twinquant.training.kernels.polar_graph import polar

            values = polar(self.R, inverse=True)
            if values is not None:
                return tuple(value.to(dtype=dtype, device=device) for value in values)
        if hasattr(self.R, "R") and hasattr(self.R, "R_inv"):
            Rm = self.R.R().to(dtype=dtype, device=device)
            Rinv = self.R.R_inv().to(dtype=dtype, device=device)
            return Rm, Rinv
        w = self.R.weight.to(dtype=dtype, device=device)
        return w, w.t()

    def _local_rotation_tensor(self, value):
        if value is None:
            return value
        candidates = [value]
        data = getattr(value, "data", None)
        if data is not None and data is not value:
            candidates.append(data)
        local_tensor = getattr(value, "_local_tensor", None)
        if local_tensor is not None:
            candidates.append(local_tensor)

        for candidate in candidates:
            full_tensor = getattr(candidate, "full_tensor", None)
            if callable(full_tensor):
                try:
                    local = full_tensor()
                    if torch.is_tensor(local):
                        return local
                except Exception:
                    pass
            to_local = getattr(candidate, "to_local", None)
            if callable(to_local):
                try:
                    local = to_local()
                    if torch.is_tensor(local):
                        return local
                except Exception:
                    pass
            nested_local = getattr(candidate, "_local_tensor", None)
            if torch.is_tensor(nested_local):
                return nested_local

        if torch.is_tensor(value) and torch.is_tensor(data) and data is not value:
            return _LocalTensorSTE.apply(value)
        return value

    def _as_mat(
        self, R: Optional[RotLike], inv: bool, dtype: torch.dtype, device: torch.device
    ) -> Optional[Tensor]:
        if R is None:
            return None

        # Cache polar matrices because R() and R_inv() rebuild them.
        if isinstance(R, nn.Module) and hasattr(R, "R") and hasattr(R, "R_inv"):
            M = R.R_inv() if inv else R.R()
            M = self._local_rotation_tensor(M)
            if M.device != device or M.dtype != dtype:
                M = M.to(device=device, dtype=dtype)
            return M

        # Module with .weight
        if isinstance(R, nn.Module) and hasattr(R, "weight"):
            M = R.weight
            M = M.transpose(-1, -2) if inv else M  # Transpose view without copying.
            M = self._local_rotation_tensor(M)
            if M.device != device or M.dtype != dtype:
                M = M.to(device=device, dtype=dtype)
            return M

        # Tensor / Parameter / DTensor-like
        if torch.is_tensor(R) or hasattr(R, "to_local") or hasattr(R, "full_tensor"):
            M = R.transpose(-1, -2) if inv else R
            M = self._local_rotation_tensor(M)
            if M.device != device or M.dtype != dtype:
                M = M.to(device=device, dtype=dtype)
            return M

        raise TypeError(f"Unsupported rotation type: {type(R)}")

    def _fuse_R1_right(self, W: Tensor, R1: Optional[RotLike]) -> Tensor:
        M = self._as_mat(R1, inv=False, dtype=W.dtype, device=W.device)
        if M is None:
            return W
        # Preserve the weight dtype.
        return W @ M

    def _fuse_R1_left_inv(self, W: Tensor, R1: Optional[RotLike]) -> Tensor:
        M = self._as_mat(R1, inv=True, dtype=W.dtype, device=W.device)
        if M is None:
            return W
        return M @ W

    def _fuse_R2_right_lastdim(self, W: Tensor, R2: Optional[RotLike]) -> Tensor:
        M = self._as_mat(R2, inv=False, dtype=W.dtype, device=W.device)
        if M is None:
            return W
        had = int(M.shape[0])
        last = int(W.shape[-1])
        if last % had != 0:
            raise ValueError(f"Last dim {last} not divisible by had_dim {had}")

        X = W.reshape(-1, last // had, had)  # Preserve the weight dtype.
        X = torch.matmul(X, M)  # Keep the weight dtype.
        return X.reshape_as(W)

    def _fuse_R2_left_inv_firstdim(self, W: Tensor, R2: Optional[RotLike]) -> Tensor:
        M = self._as_mat(R2, inv=True, dtype=W.dtype, device=W.device)
        if M is None:
            return W
        had = int(M.shape[0])
        out = int(W.shape[0])
        if out % had != 0:
            raise ValueError(f"Out dim {out} not divisible by had_dim {had}")

        rest = int(W.numel() // out)
        X = W.reshape(out // had, had, rest)
        X = torch.matmul(M.unsqueeze(0), X)
        return X.reshape_as(W)

    def _fuse_lowrank_external(
        self,
        L1: Tensor,
        L2: Tensor,
        R1: Optional[RotLike] = None,
        R2: Optional[RotLike] = None,
        transpose: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """Fuse external rotations into L1/L2 without changing L1 @ L2 semantics."""
        L1 = L1.float()
        L2 = L2.float()
        if not transpose:
            L1_ext = self._fuse_R2_left_inv_firstdim(L1, R2) if R2 is not None else L1
            L2_ext = self._fuse_R1_right(L2, R1) if R1 is not None else L2
        else:
            L1_ext = self._fuse_R1_left_inv(L1, R1) if R1 is not None else L1
            L2_ext = self._fuse_R2_right_lastdim(L2, R2) if R2 is not None else L2
        return L1_ext, L2_ext
