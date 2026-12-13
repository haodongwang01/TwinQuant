"""Shared-input projections using original branch weight pointers.

There are no concatenated weights, persistent unpacked codes or cross-call
activation caches. Branch integer dots, hidden quantization and cast order use
the existing explicit integer kernels.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import torch

from twinquant.kernels.workspace import operator_role
from .projection import (
    NATIVE_WORKSPACE_RESERVE,
    StageAIntegerLinear,
    available_scratch_bytes,
    scratch_rows,
)


@dataclass(frozen=True)
class BranchGroup:
    indices: tuple


def _same_input_contract(a, b):
    if (a.in_features, a.weight_bits, a.group_size) != (b.in_features, b.weight_bits, b.group_size):
        return False
    x, y = a.smoothing, b.smoothing
    if x is None or y is None:
        return x is y
    return (x.device == y.device and x.dtype == y.dtype and x.shape == y.shape
            and torch.equal(x.view(torch.uint8), y.view(torch.uint8)))


class SharedProjection:
    def __init__(self, modules):
        self.modules = tuple(modules)
        self.groups = []
        for i, m in enumerate(self.modules):
            if not isinstance(m, StageAIntegerLinear):
                self.groups.append(BranchGroup((i,)))
                continue
            for j, g in enumerate(self.groups):
                first = self.modules[g.indices[0]]
                if isinstance(first, StageAIntegerLinear) and _same_input_contract(first, m):
                    self.groups[j] = BranchGroup((*g.indices, i))
                    break
            else:
                self.groups.append(BranchGroup((i,)))
        self.groups = tuple(self.groups)
        self.calls = self.shared_quantizations = self.saved_quantizations = 0

    def __call__(self, x):
        from twinquant.kernels.projection import _shared_integer_forward
        from twinquant.kernels.runtime import _projection_tile_m, quantize_pack
        from .execution import CAPTURING

        if x.ndim != 2:
            raise ValueError("Expected packed projection rows")
        results = [None] * len(self.modules)
        recording = not CAPTURING.get()
        self.calls += int(recording)
        for group in self.groups:
            branches = [self.modules[i] for i in group.indices]
            if len(branches) == 1:
                results[group.indices[0]] = branches[0](x)
                continue
            for m in branches:
                m._check_input(x)
            limit = min(
                scratch_rows(m.in_features, m.out_features, m.rank, m.weight_bits, m.group_size, x.element_size())
                for m in branches
            )
            if x.shape[0] > limit:
                for i, m in zip(group.indices, branches, strict=True):
                    results[i] = x.new_empty((x.shape[0], m.out_features))
            for start in range(0, x.shape[0], limit):
                value = x[start:start + limit]
                first = branches[0]
                quantized = quantize_pack(
                    value, bits=first.weight_bits, smoothing=first.smoothing, group_size=first.group_size
                )
                if recording:
                    self.shared_quantizations += 1
                    self.saved_quantizations += len(branches) - 1
                for i, m in zip(group.indices, branches, strict=True):
                    parts = {
                        name: (getattr(m, name + "_qweight"), getattr(m, name + "_scales"))
                        for name in ("rtl2", "l1r", "e")
                    }
                    with operator_role(getattr(m, "workspace_role", f"branch.{i}")):
                        out = _shared_integer_forward(
                            value,
                            quantized=quantized,
                            hidden=None,
                            in_features=m.in_features,
                            out_features=m.out_features,
                            rank=m.rank,
                            bits=m.weight_bits,
                            numerical_mode=m.numerical_mode,
                            parts=parts,
                            bias=m.bias,
                            group_size=m.group_size,
                            output_tile_m=_projection_tile_m(
                                value.shape[0], m.out_features, m.weight_bits, m.group_size
                            ),
                        )
                    if recording:
                        m.generic_output_calls += 1
                        m.processed_rows += value.shape[0]
                    if x.shape[0] > limit:
                        results[i][start:start + limit].copy_(out)
                    else:
                        results[i] = out
                    del out
                del quantized
        return tuple(results)

    def forward_quantized(self, xq, xs, *, dtype):
        from .execution import CAPTURING
        recording = not CAPTURING.get()
        if recording:
            self.calls += 1
            self.shared_quantizations += 1
            self.saved_quantizations += len(self.modules) - 1
        return tuple(m.forward_quantized(xq, xs, dtype=dtype) for m in self.modules)


_execution = ContextVar("twinquant_shared_projection_execution", default=None)


@contextmanager
def projection_scope(metadata):
    token = _execution.set(metadata)
    try:
        yield
    finally:
        _execution.reset(token)


def qkv_candidate_eligible(rows, *, adaptive=False):
    metadata = _execution.get()
    if metadata is None or metadata.valid_rows != metadata.physical_rows:
        return False
    if adaptive:
        return (1 <= rows <= 64) if metadata.phase == "decode" else (metadata.phase == "prefill" and rows > 0)
    if metadata.phase == "decode":
        return rows in (1, 2, 4, 8, 16, 32)
    return metadata.phase == "prefill" and metadata.long_prefill and rows >= 1024


def gate_up_scratch_rows(gate, up, element_size, budget=None):
    """Bound both projection outputs, SiLU temporary and chunk output together."""
    budget = available_scratch_bytes() if budget is None else budget
    if gate.in_features != up.in_features or gate.out_features != up.out_features:
        raise ValueError("gate/up dimensions disagree")
    packed = 0
    for module in (gate, up):
        if isinstance(module, StageAIntegerLinear):
            groups = (module.in_features + module.group_size - 1) // module.group_size
            hidden_groups = (module.rank + module.group_size - 1) // module.group_size
            packed += (groups + hidden_groups) * (module.group_size * module.weight_bits // 8 + 2)
    per_row = packed + (gate.in_features + 4 * gate.out_features) * element_size
    rows = (budget - NATIVE_WORKSPACE_RESERVE) // per_row
    if rows < 1:
        raise ValueError("One gate/up row exceeds the shared scratch budget")
    return rows


class JointQKV(SharedProjection):
    """One output submission, preserving independent branch dots and casts."""
    def __init__(self, modules, *, max_joint_rows=32):
        super().__init__(modules)
        self.joint_calls = 0
        self.max_joint_rows = max_joint_rows
        self.joint_eligible = (
            len(self.modules) == 3
            and len(self.groups) == 1
            and all(
                isinstance(m, StageAIntegerLinear)
                and m.weight_bits == 4
                and m.rank == 64
                and m.numerical_mode == self.modules[0].numerical_mode
                for m in self.modules
            )
        )
        if self.joint_eligible:
            from twinquant.kernels.qkv import extension
            extension()

    def forward_quantized(self, xq, xs, *, dtype):
        if not self.joint_eligible or not 1 <= xq.shape[0] <= self.max_joint_rows:
            return super().forward_quantized(xq, xs, dtype=dtype)
        from twinquant.kernels.qkv import joint_values
        from twinquant.kernels.runtime import lowrank_hidden
        from .execution import CAPTURING

        first = self.modules[0]
        operands = []
        for index, m in enumerate(self.modules):
            with operator_role(getattr(m, "workspace_role", f"branch.{index}")):
                hq, hs = lowrank_hidden(
                    xq, xs, m.rtl2_qweight, m.rtl2_scales,
                    bits=4, k=m.in_features, rank=64,
                    native_casts=m.numerical_mode == "qwen",
                    input_dtype=dtype, group_size=m.group_size,
                )
            operands.extend((hq, hs, m.e_qweight, m.e_scales, m.l1r_qweight, m.l1r_scales))
        result = joint_values(
            xq, xs, operands, [m.bias for m in self.modules],
            k=first.in_features, group_size=first.group_size,
            output_dtype=dtype, native_casts=first.numerical_mode == "qwen",
        )
        if not CAPTURING.get():
            self.calls += 1
            self.joint_calls += 1
            self.shared_quantizations += 1
            self.saved_quantizations += 2
            for m in self.modules:
                m.processed_rows += xq.shape[0]
        return result

    def __call__(self, x):
        if not self.joint_eligible or not 1 <= x.shape[0] <= self.max_joint_rows:
            return super().__call__(x)
        from twinquant.kernels.runtime import quantize_pack
        for m in self.modules:
            m._check_input(x)
        if x.ndim != 2:
            raise ValueError("Expected packed QKV rows")
        first = self.modules[0]
        xq, xs = quantize_pack(x, bits=4, smoothing=first.smoothing, group_size=first.group_size)
        return self.forward_quantized(xq, xs, dtype=x.dtype)
