"""Bounded stage-A projection using the shared integer implementation."""
from contextlib import contextmanager
from contextvars import ContextVar

from twinquant.inference.linear import NativeInt4Linear

SCRATCH_LIMIT = 512 * 1024**2
# Native hidden split <=32 MiB and output split <=128 MiB run sequentially.
NATIVE_WORKSPACE_RESERVE = 128 * 1024**2
_AVAILABLE_SCRATCH = ContextVar("twinquant_sglang_scratch_budget", default=SCRATCH_LIMIT)


def available_scratch_bytes():
    return _AVAILABLE_SCRATCH.get()


@contextmanager
def scratch_scope(retained_graph_bytes=0):
    if not 0 <= retained_graph_bytes < SCRATCH_LIMIT - NATIVE_WORKSPACE_RESERVE:
        raise ValueError("Retained Graph storage leaves no integer scratch budget")
    token = _AVAILABLE_SCRATCH.set(SCRATCH_LIMIT - retained_graph_bytes)
    try:
        yield
    finally:
        _AVAILABLE_SCRATCH.reset(token)


def scratch_rows(in_features, out_features, rank, bits, group_size, element_size, budget=None):
    budget = available_scratch_bytes() if budget is None else budget
    if min(in_features, out_features, rank, budget) <= 0:
        raise ValueError("Invalid projection scratch geometry")
    groups = (in_features + group_size - 1) // group_size
    hidden_groups = (rank + group_size - 1) // group_size
    per_row = ((groups + hidden_groups) * (group_size * bits // 8 + 2)
               + (in_features + out_features) * element_size)
    rows = (budget - NATIVE_WORKSPACE_RESERVE) // per_row
    if rows < 1:
        raise ValueError("One integer projection row exceeds the scratch budget")
    return rows


class StageAIntegerLinear(NativeInt4Linear):
    """Bounded two-branch integer linear projection for SGLang execution."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.generic_output_calls = 0
        self.processed_rows = 0

    def forward(self, x):
        from twinquant.kernels.projection import integer_forward
        from twinquant.kernels.runtime import _projection_tile_m
        from twinquant.kernels.workspace import operator_role
        from .execution import CAPTURING

        self._check_input(x)
        if x.ndim != 2:
            raise ValueError("SGLang projections require packed two-dimensional rows")
        limit = scratch_rows(
            self.in_features, self.out_features, self.rank,
            self.weight_bits, self.group_size, x.element_size(),
        )
        parts = {
            "l1r": (self.l1r_qweight, self.l1r_scales),
            "rtl2": (self.rtl2_qweight, self.rtl2_scales),
            "e": (self.e_qweight, self.e_scales),
        }

        def run(value):
            tile = _projection_tile_m(value.shape[0], self.out_features, self.weight_bits, self.group_size)
            with operator_role(getattr(self, "workspace_role", "linear")):
                result = integer_forward(
                    value,
                    in_features=self.in_features,
                    out_features=self.out_features,
                    rank=self.rank,
                    bits=self.weight_bits,
                    numerical_mode=self.numerical_mode,
                    parts=parts,
                    smoothing=self.smoothing,
                    bias=self.bias,
                    group_size=self.group_size,
                    output_tile_m=tile,
                )
            if not CAPTURING.get():
                self.generic_output_calls += 1
                self.processed_rows += value.shape[0]
            return result

        if x.shape[0] <= limit:
            return run(x)
        output = x.new_empty((x.shape[0], self.out_features))
        for start in range(0, x.shape[0], limit):
            output[start:start + limit].copy_(run(x[start:start + limit]))
        return output

    def forward_quantized(self, xq, xs, *, dtype):
        from twinquant.kernels.runtime import _projection_tile_m, fused_output, lowrank_hidden
        from twinquant.kernels.workspace import operator_role
        from .execution import CAPTURING

        rows = xq.shape[0]
        native_casts = self.numerical_mode == "qwen"
        tile = _projection_tile_m(rows, self.out_features, self.weight_bits, self.group_size)
        with operator_role(getattr(self, "workspace_role", "linear")):
            hq, hs = lowrank_hidden(
                xq, xs, self.rtl2_qweight, self.rtl2_scales,
                bits=self.weight_bits, k=self.in_features, rank=self.rank,
                native_casts=native_casts, input_dtype=dtype, group_size=self.group_size,
            )
            result = fused_output(
                xq, xs, hq, hs, self.e_qweight, self.e_scales,
                self.l1r_qweight, self.l1r_scales,
                bits=self.weight_bits, n=self.out_features, k=self.in_features,
                rank=self.rank, output_dtype=dtype, native_casts=native_casts,
                bias=self.bias, group_size=self.group_size, tile_m=tile,
            )
        if not CAPTURING.get():
            self.generic_output_calls += 1
            self.processed_rows += rows
        return result
