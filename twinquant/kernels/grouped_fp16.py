"""Training FP16 grouped GEMM with GPU-resident jagged row boundaries.

PyTorch's installed FP16 grouped operator falls back to host loops. This
candidate retains FP16 operands/output and FP32 accumulation without a route
transfer or token-capacity padding. Native dW reductions remain separate.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped(A, W, Ends, Out, Groups: tl.constexpr, K: tl.constexpr,
             N: tl.constexpr, AS0: tl.constexpr, AS1: tl.constexpr,
             WS0: tl.constexpr, WS1: tl.constexpr, WS2: tl.constexpr,
             Programs: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
             BK: tl.constexpr):
    task = tl.program_id(0)
    first_task, start = 0, 0
    for expert in range(Groups):
        stop = tl.load(Ends + expert)
        rows = stop - start
        columns = tl.cdiv(N, BN)
        tasks = tl.cdiv(rows, BM) * columns
        while task >= first_task and task < first_task + tasks:
            local = task - first_task
            row = local // columns * BM + tl.arange(0, BM)
            column = local % columns * BN + tl.arange(0, BN)
            inner = tl.arange(0, BK)
            accumulator = tl.zeros((BM, BN), tl.float32)
            for offset in range(tl.cdiv(K, BK)):
                k = offset * BK + inner
                left = tl.load(A + (start + row[:, None]) * AS0 + k[None, :] * AS1,
                               (row[:, None] < rows) & (k[None, :] < K), other=0)
                right = tl.load(W + expert * WS0 + k[:, None] * WS1 + column[None, :] * WS2,
                                (k[:, None] < K) & (column[None, :] < N), other=0)
                accumulator = tl.dot(left, right, accumulator)
            tl.store(Out + (start + row[:, None]) * N + column[None, :],
                     accumulator.to(tl.float16), (row[:, None] < rows) & (column[None, :] < N))
            task += Programs
        first_task += tasks
        start = stop


def grouped_fp16(inputs, weights, ends):
    """Compute A[M,K] @ W[E,K,N], with all expert offsets on the GPU."""
    if (inputs.dtype != torch.float16 or weights.dtype != torch.float16
            or not inputs.is_cuda or weights.device != inputs.device
            or ends.device != inputs.device or ends.dtype != torch.int32
            or inputs.ndim != 2 or weights.ndim != 3 or ends.ndim != 1
            or inputs.shape[1] != weights.shape[1] or len(ends) != weights.shape[0]):
        raise ValueError("Invalid FP16 grouped GEMM operands")
    output = inputs.new_empty((inputs.shape[0], weights.shape[2]))
    if not inputs.shape[0]:
        return output
    properties = torch.cuda.get_device_properties(inputs.device)
    programs = min(2 * properties.multi_processor_count,
                   (triton.cdiv(inputs.shape[0], 32) + len(ends)) * triton.cdiv(weights.shape[2], 64))
    with torch.cuda.device(inputs.device):
        _grouped[(programs,)](
            inputs, weights, ends, output, len(ends), inputs.shape[1], weights.shape[2],
            *inputs.stride(), *weights.stride(), programs, 32, 64, 32,
            num_warps=4, num_stages=3, enable_fp_fusion=False,
        )
    return output
