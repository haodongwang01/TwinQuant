"""Explicit batch-independent RMSNorm; no dependency on private Torch kernels."""
from functools import lru_cache
from pathlib import Path
import torch
from .build_cache import load_cuda_extension, require_cuda_capability


@lru_cache(maxsize=1)
def extension():
    require_cuda_capability()
    load_cuda_extension('twinquant_row_norm_v1',[Path(__file__).resolve().parent/'csrc/row_norm.cu'],'row_norm')
    return torch.ops.twinquant_row_norm


def row_norm(inputs,weight,epsilon):
    if not inputs.is_cuda:
        raise ValueError('Explicit row norm requires CUDA')
    from .workspace import contiguous, invoke
    return invoke(extension(),'forward',(contiguous(inputs),weight.contiguous(),float(epsilon)),kind='tensor')


def qk_norm_rope(q,k,q_weight,k_weight,cos,sin,*,heads,kv_heads,head_dim,epsilon):
    if not q.is_cuda:
        raise ValueError('Fused QK norm/RoPE requires CUDA')
    from .workspace import contiguous, invoke
    return invoke(
        extension(),'qk_norm_rope',
        (contiguous(q),contiguous(k),q_weight.contiguous(),k_weight.contiguous(),
         contiguous(cos),contiguous(sin),int(heads),int(kv_heads),int(head_dim),float(epsilon)),
        kind='tuple',
    )


def rms_norm_quantize(inputs, weight, epsilon, *, bits, smoothing=None, group_size=32):
    if not inputs.is_cuda:
        raise ValueError('Fused RMSNorm/quantize requires CUDA')
    from .workspace import contiguous, invoke
    return invoke(
        extension(),
        'rms_norm_quantize',
        (contiguous(inputs), weight.contiguous(), smoothing, float(epsilon), int(bits), int(group_size)),
        kind='tuple',
    )
