"""Experimental GS32 prefill: logical S4, transient S8 main storage.

No persistent weights or workspace, no default dispatch until measured.
"""
from functools import lru_cache
from .build_cache import load_cuda_extension, require_cuda_capability
from pathlib import Path
from .cutlass_path import cutlass_include
import torch

WORKSPACE_LIMIT = 512 * 1024**2

@lru_cache(maxsize=1)
def extension():
    require_cuda_capability(exact_capability=(9, 0), message="Expanded prefill requires SM90")
    load_cuda_extension(
        'twinquant_prefill_refused_v1',
        [Path(__file__).resolve().parent / 'csrc/prefill_refused.cu'],
        'h200_prefill_refused',
        capability=(9, 0),
        accelerated=True,
        extra_cuda_cflags=('-Xptxas=-v',),
        extra_include_paths=(cutlass_include(),),
        extra_ldflags=('-lcuda',),
    )
    return torch.ops.twinquant_prefill_refused

def fused_output(x,xs,h,hs,e,es,a,a_scales,*,n,k,rank=64,
                 output_dtype=torch.bfloat16,native_casts=True,bias=None,tile_m=64,tile_n=64,stages=2,bits=4):
    return extension().fused_output(x,xs,h,hs,e,es,a,a_scales,bias,n,k,rank,
             {torch.float32:0,torch.float16:1,torch.bfloat16:2}[output_dtype],native_casts,tile_m,tile_n,stages,bits)
