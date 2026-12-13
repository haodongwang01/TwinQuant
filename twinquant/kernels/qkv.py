"""Private joint QKV output launch using independent original branch storage."""
from functools import lru_cache
from pathlib import Path
import torch
from .build_cache import load_cuda_extension, require_cuda_capability


@lru_cache(maxsize=1)
def extension():
    require_cuda_capability()
    load_cuda_extension('twinquant_qkv_v1',[Path(__file__).resolve().parent/'csrc/qkv.cu'],'qkv_joint')
    return torch.ops.twinquant_qkv


def joint_values(x,xs,operands,biases,*,k,group_size,output_dtype,native_casts):
    types={torch.float16:1,torch.bfloat16:2}
    if output_dtype not in types:raise ValueError('Joint QKV requires FP16/BF16 output')
    from .workspace import invoke
    return tuple(invoke(extension(),'values',(x,xs,operands,biases,k,group_size,types[output_dtype],native_casts)))
