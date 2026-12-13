"""Exact SiLU/multiply/packed quantization candidate for generation."""
from functools import lru_cache
from pathlib import Path
from .build_cache import load_cuda_extension, require_cuda_capability
import torch

@lru_cache(maxsize=1)
def _extension():
    require_cuda_capability()
    load_cuda_extension('twinquant_activation_v1',[Path(__file__).resolve().parent/'csrc/activation.cu'],'h200_activation')
    return torch.ops.twinquant_activation


def silu_multiply_quantize(gate,up,*,bits,smoothing=None,group_size=32):
    from .workspace import invoke
    return invoke(_extension(),'silu_multiply_quantize',(gate,up,smoothing,bits,group_size),kind='tuple')


def _silu_multiply_values(gate,up):
    from .workspace import invoke
    return invoke(_extension(),'silu_multiply_values',(gate,up),kind='tensor')
