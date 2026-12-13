"""Install exact norm fusion only into known frozen Dense deployment modules."""

from torch import nn

from twinquant.kernels.normalization import exact_rms_norm


class NativeRMSNorm(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.variance_epsilon = original.variance_epsilon
        self._original_forward = type(original).forward
        self.train(original.training)

    def forward(self, *args, **kwargs):
        if self.training or len(args) != 1 or kwargs:
            return self._original_forward(self, *args, **kwargs)
        return exact_rms_norm(args[0], self.weight, self.variance_epsilon)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


def install_exact_norms(model):
    if getattr(getattr(model, "config", None), "model_type", None) not in ("qwen3", "llama"):
        return 0
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    from twinquant.inference.llama import LlamaRMSNorm
    from twinquant.inference.model import replace

    count = 0
    for name, module in list(model.named_modules()):
        if (not name or type(module) not in (Qwen3RMSNorm, LlamaRMSNorm)
                or "forward" in module.__dict__
                or module._forward_pre_hooks or module._forward_hooks):
            continue
        if type(module).forward.__module__ != type(module).__module__:
            continue
        replace(model, name, NativeRMSNorm(module))
        count += 1
    return count
