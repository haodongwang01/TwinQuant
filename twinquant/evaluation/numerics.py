"""Preserve sequence-local reductions before integer activation quantization."""

from contextlib import contextmanager

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode


class SequenceAttention(TorchFunctionMode):
    """Keep SDPA's unpadded sequence geometry without patching global functions."""

    def __init__(self, lengths):
        self.lengths = lengths

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not F.scaled_dot_product_attention:
            return func(*args, **kwargs)
        query, key, value = args[:3]
        if (
            query.ndim != 4
            or query.shape[0] != len(self.lengths)
            or query.shape[-2] != key.shape[-2]
        ):
            return func(*args, **kwargs)
        result = []
        for index, length in enumerate(self.lengths):
            parts = []
            for tensor in (query, key, value):
                part = tensor[index : index + 1, :, :length]
                parts.append(part.contiguous() if tensor.is_contiguous() else part)
            remaining, options = list(args[3:]), dict(kwargs)
            mask = remaining[0] if remaining else options.get("attn_mask")
            if mask is not None:
                mask = mask[..., :length, :length]
                if mask.ndim == 4 and mask.shape[0] > 1:
                    mask = mask[index : index + 1]
                if remaining:
                    remaining[0] = mask
                else:
                    options["attn_mask"] = mask
            output = func(*parts, *remaining, **options)
            result.append(F.pad(output, (0, 0, 0, query.shape[-2] - length)))
        return torch.cat(result)


class SequenceLinears:
    """Batch independent work while retaining sequence-local reduction shapes.

    Changing the flattened GEMM row count can select different FP32 reduction
    algorithms. INT4 activation rounding can amplify their small differences.
    RMSNorm reductions can also change with the number of rows, even for two
    identical, unpadded inputs. Preserve their original shape and cast order.
    Trim padding inside protected modules; restore every forward after the call.
    """

    def __init__(self, model):
        self.modules = [
            m
            for m in model.modules()
            if isinstance(m, torch.nn.Linear)
            or getattr(m, "integer_backend", False)
            or getattr(m, "sequence_local_floating", False)
            or type(m).__name__.endswith("RMSNorm")
        ]
        self.native_integer = any(
            getattr(m, "integer_backend", False) for m in self.modules
        )
        self.quantized = self.native_integer

    @contextmanager
    def bind(self, lengths):
        if not self.quantized or len(lengths) == 1:
            yield
            return
        previous = []
        for module in self.modules:
            # Native integer dots and group-scale accumulation have a fixed K
            # reduction order for any row count. Retain floating norm, attention
            # and unquantized-linear protection around these fused projections.
            if getattr(module, "integer_backend", False):
                continue
            attribute = "logits" if getattr(module, "sequence_local_floating", False) else "forward"
            original = getattr(module, attribute)
            had_override = attribute in module.__dict__
            previous.append((module, attribute, original, had_override))

            def forward(x, *args, _original=original, **kwargs):
                if x.ndim < 3 or x.shape[0] != len(lengths):
                    return _original(x, *args, **kwargs)
                parts = []
                for index, length in enumerate(lengths):
                    value = _original(x[index : index + 1, :length], *args, **kwargs)
                    padding = (0, 0) * (value.ndim - 2) + (0, x.shape[1] - length)
                    parts.append(F.pad(value, padding))
                return torch.cat(parts)

            setattr(module, attribute, forward)
        try:
            with SequenceAttention(lengths):
                yield
        finally:
            for module, attribute, original, had_override in previous:
                if had_override:
                    setattr(module, attribute, original)
                else:
                    delattr(module, attribute)
