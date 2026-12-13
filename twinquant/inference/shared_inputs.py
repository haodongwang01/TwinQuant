"""Share proven-equal input quantization only within one Dense parent call."""

from contextvars import ContextVar
from dataclasses import dataclass

import torch


_current = ContextVar("twinquant_shared_input_scope", default=None)


def _signature(value):
    if value is None:
        return b""
    if type(value) is not torch.Tensor:
        return None
    from twinquant.kernels.runtime import tensor_signature

    with torch._C.DisableTorchFunction():
        signature, flags = tensor_signature((value,), allow_unsupported=True)
    return None if flags else signature


def _contract(module):
    return (module.in_features, module.weight_bits, module.group_size)


@dataclass(frozen=True)
class InputProof:
    members: dict
    storage_owners: tuple = ()

    @classmethod
    def build(cls, modules):
        modules = tuple(modules)
        if len(modules) < 2 or any(m.training for m in modules):
            return None
        contracts = tuple(_contract(m) for m in modules)
        if any(value != contracts[0] for value in contracts[1:]):
            return None
        smoothing = tuple(m.smoothing for m in modules)
        if any(value is not None and
               (value.dtype != torch.float32 or value.ndim != 1
                or value.numel() != contracts[0][0] or not value.is_contiguous()
                or value.is_neg() or value.is_conj()) for value in smoothing):
            return None
        signatures = tuple(_signature(value) for value in smoothing)
        if any(value is None for value in signatures):
            return None
        storage_owners = tuple(value.detach() if value is not None else None for value in smoothing)
        first = smoothing[0]
        for value in smoothing[1:]:
            if first is None or value is None:
                if first is not value:
                    return None
            elif (first.device != value.device or first.dtype != value.dtype
                  or first.shape != value.shape
                  or not torch.equal(first.view(torch.uint8), value.view(torch.uint8))):
                return None
        if tuple(_signature(value) for value in smoothing) != signatures:
            return None
        return cls(
            {id(m): (m, contract, value, signature)
             for m, contract, value, signature in zip(modules, contracts, smoothing, signatures)},
            storage_owners,
        )

    def accepts(self, module):
        member = self.members.get(id(module))
        return (member is not None and member[0] is module
                and member[1] == _contract(module)
                and member[2] is module.smoothing
                and member[3] == _signature(module.smoothing))


class _InputScope:
    def __init__(self, proof, hidden_proof=None):
        self.proof = proof
        self.hidden_proof = hidden_proof
        self.cached = None
        self.hidden_cached = None

    def quantize(self, module, value):
        if (type(value) is torch.Tensor and value.is_cuda
                and value.numel() <= 128 * module.in_features):
            return None
        if not self.proof.accepts(module):
            return None
        signature = _signature(value)
        if signature is None:
            return None
        with torch._C.DisableTorchFunction():
            stream = torch.cuda.current_stream(value.device).cuda_stream if value.is_cuda else None
        if self.cached is not None:
            previous, previous_signature, previous_stream, result, _storage_owner = self.cached
            if previous is value and previous_signature == signature and previous_stream == stream:
                return result
        from twinquant.kernels.runtime import quantize_pack

        result = quantize_pack(
            value, bits=module.weight_bits, smoothing=module.smoothing, group_size=module.group_size
        )
        self.cached = (value, signature, stream, result, value.detach())
        self.hidden_cached = None
        return result

    def hidden(self, module, value, quantized):
        if (quantized is None or self.hidden_proof is None or self.cached is None
                or self.cached[0] is not value or self.cached[3] is not quantized):
            return None
        member = self.hidden_proof.accepts(module)
        if member is None:
            return None
        index, geometry, derived = member
        if self.hidden_cached is None:
            self.hidden_cached = self.hidden_proof.compute(quantized, value.dtype, geometry, derived)
        return self.hidden_cached[index]


class input_scope:
    """Per-call context with exact nested/exception cleanup and no generator."""

    __slots__ = ("proof", "hidden_proof", "token")

    def __init__(self, proof, hidden_proof=None):
        self.proof, self.hidden_proof, self.token = proof, hidden_proof, None

    def __enter__(self):
        if self.token is not None:
            raise RuntimeError("Input scope is already entered")
        self.token = _current.set(None if self.proof is None else _InputScope(self.proof, self.hidden_proof))

    def __exit__(self, kind, value, traceback):
        _current.reset(self.token)
        self.token = None


def shared_quantized_input(module, value):
    scope = _current.get()
    return None if scope is None else scope.quantize(module, value)


def shared_hidden_input(module, value, quantized):
    scope = _current.get()
    return None if scope is None else scope.hidden(module, value, quantized)
