"""Known Dense parents with an exception-safe per-call input-sharing scope."""

from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3MLP

from .llama import Attention, MLP
from .linear import NativeInt4Linear
from .shared_inputs import InputProof, input_scope
from .sibling_hidden import MAX_DERIVED_BYTES, clear_hidden_inputs, prepare_hidden_inputs


class _SharedInputParent:
    def _apply(self, fn, recurse=True):
        self._twinquant_input_proof = None
        clear_hidden_inputs(self)
        return super()._apply(fn, recurse=recurse)

    def forward(self, *args, **kwargs):
        proof = None if self.training else self.__dict__.get("_twinquant_input_proof")
        hidden = self.__dict__.get("_twinquant_hidden_proof") if proof is not None else None
        with input_scope(proof, hidden):
            return super().forward(*args, **kwargs)


class SharedQwenAttention(_SharedInputParent, Qwen3Attention):
    pass


class SharedQwenMLP(_SharedInputParent, Qwen3MLP):
    pass


class SharedLlamaAttention(_SharedInputParent, Attention):
    pass


class SharedLlamaMLP(_SharedInputParent, MLP):
    pass


def install_shared_inputs(model):
    if getattr(getattr(model, "config", None), "model_type", None) not in ("qwen3", "llama"):
        return 0
    attention = ("q_proj", "k_proj", "v_proj")
    mlp = ("gate_proj", "up_proj")
    supported = {
        Qwen3Attention: (SharedQwenAttention, attention),
        Qwen3MLP: (SharedQwenMLP, mlp),
        Attention: (SharedLlamaAttention, attention),
        MLP: (SharedLlamaMLP, mlp),
    }
    count = 0
    remaining_bytes = MAX_DERIVED_BYTES
    for parent in model.modules():
        original = type(parent)
        if (original not in supported or parent.training or "forward" in parent.__dict__
                or original.forward.__module__ != original.__module__):
            continue
        replacement, names = supported[original]
        children = tuple(parent._modules.get(name) for name in names)
        if any(type(child) is not NativeInt4Linear for child in children):
            continue
        proof = InputProof.build(children)
        if proof is None:
            continue
        parent._twinquant_input_proof = proof
        hidden = prepare_hidden_inputs(parent, children, max_bytes=remaining_bytes)
        parent._twinquant_hidden_proof = hidden
        if hidden is not None:
            remaining_bytes -= hidden.nbytes
        parent.__class__ = replacement
        count += 1
    return count
