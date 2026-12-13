"""Request-local kernel eligibility. Standalone operators inherit strict dispatch.

Eligibility is computed once at prefill entry, from valid tokens in each chunk.
No mutable global policy, weight cache, batch reordering or layer-level GPU sync.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch


def validate_policy(value):
    if not isinstance(value, str) or value not in ('strict', 'int8_fast'):
        raise ValueError('kernel_policy must be strict or int8_fast')
    return value


@dataclass(frozen=True)
class KernelRequest:
    policy: str = 'strict'
    phase: str | None = None
    long_prefill: bool = False

    @property
    def prefill_enabled(self):
        return self.policy == 'int8_fast' and self.phase == 'prefill' and self.long_prefill

    @property
    def decode_enabled(self):
        return self.policy == 'int8_fast' and self.phase == 'decode'


_REQUEST = ContextVar('twinquant_kernel_request', default=KernelRequest())


def current_request():
    return _REQUEST.get()


@contextmanager
def kernel_request(policy, phase, *, long_prefill=False):
    validate_policy(policy)
    if phase not in ('prefill', 'decode'):
        raise ValueError('Invalid kernel request phase')
    token = _REQUEST.set(KernelRequest(policy, phase, bool(long_prefill)))
    try:
        yield _REQUEST.get()
    finally:
        _REQUEST.reset(token)


def prefill_chunks(valid, chunk_size):
    """One device-to-host result transfer for the entire prefill schedule."""
    if valid.ndim != 2 or valid.dtype != torch.bool or min(valid.shape) == 0:
        raise ValueError('Expected nonempty boolean [batch, length] validity mask')
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    chunks = tuple(valid[:, start:start + chunk_size] for start in range(0, valid.shape[1], chunk_size))
    # A qualifying chunk also proves that the whole prompt has >=1024 valid
    # tokens in every row. Neither physical width nor existing KV is consulted.
    return tuple(torch.stack([chunk.sum(-1).ge(1024).all() for chunk in chunks]).tolist())
