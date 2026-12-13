"""Optional transient hidden batching for proven Dense sibling projections."""

import weakref

import torch


BUFFER_NAMES = ('_twinquant_hidden_qweight', '_twinquant_hidden_scales')
MAX_DERIVED_BYTES = 64 * 1024**2


def _geometry(module):
    return (module.in_features, module.weight_bits, module.group_size,
            module.rank, module.numerical_mode)


def _signatures(values):
    if any(type(value) is not torch.Tensor for value in values):
        return None
    from twinquant.kernels.runtime import tensor_signature

    with torch._C.DisableTorchFunction():
        signature, flags = tensor_signature(values, allow_unsupported=True)
    return None if flags else signature


class HiddenProof:
    def __init__(self, parent, modules, derived, nbytes):
        modules = tuple(modules)
        if len(modules) not in (2, 3) or len({id(module) for module in modules}) != len(modules):
            raise ValueError('Hidden batching requires distinct sibling modules')
        self.parent = weakref.ref(parent)
        self.derived = derived
        self.nbytes = nbytes
        self.members = {}
        self.storage_owners = tuple(value.detach() for module in modules
                                    for value in (module.rtl2_qweight, module.rtl2_scales))
        self.storage_owners += tuple(value.detach() for value in derived)
        for index, module in enumerate(modules):
            values = (module.rtl2_qweight, module.rtl2_scales, *derived)
            self.members[id(module)] = (module, index, _geometry(module),
                                        values, _signatures(values))

    def __getstate__(self):
        # Metadata identities are process-local. Full-module pickle restores a
        # valid independent path; checkpoint loaders prepare a fresh proof.
        return {}

    def __setstate__(self, state):
        self.parent, self.derived, self.members, self.nbytes = None, (), {}, 0
        self.storage_owners = ()

    def accepts(self, module):
        parent = self.parent() if self.parent is not None else None
        member = self.members.get(id(module))
        if (parent is None or member is None or member[0] is not module
                or member[2] != _geometry(module)):
            return None
        current = (module.rtl2_qweight, module.rtl2_scales,
                   *(parent._buffers.get(name) for name in BUFFER_NAMES))
        if any(actual is not expected for actual, expected in zip(current, member[3])):
            return None
        if member[4] is None or _signatures(current) != member[4]:
            return None
        return member[1], member[2], current[2:]

    def compute(self, quantized, dtype, geometry, derived):
        from twinquant.kernels.runtime import lowrank_hidden, _split_hidden

        width, bits, group_size, rank, mode = geometry
        packed, scales = lowrank_hidden(*quantized, *derived, bits=bits, k=width,
            rank=rank * len(self.members), native_casts=mode == 'qwen',
            input_dtype=dtype, group_size=group_size)
        return _split_hidden(packed, scales, siblings=len(self.members), bits=bits,
                             group_size=group_size)


def clear_hidden_inputs(parent):
    parent._twinquant_hidden_proof = None
    for name in parent.__dict__.pop('_twinquant_hidden_buffers', ()):
        parent._buffers.pop(name, None)
        parent._non_persistent_buffers_set.discard(name)


def prepare_hidden_inputs(parent, modules, max_bytes=MAX_DERIVED_BYTES,
                          headroom_bytes=1024**3):
    modules = tuple(modules)
    if (len(modules) not in (2, 3) or len({id(module) for module in modules}) != len(modules)
            or parent.training or max_bytes <= 0
            or any(module.training for module in modules)
            or any(hasattr(parent, name) for name in BUFFER_NAMES)):
        return None
    geometry = _geometry(modules[0])
    width, bits, group_size, rank, mode = geometry
    if (rank != 64 or bits not in (4, 8) or group_size not in (32, 64)
            or mode not in ('qwen', 'packed')
            or any(_geometry(module) != geometry for module in modules)):
        return None
    originals = tuple((module.rtl2_qweight, module.rtl2_scales) for module in modules)
    values = tuple(value for pair in originals for value in pair)
    if any(type(value) is not torch.Tensor for value in values):
        return None
    device = values[0].device
    groups = (width + group_size - 1) // group_size
    expected_dtype = torch.uint8 if bits == 4 else torch.int8
    if (device.type != 'cuda' or any(value.device != device or not value.is_contiguous()
                                   or value.is_neg() or value.is_conj()
                                   for value in values)
            or any(q.dtype != expected_dtype or s.dtype != torch.float16
                   or tuple(q.shape) != (64, groups * group_size * bits // 8)
                   or tuple(s.shape) != (64, groups) for q, s in originals)):
        return None
    before = _signatures(values)
    if before is None:
        return None
    storage_owners = tuple(value.detach() for value in values)
    nbytes = sum(value.numel() * value.element_size() for value in values)
    if nbytes > min(max_bytes, MAX_DERIVED_BYTES):
        return None
    with torch.cuda.device(device):
        if (torch.cuda.get_device_capability(device) < (8, 0)
                or torch.cuda.is_current_stream_capturing()
                or torch.cuda.mem_get_info(device)[0] < nbytes + headroom_bytes):
            return None
        try:
            derived = (torch.cat([q for q, _ in originals], dim=0),
                       torch.cat([s for _, s in originals], dim=0))
            torch.cuda.current_stream(device).synchronize()
        except torch.OutOfMemoryError:
            return None
    current = tuple(value for module in modules
                    for value in (module.rtl2_qweight, module.rtl2_scales))
    if (any(a is not b for a, b in zip(current, values))
            or _signatures(current) != before):
        return None
    proof = HiddenProof(parent, modules, derived, nbytes)
    if any(member[4] is None for member in proof.members.values()):
        return None
    for name, value in zip(BUFFER_NAMES, derived):
        parent.register_buffer(name, value, persistent=False)
    parent._twinquant_hidden_buffers = BUFFER_NAMES
    return proof
