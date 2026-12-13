"""Hash the actually imported FA3 extension, outside model execution/timing."""
from functools import lru_cache
import hashlib
from pathlib import Path


@lru_cache(maxsize=1)
def official_fa3_identity():
    from sgl_kernel import flash_ops
    from sgl_kernel import flash_attn
    from sgl_kernel.version import __version__
    def digest(path):
        with Path(path).open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    library = Path(flash_ops.__file__).resolve(strict=True)
    wrapper = Path(flash_attn.__file__).resolve(strict=True)
    return dict(implementation='official_installed', profile='upstream',
                sgl_kernel=__version__, library=str(library),
                library_sha256=digest(library), wrapper=str(wrapper),
                wrapper_sha256=digest(wrapper), reference_splits=False)


@lru_cache(maxsize=256)
def _binary_digest(path, size, mtime_ns, inode=0, device=0):
    # JIT adds libraries after startup. Cache each immutable file, not the set.
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


# A separate environment can replace a shared JIT path while the old library is
# still mapped. Identity belongs to that inode, never to its replacement path.
_mapped_digests = {}


def mapped_flashinfer_binaries(pid='self'):
    import os
    root = Path('/proc') / str(pid)
    start = root.joinpath('stat').read_text().rsplit(')', 1)[1].split()[19]
    binaries, observed, errors, seen = {}, set(), [], set()
    for line in root.joinpath('maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith('/'):
            continue
        name = fields[5].removesuffix(' (deleted)')
        if 'flashinfer' not in name.lower() or not name.endswith('.so'):
            continue
        observed.add(name)
        key = (str(pid), start, fields[3], int(fields[4]))
        if key in seen:
            continue
        seen.add(key)
        try:
            path = Path(name)
            try:
                stat = path.stat()
                device = f'{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}'
                matches = stat.st_ino == key[-1] and (device == fields[3] or os.major(stat.st_dev) == 0)
            except FileNotFoundError:
                matches = False
            if matches:
                digest = _binary_digest(name, stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_dev)
                _mapped_digests[key] = digest
            elif key in _mapped_digests:
                digest = _mapped_digests[key]
            else:
                # This opens the actual mapped inode even if its pathname was
                # replaced. Restricted hosts may deny it; missing proof fails closed.
                with root.joinpath('map_files', fields[0]).open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                _mapped_digests[key] = digest
            if name in binaries and binaries[name] != digest:
                raise ValueError('Multiple different mapped libraries share this pathname')
            binaries[name] = digest
        except (OSError, ValueError) as error:
            errors.append(f'{name}: {type(error).__name__}: {error}')
    while len(_mapped_digests) > 256:
        _mapped_digests.pop(next(iter(_mapped_digests)))
    return binaries, observed, errors


def backend_identity(backend):
    """Actual per-phase implementations; never infer a binary from its label."""
    import json
    import sys
    existing = getattr(backend, 'twinquant_attention_identity', None)
    if existing is not None:
        return existing
    if all(hasattr(backend, name) and not isinstance(getattr(backend, name), str)
           for name in ('prefill_backend', 'decode_backend')):
        phases = {name: backend_identity(getattr(backend, name + '_backend'))
                  for name in ('prefill', 'decode')}
        complete = all(value.get('library_sha256') for value in phases.values())
        return dict(implementation=('official_installed' if all(
            value.get('implementation') == 'official_installed' for value in phases.values()) else 'mixed'),
            profile='upstream', phases=phases, library_sha256=(hashlib.sha256(
                json.dumps(phases, sort_keys=True).encode()).hexdigest() if complete else None))
    name = type(backend).__module__ + '.' + type(backend).__qualname__
    if 'flashinfer' in name.lower():
        import torch
        from importlib.metadata import version
        paths = set(torch.ops.loaded_libraries)
        # TVM FFI bypasses torch.ops. Preserve the loaded inode's identity if
        # another process replaces the JIT file; never hash that new file instead.
        binaries, mapped_paths, errors = mapped_flashinfer_binaries()
        paths.update(getattr(module, '__file__', '') or '' for module in tuple(sys.modules.values()))
        for value in sorted(paths - mapped_paths):
            if 'flashinfer' not in value.lower() or not value.endswith('.so'):
                continue
            path = Path(value).resolve(strict=True)
            if str(path) in mapped_paths:
                continue  # A module/torch.ops alias must not override mapped-inode proof.
            stat = path.stat()
            binaries[str(path)] = _binary_digest(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_dev)
        # SGLang's prefill_backend label describes the paged wrapper; auto ragged
        # prefill can resolve to FA3 on SM90. Preserve both real algorithm labels.
        execution_options={key: getattr(backend, key) for key in
            ('use_paged', 'prefill_backend', 'decode_backend', 'use_tensor_cores', 'decode_use_tensor_cores')
            if isinstance(getattr(backend, key, None), (str, bool))}
        ragged=getattr(backend, 'prefill_wrapper_ragged', None)
        if isinstance(getattr(ragged, '_backend', None), str):
            execution_options['ragged_prefill_backend']=ragged._backend
        # An unloaded JIT binary is missing evidence, not a made-up package hash.
        return dict(implementation='official_installed', profile='upstream', backend_class=name,
            flashinfer=version('flashinfer-python'), binaries=binaries, identity_errors=errors,
            execution_options=execution_options,
            library_sha256=(hashlib.sha256(json.dumps(binaries, sort_keys=True).encode()).hexdigest()
                            if binaries and not errors else None))
    return dict(implementation='unknown', backend_class=name, library_sha256=None)
