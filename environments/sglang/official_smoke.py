"""Functional BF16 control in the official environment, never a timing result.

Run with -I and without PYTHONPATH/SGLANG_EXTERNAL_MODEL_PACKAGE. No TwinQuant
module or plugin is imported. Inspect mapped attention binaries externally so
collecting provenance does not modify the official worker.
"""
import argparse
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import sys


def descendants():
    parents = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            parents[int(path.parent.name)] = int(path.read_text().rsplit(')', 1)[1].split()[1])
        except (FileNotFoundError, ProcessLookupError):
            continue
    owned = {os.getpid()}
    while True:
        extra = {pid for pid, parent in parents.items() if parent in owned} - owned
        if not extra:
            return owned
        owned.update(extra)


def mapped_attention():
    binaries, workers = {}, {}
    for pid in sorted(descendants()):
        try:
            lines = Path(f'/proc/{pid}/maps').read_text().splitlines()
        except (FileNotFoundError, ProcessLookupError):
            continue
        paths = {line.split(maxsplit=5)[5] for line in lines if len(line.split(maxsplit=5)) == 6}
        paths = sorted(path for path in paths if path.startswith('/') and path.endswith('.so')
                       and ('flashinfer' in path.lower() or 'flash_ops' in path.lower()))
        if paths:
            workers[str(pid)] = paths
        for path in paths:
            if path not in binaries:
                with Path(path).open('rb') as stream:
                    binaries[path] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(binaries=binaries, process_mappings=workers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--attention-backend', choices=('fa3', 'flashinfer'), default='fa3')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    assert sys.flags.isolated and sys.prefix != sys.base_prefix
    assert not os.environ.get('SGLANG_EXTERNAL_MODEL_PACKAGE')
    assert util.find_spec('twinquant') is None
    assert not any('twinquant' in (ep.name + ep.value).lower()
                   for ep in metadata.entry_points(group='sglang.srt.plugins'))
    assert metadata.version('sglang') == '0.5.23'
    cache = str(Path(sys.prefix) / '.cache' / 'sglang')
    os.environ['SGLANG_CACHE_DIR'] = cache
    os.environ['FLASHINFER_WORKSPACE_BASE'] = cache
    import sglang
    engine = None
    record = dict(passed=False, timing_eligible=False, scope='official_bf16_functional_smoke',
                  environment_prefix=sys.prefix, python_executable=sys.executable,
                  twinquant_plugin_loaded=False, model_dtype='bfloat16', jit_cache_root=cache,
                  requested_attention_backend=args.attention_backend,
                  flashinfer_use_paged=os.environ.get('SGLANG_FLASHINFER_USE_PAGED'))
    try:
        engine = sglang.Engine(model_path=str(Path(args.model_path).resolve()), dtype='bfloat16',
            attention_backend=args.attention_backend, max_total_tokens=8192,
            max_running_requests=4, context_length=8192, mem_fraction_static=.8,
            cuda_graph_backend_decode='disabled', cuda_graph_backend_prefill='disabled',
            disable_radix_cache=True, disable_overlap_schedule=True, chunked_prefill_size=-1,
            skip_tokenizer_init=True, random_seed=1234, tp_size=1, log_level='error')
        requests = [[2, 7, 4, 8], [9, 3]]
        responses = engine.generate(input_ids=requests, sampling_params=dict(
            temperature=0, max_new_tokens=128, ignore_eos=True))
        info = engine.get_server_info()
        record['server_configuration'] = {key:info.get(key) for key in (
            'version', 'model_path', 'dtype', 'attention_backend', 'prefill_attention_backend',
            'decode_attention_backend', 'max_total_num_tokens', 'context_length', 'tp_size',
            'disable_radix_cache', 'disable_overlap_schedule', 'chunked_prefill_size',
            'cuda_graph_backend_decode', 'cuda_graph_backend_prefill')}
        assert not any('twinquant' in state for state in info.get('internal_states', []))
        record['responses'] = responses
        record['attention_mapping'] = mapped_attention()
        assert len(responses) == len(requests)
        assert all(len(row['output_ids']) == 128 and row['meta_info']['completion_tokens'] == 128
                   for row in responses)
        assert record['attention_mapping']['binaries']
        record['passed'] = True
    except Exception as error:
        record['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if engine is not None:
            engine.shutdown()
        output.write_text(json.dumps(record, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
