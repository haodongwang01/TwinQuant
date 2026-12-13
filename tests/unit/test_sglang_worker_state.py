from types import SimpleNamespace as NS

from twinquant.integrations.sglang.worker_state import include_worker_state


def test_ordinary_models_retain_original_state_without_inspection():
    result=NS(internal_state={'original':True})
    calls=[]
    def original(scheduler,request):calls.append(request);return result
    assert include_worker_state(original,NS(),17) is result
    assert calls==[17] and result.internal_state=={'original':True}


def test_twinquant_state_snapshots_actual_backend_counters_without_forward():
    dispatch={'shared_qkv.calls':123}
    identity={'implementation':'official_installed','library_sha256':'a'*64}
    config=NS(architectures=['TwinQuantQwen3ForCausalLM'],_twinquant_manifest_sha256='manifest')
    runner=NS(model_config=NS(hf_config=config),
        model=NS(twinquant_dispatch_stats=lambda:dispatch),
        attn_backend=NS(twinquant_attention_identity=identity))
    result=NS(internal_state={'original':True})
    include_worker_state(lambda *args:result,NS(tp_worker=NS(model_runner=runner)),None)
    record=result.internal_state['twinquant']
    assert record['dispatch']=={'shared_qkv.calls':123}
    assert record['manifest_sha256']=='manifest'
    dispatch['shared_qkv.calls']=999;identity['library_sha256']='changed'
    assert record['dispatch']['shared_qkv.calls']==123 and record['attention_identity']['library_sha256']=='a'*64
    assert result.internal_state['original']


def test_hybrid_identity_hashes_both_actual_binaries_and_resolved_phases():
    from twinquant.integrations.sglang.attention_identity import backend_identity
    def phase(digest):
        return NS(twinquant_attention_identity=dict(implementation='official_installed',
                  profile='upstream', library_sha256=digest*64))
    backend=NS(prefill_backend=phase('a'),decode_backend=phase('b'))
    identity=backend_identity(backend)
    assert identity['implementation']=='official_installed'
    assert set(identity['phases'])=={'prefill','decode'}
    assert len(identity['library_sha256'])==64
    backend.decode_backend=phase('c')
    assert backend_identity(backend)['library_sha256']!=identity['library_sha256']
    backend.decode_backend=NS()
    assert backend_identity(backend)['library_sha256'] is None


def test_flashinfer_algorithm_labels_are_not_hybrid_backend_instances(tmp_path,monkeypatch):
    import hashlib
    import importlib.metadata
    import torch
    from twinquant.integrations.sglang.attention_identity import backend_identity
    library=tmp_path/'flashinfer_loaded.so';library.write_bytes(b'binary fixture')
    monkeypatch.setattr(torch.ops,'loaded_libraries',{str(library)})
    monkeypatch.setattr(importlib.metadata,'version',lambda name:'pinned')
    class FlashInfer:
        __module__='sglang.srt.layers.attention.flashinfer_backend'
        prefill_backend=decode_backend='fa2'
    result=backend_identity(FlashInfer())
    assert 'phases' not in result
    assert result['implementation']=='official_installed'
    assert result['binaries'][str(library)]==hashlib.sha256(b'binary fixture').hexdigest()
    assert len(result['library_sha256'])==64


def test_flashinfer_paged_policy_is_recorded_independently_from_library_hash(tmp_path,monkeypatch):
    import importlib.metadata
    import torch
    from twinquant.integrations.sglang.attention_identity import backend_identity
    library=tmp_path/'flashinfer_policy.so';library.write_bytes(b'fixed binary')
    monkeypatch.setattr(torch.ops,'loaded_libraries',{str(library)})
    monkeypatch.setattr(importlib.metadata,'version',lambda name:'pinned')
    class FlashInfer:
        __module__='sglang.srt.layers.attention.flashinfer_backend'
        prefill_backend=decode_backend='fa2'
        use_paged=False
        prefill_wrapper_ragged=NS(_backend='fa3')
    backend=FlashInfer()
    before=backend_identity(backend)
    backend.use_paged=True
    after=backend_identity(backend)
    assert before['library_sha256']==after['library_sha256']
    assert before['execution_options']['ragged_prefill_backend']=='fa3'
    assert before['execution_options']['prefill_backend']=='fa2'
    assert before['execution_options']['use_paged'] is False
    assert after['execution_options']['use_paged'] is True


def test_flashinfer_identity_follows_mapped_inode_after_cache_file_replacement(tmp_path,monkeypatch):
    import hashlib
    import mmap
    from twinquant.integrations.sglang.attention_identity import mapped_flashinfer_binaries
    library=tmp_path/'flashinfer_mapped.so'
    original=b'A'*4096;replacement=b'B'*4096
    library.write_bytes(original)
    with library.open('rb') as stream, mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as mapping:
        before,paths,errors=mapped_flashinfer_binaries()
        assert not errors and before[str(library)]==hashlib.sha256(original).hexdigest()
        temporary=tmp_path/'replacement.so';temporary.write_bytes(replacement);temporary.replace(library)
        after,paths,errors=mapped_flashinfer_binaries()
        assert not errors
        assert str(library) in paths and mapping[:]==original
        assert after[str(library)]==before[str(library)]
        assert after[str(library)]!=hashlib.sha256(library.read_bytes()).hexdigest()
        # A registry alias to the replacement must not overwrite the real map.
        import importlib.metadata
        import torch
        from twinquant.integrations.sglang.attention_identity import backend_identity
        alias=tmp_path/'flashinfer_alias.so';alias.symlink_to(library)
        monkeypatch.setattr(torch.ops,'loaded_libraries',{str(alias)})
        monkeypatch.setattr(importlib.metadata,'version',lambda name:'pinned')
        class FlashInfer:
            __module__='sglang.srt.layers.attention.flashinfer_backend'
        result=backend_identity(FlashInfer())
        assert result['binaries'][str(library)]==before[str(library)]
        assert not result['identity_errors']


def test_default_jit_cache_is_scoped_to_the_runtime_environment(tmp_path,monkeypatch):
    import sys
    from twinquant.integrations.sglang.numerics import prepare_environment
    for name in ('SGLANG_CACHE_DIR','FLASHINFER_WORKSPACE_BASE','CUBLAS_WORKSPACE_CONFIG'):
        monkeypatch.delenv(name,raising=False)
    monkeypatch.setattr(sys,'prefix',str(tmp_path/'official'))
    prepare_environment()
    import os
    assert os.environ['SGLANG_CACHE_DIR']==str(tmp_path/'official/.cache/sglang')
    assert os.environ['FLASHINFER_WORKSPACE_BASE']==os.environ['SGLANG_CACHE_DIR']
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
