from types import SimpleNamespace as NS
from collections import Counter
import pytest
from twinquant.integrations.sglang.execution import CAPTURING, immutable_identity, profile_options
from twinquant.integrations.sglang.graph import can_run_decode, capture_decode, observe_forward
from twinquant.integrations.sglang.metadata import DispatchStats


def model():
    return NS(config=NS(architectures=['TwinQuantQwen3ForCausalLM'],
        _twinquant_execution_profile='decode_graph',_twinquant_kernel_policy='strict'),
        stats=DispatchStats(),recorder=None,policy='strict')


def test_profiles_are_explicit_and_unqualified_public_profiles_are_rejected():
    assert profile_options('eager')=={}
    for name in ('decode_graph','service'):
        with pytest.raises(ValueError,match='no qualified'):profile_options(name)
        assert profile_options(name,development=True)['cuda_graph_backend_decode']=='full'
    assert profile_options('service',development=True)['chunked_prefill_size']==1024


def test_graph_requires_immutable_policy_and_exact_qualified_bucket():
    m=model();runner=NS(model_runner=NS(model=m),capture_bs=[1,2,3,4],_twinquant_identity=immutable_identity(m))
    for size,expected in [(1,True),(2,True),(3,False),(4,True),(5,False)]:
        batch=NS(batch_size=size,forward_mode=NS(name='DECODE'))
        assert can_run_decode(lambda *a:True,runner,batch)==expected
    m.config._twinquant_kernel_policy='int8_fast'
    with pytest.raises(RuntimeError,match='changed'):can_run_decode(lambda *a:True,runner,batch)


def test_capture_scope_restores_even_when_upstream_raises(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    monkeypatch.setattr(torch.cuda,'memory_allocated',lambda:0)
    monkeypatch.setattr(torch.cuda,'memory_reserved',lambda:0)
    def fail(*args):
        assert CAPTURING.get()
        raise RuntimeError('capture failure')
    with pytest.raises(RuntimeError,match='capture failure'):
        capture_decode(fail,NS(model_runner=NS(model=model())))
    assert not CAPTURING.get()


def test_actual_replays_are_counted_outside_forward():
    import torch
    m=model();runner=NS(model=m)
    batch=NS(batch_size=4,input_ids=torch.ones(4,dtype=torch.long),forward_mode=NS(name='DECODE'),
             global_num_token_non_padded_cpu=4)
    output=NS(can_run_graph=True)
    assert observe_forward(lambda *a:output,runner,batch) is output
    assert m.stats.counts['graph.decode.replays']==1
    assert m.stats.counts['valid_tokens']==4
    output.can_run_graph=False
    observe_forward(lambda *a:output,runner,batch)
    assert m.stats.counts['graph.decode.replays']==1


def test_retained_graph_storage_reduces_eager_projection_budget():
    from twinquant.integrations.sglang.projection import scratch_scope,scratch_rows,SCRATCH_LIMIT,NATIVE_WORKSPACE_RESERVE,available_scratch_bytes
    from twinquant.integrations.sglang.shared_projection import gate_up_scratch_rows
    shape=(4096,12288,64,4,64,2)
    initial=scratch_rows(*shape)
    gate=NS(in_features=4096,out_features=12288)
    joint_initial=gate_up_scratch_rows(gate,gate,2)
    retained=128*1024**2
    with scratch_scope(retained):
        assert available_scratch_bytes()==SCRATCH_LIMIT-retained
        assert scratch_rows(*shape)==scratch_rows(*shape,budget=SCRATCH_LIMIT-retained)<initial
        assert gate_up_scratch_rows(gate,gate,2)<joint_initial
    assert available_scratch_bytes()==SCRATCH_LIMIT
    with pytest.raises(ValueError,match='no integer scratch'):
        with scratch_scope(SCRATCH_LIMIT-NATIVE_WORKSPACE_RESERVE):pass
