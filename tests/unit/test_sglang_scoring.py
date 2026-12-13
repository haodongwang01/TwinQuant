"""Scoring semantics independently compared with full-vocabulary materialization."""
import json
from types import SimpleNamespace as NS
import pytest
import torch
from torch.nn import functional as F
from twinquant.integrations.sglang.scoring import score_hidden, WorkerScorer


@pytest.mark.parametrize("dtype,fp32", [(torch.bfloat16,False),(torch.float16,True)])
def test_score_matches_original_full_vocab_and_continuation_sums(dtype,fp32):
    torch.manual_seed(19)
    hidden=torch.randn(11,8).to(dtype)
    head=torch.nn.Linear(8,97,bias=False).to(dtype)
    positions=[2,3,4,8,9,10];targets=[17,3,91,0,4,5]
    logits=head(hidden[positions]);logits=logits.float() if fp32 else logits
    probs=F.log_softmax(logits,dim=-1)
    target=torch.tensor(targets)
    selected=probs[torch.arange(6),target]
    expected=[(selected[:3].sum().float().item(),probs[:3].argmax(-1).eq(target[:3]).all().item()),
              (selected[3:].sum().float().item(),probs[3:].argmax(-1).eq(target[3:]).all().item())]
    assert score_hidden(head,hidden,positions,targets,[3,3],fp32_logits=fp32)==expected


def test_scoring_never_accepts_shifted_positions_or_overwrites(tmp_path):
    config=NS(model_type="qwen3")
    scorer=WorkerScorer({"directory":str(tmp_path)},config)
    rid="score_"+"a"*32
    (tmp_path/(rid+".input.json")).write_text(json.dumps(dict(input_ids=[1,2],positions=[1],targets=[3],sizes=[1])))
    model=NS(lm_head=torch.nn.Linear(4,8,bias=False))
    batch=NS(rids=[rid],forward_mode=NS(name="EXTEND"),extend_seq_lens_cpu=[2])
    hidden=torch.ones(2,4)
    with pytest.raises(ValueError,match="position mismatch"):
        scorer.finish(model,torch.tensor([1,2]),torch.tensor([1,2]),batch,hidden)
    scorer.finish(model,torch.tensor([1,2]),torch.tensor([0,1]),batch,hidden)
    assert json.loads((tmp_path/(rid+".output.json")).read_text())["scored_tokens"]==1
    with pytest.raises(ValueError,match="Duplicate"):
        scorer.finish(model,torch.tensor([1,2]),torch.tensor([0,1]),batch,hidden)


def test_invalid_target_coverage_fails():
    with pytest.raises(ValueError,match="coverage"):
        score_hidden(torch.nn.Identity(),torch.ones(2,4),[0],[1],[2])


def test_rounded_log_probability_ties_preserve_original_greedy_rule():
    logits=torch.tensor([[0.,.001]],dtype=torch.bfloat16)
    assert logits.argmax(-1).item()==1
    probabilities=F.log_softmax(logits,dim=-1)
    assert probabilities[0,0]==probabilities[0,1]
    score=score_hidden(torch.nn.Identity(),logits,[0],[0],[1])
    assert score==[(probabilities[0,0].float().item(),True)]


def test_continuation_sum_crosses_head_chunk_boundaries():
    torch.manual_seed(97)
    logits=torch.randn(600,17,dtype=torch.bfloat16)
    targets=torch.arange(600)%17
    probabilities=F.log_softmax(logits,dim=-1)
    values=probabilities[torch.arange(600),targets]
    expected=[(values[:257].sum().float().item(),False),(values[257:].sum().float().item(),False)]
    assert score_hidden(torch.nn.Identity(),logits,list(range(600)),targets.tolist(),[257,343])==expected


@pytest.mark.parametrize('family,dtype', [('qwen3',torch.bfloat16),('llama',torch.float16)])
def test_chunked_scoring_preserves_original_head_batches_and_reduction(tmp_path,family,dtype):
    torch.manual_seed(53)
    hidden=torch.randn(600,9,dtype=dtype)
    head=torch.nn.Linear(9,31,bias=False).to(dtype)
    # Include a repeated, out-of-order position: target order is the scorer's contract.
    selected=[590,2]+list(range(33,599))
    targets=[i%31 for i in range(len(selected))]
    sizes=[257,len(selected)-257]
    expected=score_hidden(head,hidden,selected,targets,sizes,fp32_logits=family=='llama')
    rid='score_'+'b'*32
    request=dict(input_ids=list(range(600)),positions=selected,targets=targets,sizes=sizes)
    (tmp_path/(rid+'.input.json')).write_text(json.dumps(request))
    scorer=WorkerScorer({'directory':str(tmp_path)},NS(model_type=family))
    for start,end in [(0,31),(31,256),(256,513),(513,600)]:
        batch=NS(rids=[rid],forward_mode=NS(name='EXTEND'),extend_seq_lens_cpu=[end-start])
        scorer.finish(NS(lm_head=head),torch.arange(start,end),torch.arange(start,end),batch,hidden[start:end])
        assert (tmp_path/(rid+'.output.json')).exists()==(end==600)
    actual=json.loads((tmp_path/(rid+'.output.json')).read_text())
    assert actual['scores']==[list(x) for x in expected]
    assert actual['prefill_chunks']==4 and actual['input_tokens']==600
    assert scorer.pending=={} and scorer.calls==1


def test_chunked_scoring_is_request_local_and_rejects_repeated_chunks(tmp_path):
    scorer=WorkerScorer({'directory':str(tmp_path)},NS(model_type='qwen3'))
    rids=['score_'+c*32 for c in ('c','d')]
    for rid in rids:
        (tmp_path/(rid+'.input.json')).write_text(json.dumps(dict(input_ids=[1,2,3],positions=[2],targets=[0],sizes=[1])))
    head=NS(lm_head=torch.nn.Identity())
    batch=NS(rids=rids,forward_mode=NS(name='EXTEND'),extend_seq_lens_cpu=[1,2])
    scorer.finish(head,torch.tensor([1,1,2]),torch.tensor([0,0,1]),batch,torch.ones(3,5))
    batch=NS(rids=[rids[0]],forward_mode=NS(name='EXTEND'),extend_seq_lens_cpu=[1])
    with pytest.raises(ValueError,match='missing or repeated'):
        scorer.finish(head,torch.tensor([1]),torch.tensor([0]),batch,torch.ones(1,5))
    batch=NS(rids=list(reversed(rids)),forward_mode=NS(name='EXTEND'),extend_seq_lens_cpu=[1,2])
    scorer.finish(head,torch.tensor([3,2,3]),torch.tensor([2,1,2]),batch,torch.ones(3,5))
    assert not scorer.pending and scorer.calls==2 and scorer.scored_tokens==2


@pytest.mark.parametrize('family,dtype', [('qwen3',torch.bfloat16),('llama',torch.float16)])
def test_logical_batch_head_blocks_cross_requests_and_scheduler_chunks(tmp_path, family, dtype):
    from twinquant.integrations.sglang.scoring_worker import prepare_score_batch
    torch.manual_seed(75)
    hidden = [torch.randn(300, 9, dtype=dtype), torch.randn(277, 9, dtype=dtype)]
    selected = [list(range(300)), [276, 0] + list(range(275))]
    targets = [[i % 31 for i in range(len(s))] for s in selected]
    groups = [dict(input_ids=list(range(len(h))), positions=s, targets=t, sizes=[len(t)])
              for h,s,t in zip(hidden, selected, targets)]
    key, rids = prepare_score_batch(tmp_path, groups)
    head = torch.nn.Linear(9, 31, bias=False).to(dtype)
    # Independent original streamed scorer: flatten every target, THEN partition.
    flat = torch.cat([h[s] for h,s in zip(hidden, selected)])
    token_ids = torch.tensor(targets[0] + targets[1])
    probabilities = []
    for start in range(0, len(flat), 256):
        logits = head(flat[start:start+256])
        probabilities.append(F.log_softmax(logits.float() if family=='llama' else logits, dim=-1))
    probs = torch.cat(probabilities)
    values = probs[torch.arange(len(flat)), token_ids]
    expected = [values[:300].sum().float().item(), values[300:].sum().float().item()]
    calls=[]
    head.register_forward_pre_hook(lambda m,args: calls.append(args[0].shape[0]))
    scorer = WorkerScorer({'directory':str(tmp_path)}, NS(model_type=family))
    # The second request arrives first. The first spans two scheduler chunks.
    for index,start,end in [(1,0,277),(0,0,260),(0,260,300)]:
        batch=NS(rids=[rids[index]], forward_mode=NS(name='EXTEND'), extend_seq_lens_cpu=[end-start])
        scorer.finish(NS(lm_head=head), torch.arange(start,end), torch.arange(start,end), batch, hidden[index][start:end])
    assert calls == [256,256,65]
    records=[json.loads((tmp_path/(rid+'.output.json')).read_text()) for rid in rids]
    assert [r['scores'][0][0] for r in records] == expected
    assert all(r['score_batch']==key for r in records)
    assert not scorer.pending and not scorer.cohorts


def test_logical_batch_rejects_mutated_membership_and_cleans_state(tmp_path):
    from twinquant.integrations.sglang.scoring_worker import prepare_score_batch
    request=dict(input_ids=[1,2],positions=[0,1],targets=[0,1],sizes=[2])
    key,rids=prepare_score_batch(tmp_path,[request,request])
    path=tmp_path/(rids[1]+'.input.json')
    changed=json.loads(path.read_text());changed['group_index']=0
    path.write_text(json.dumps(changed))
    scorer=WorkerScorer({'directory':str(tmp_path)},NS(model_type='qwen3'))
    batch=NS(rids=[rids[0]],forward_mode=NS(name='EXTEND'),extend_seq_lens_cpu=[2])
    with pytest.raises(ValueError,match='order changed'):
        scorer.finish(NS(lm_head=torch.nn.Identity()),torch.tensor([1,2]),torch.arange(2),batch,torch.ones(2,3))
    scorer.clear()
    assert not scorer.pending and not scorer.cohorts


def test_inverse_rotation_runs_on_global_selected_head_rows(tmp_path):
    from twinquant.integrations.sglang.scoring_worker import prepare_score_batch
    from twinquant.integrations.sglang.model import RotatedLMHead
    calls=[]
    class ShapeSensitiveRotation(torch.nn.Module):
        def forward(self,value,transpose=False):
            assert transpose
            calls.append(value.shape[0])
            # Stand in for shape-dependent GEMM rounding; moving row selection
            # across this operation must change the independent reference.
            return value + len(value)*.0001
    torch.manual_seed(76)
    hidden=[torch.randn(401,7),torch.randn(373,7)]
    selected=[list(range(300)),list(range(277))]
    groups=[dict(input_ids=list(range(len(h))),positions=s,targets=[i%11 for i in s],sizes=[len(s)])
            for h,s in zip(hidden,selected)]
    _,rids=prepare_score_batch(tmp_path,groups)
    linear=torch.nn.Linear(7,11,bias=False)
    head=RotatedLMHead(linear,ShapeSensitiveRotation())
    flat=torch.cat([h[s] for h,s in zip(hidden,selected)])
    probabilities=torch.cat([F.log_softmax(F.linear(block+len(block)*.0001,linear.weight),dim=-1)
                             for block in flat.split(256)])
    targets=torch.tensor([v for group in groups for v in group['targets']])
    values=probabilities[torch.arange(len(targets)),targets]
    expected=[values[:300].sum().item(),values[300:].sum().item()]
    scorer=WorkerScorer({'directory':str(tmp_path)},NS(model_type='llama'))
    for rid,h in zip(rids,hidden):
        n=len(h);batch=NS(rids=[rid],forward_mode=NS(name='EXTEND'),extend_seq_lens_cpu=[n])
        scorer.finish(NS(lm_head=head),torch.arange(n),torch.arange(n),batch,h)
    actual=[json.loads((tmp_path/(rid+'.output.json')).read_text()) for rid in rids]
    assert [r['scores'][0][0] for r in actual]==expected
    assert calls==[256,256,65]
    assert all(r['head_batching']=='logical_batch_256_rotation_v2' for r in actual)
