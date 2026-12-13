"""Evaluation-only full-vocabulary scoring in the real SGLang worker.

The lm-eval process owns tokenization, windows, requests and aggregation. This
module only scores explicit (position, target) pairs with the saved model head.
It never uses API top-k probabilities and is never enabled for timing runs.
"""
import json
from pathlib import Path
import re

import torch
from torch.nn import functional as F


def score_hidden(head, hidden, positions, targets, sizes, *, fp32_logits=False):
    if len(positions) != len(targets) or sum(sizes) != len(targets) or not sizes or min(sizes) <= 0:
        raise ValueError("Invalid likelihood target coverage")
    if not positions or min(positions) < 0 or max(positions) >= len(hidden):
        raise ValueError("Likelihood positions outside input")
    values, greedy = [], []
    for start in range(0, len(targets), 256):
        end = start + 256
        indices = torch.tensor(positions[start:end], device=hidden.device, dtype=torch.long)
        target = torch.tensor(targets[start:end], device=hidden.device, dtype=torch.long)
        logits = head(hidden.index_select(0, indices))
        if fp32_logits:
            logits = logits.float()
        probabilities = F.log_softmax(logits, dim=-1)
        if not torch.isfinite(probabilities).all():
            raise ValueError("Nonfinite full-vocabulary scoring output")
        values.append(probabilities.gather(-1, target[:, None]).squeeze(-1))
        # Argmax on rounded log probabilities matches the original scorer,
        # including low-precision ties, rather than API top-k ordering.
        greedy.append(probabilities.argmax(-1).eq(target))
    values, greedy = torch.cat(values), torch.cat(greedy)
    scores, exact, offset = [], [], 0
    for size in sizes:
        scores.append(values[offset:offset+size].clone().sum())
        exact.append(greedy[offset:offset+size].all())
        offset += size
    return list(zip(torch.stack(scores).float().cpu().tolist(), torch.stack(exact).cpu().tolist()))


class WorkerScorer:
    def __init__(self, spec, config):
        self.directory = Path(spec["directory"]).resolve(strict=True)
        self.fp32_logits = config.model_type == "llama"
        self.calls = self.scored_tokens = 0
        self.pending = {}
        self.cohorts = {}

    def _cohort(self, rid, request):
        """One client score() call owns the head's 256-row partitioning."""
        key = request.get("score_batch", rid)
        if key not in self.cohorts:
            if key == rid:
                rids = [rid]  # Standalone diagnostic request.
            else:
                if not re.fullmatch(r"batch_[0-9a-f]{32}", key):
                    raise ValueError("Invalid logical scoring batch")
                rids = json.loads((self.directory / (key + ".json")).read_text())["request_ids"]
                if (not rids or len(set(rids)) != len(rids) or
                        any(not re.fullmatch(r"score_[0-9a-f]{32}", r) for r in rids)):
                    raise ValueError("Invalid scoring batch membership")
            requests, offsets, cursor = [], [], 0
            for index, member in enumerate(rids):
                data = json.loads((self.directory / (member + ".input.json")).read_text())
                if key != rid and (data.get("score_batch") != key or data.get("group_index") != index):
                    raise ValueError("Scoring batch order changed")
                if (not data["sizes"] or min(data["sizes"]) <= 0 or
                        sum(data["sizes"]) != len(data["targets"]) or
                        len(data["targets"]) != len(data["positions"])):
                    raise ValueError("Invalid likelihood target coverage")
                offsets.append(cursor)
                cursor += len(data["targets"])
                requests.append(data)
            self.cohorts[key] = dict(rids=rids, requests=requests, offsets=offsets,
                total=cursor, cursor=0, values=[], greedy=[])
        cohort = self.cohorts[key]
        if rid not in cohort["rids"] or request != cohort["requests"][cohort["rids"].index(rid)]:
            raise ValueError("Scoring request changed within logical batch")
        return key, cohort

    def _drain(self, model, key, cohort):
        # Scheduler batches and chunks may finish out of order. Only advance
        # complete blocks in the ORIGINAL client target order; never sum chunks.
        while cohort["cursor"] < cohort["total"]:
            start = cohort["cursor"]
            end = min(start + 256, cohort["total"])
            pieces, targets = [], []
            for rid, request, offset in zip(cohort["rids"], cohort["requests"], cohort["offsets"], strict=True):
                left, right = max(start-offset, 0), min(end-offset, len(request["targets"]))
                if left >= right:
                    continue
                state = self.pending.get(rid)
                if state is None or any(i not in state["covered"] for i in range(left, right)):
                    return
                pieces.append(state["hidden"][left:right])
                targets.extend(request["targets"][left:right])
            hidden = torch.cat(pieces)
            logits = model.lm_head(hidden)
            if self.fp32_logits:
                logits = logits.float()
            probabilities = F.log_softmax(logits, dim=-1)
            if not torch.isfinite(probabilities).all():
                raise ValueError("Nonfinite full-vocabulary scoring output")
            target = torch.tensor(targets, device=hidden.device, dtype=torch.long)
            values = probabilities.gather(-1, target[:, None]).squeeze(-1)
            greedy = probabilities.argmax(-1).eq(target)
            cohort["values"].append(values)
            cohort["greedy"].append(greedy)
            cohort["cursor"] = end
        if not all(self.pending[r]["next_position"] == len(q["input_ids"])
                   for r, q in zip(cohort["rids"], cohort["requests"], strict=True)):
            return
        values, greedy = torch.cat(cohort["values"]), torch.cat(cohort["greedy"])
        for rid, request, offset in zip(cohort["rids"], cohort["requests"], cohort["offsets"], strict=True):
            sums, exact = [], []
            for size in request["sizes"]:
                sums.append(values[offset:offset+size].clone().sum())
                exact.append(greedy[offset:offset+size].all())
                offset += size
            scores = list(zip(torch.stack(sums).float().cpu().tolist(), torch.stack(exact).cpu().tolist()))
            state = self.pending[rid]
            result = self.directory / (rid + ".output.json")
            temporary = result.with_suffix(".tmp")
            temporary.write_text(json.dumps({"request_id": rid, "scores": scores,
                "input_tokens": state["next_position"], "scored_tokens": len(request["targets"]),
                "prefill_chunks": state["chunks"], "score_batch": key,
                "head_batching": "logical_batch_256_rotation_v2", "timing_eligible": False}, allow_nan=False))
            temporary.replace(result)
            self.calls += 1
            self.scored_tokens += len(request["targets"])
            del self.pending[rid]
        del self.cohorts[key]

    def clear(self):
        self.pending.clear()
        self.cohorts.clear()

    def finish(self, model, ids, positions, batch, hidden):
        if not batch.rids:
            return  # Framework initialization, not a scoring request.
        if batch.forward_mode.name != "EXTEND":
            raise ValueError("Likelihood worker expects prefill-only scoring")
        lengths = batch.extend_seq_lens_cpu
        if len(batch.rids) != len(lengths) or sum(lengths) != len(ids):
            raise ValueError("Scoring packed request coverage mismatch")
        ids_cpu, positions_cpu = ids.cpu().tolist(), positions.cpu().tolist()
        offset = 0
        for rid, count in zip(batch.rids, lengths, strict=True):
            if not re.fullmatch(r"score_[0-9a-f]{32}", rid):
                raise ValueError("Scoring worker received a non-scoring request")
            source = self.directory / (rid + ".input.json")
            result = self.directory / (rid + ".output.json")
            request = json.loads(source.read_text())
            if result.exists():
                raise ValueError("Duplicate scoring result")
            state = self.pending.get(rid)
            if state is None:
                sizes, selected = request["sizes"], request["positions"]
                if (not sizes or min(sizes) <= 0 or sum(sizes) != len(selected)
                        or len(selected) != len(request["targets"]) or not selected
                        or min(selected) < 0 or max(selected) >= len(request["input_ids"])):
                    raise ValueError("Invalid likelihood target coverage")
                state = dict(request=request, next_position=0, covered=set(),
                    hidden=hidden.new_empty((len(selected), hidden.shape[-1])), chunks=0)
            elif request != state["request"]:
                raise ValueError("Scoring request changed between chunks")
            key, cohort = self._cohort(rid, request)
            start = state["next_position"]
            end = start + count
            if (count <= 0 or end > len(request["input_ids"])
                    or ids_cpu[offset:offset+count] != request["input_ids"][start:end]
                    or positions_cpu[offset:offset+count] != list(range(start, end))):
                raise ValueError("Scoring token/position mismatch; missing or repeated chunk/prefix")
            indices = [i for i, pos in enumerate(request["positions"]) if start <= pos < end]
            if indices:
                source_rows = torch.tensor([request["positions"][i]-start+offset for i in indices],
                                           device=hidden.device, dtype=torch.long)
                destination_rows = torch.tensor(indices, device=hidden.device, dtype=torch.long)
                state["hidden"].index_copy_(0, destination_rows, hidden.index_select(0, source_rows))
                state["covered"].update(indices)
            state["next_position"] = end
            state["chunks"] += 1
            offset += count
            self.pending[rid] = state
            if end == len(request["input_ids"]) and len(state["covered"]) != len(request["targets"]):
                raise ValueError("Incomplete scoring target coverage")
            self._drain(model, key, cohort)
