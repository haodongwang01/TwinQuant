"""Shared likelihood batching and token-chunked full-vocabulary scoring.

Tokenization and task aggregation remain owned by lm-eval. Reference mode keeps
its full-logits mathematics; streamed mode avoids materializing context logits.
"""

from collections import Counter
import time
import torch
from torch.nn import functional as F
from tqdm import tqdm
from lm_eval import utils
from lm_eval.models.huggingface import HFLM
from twinquant.evaluation.config import AUTO_BATCH_CANDIDATES, AUTO_BATCH_POLICY, parse_batch_size
from twinquant.evaluation.batching import BatchSearch, release_temporaries


class BatchedLM(HFLM):
    def __init__(
        self,
        *args,
        scoring="reference",
        stop=None,
        preserve_sequence_gemm=True,
        **kwargs,
    ):
        requested = parse_batch_size(kwargs.get("batch_size", "auto"))
        kwargs["max_batch_size"] = 1
        super().__init__(*args, **kwargs)
        self.requested_batch = requested
        self.scoring = scoring
        self.stop = stop
        self.search = BatchSearch(self.model)
        self.batch_counts = Counter()
        self.oom_retries = 0
        self.reused_probe_batches = 0
        self.valid_tokens = self.padded_tokens = self.scored_requests = 0
        self.scoring_seconds = 0.0
        self.graph = None
        self.probing = False
        self.progress_callback = None
        self.fp32_logits = bool(getattr(self.model, "fp32_logits", False))
        from twinquant.evaluation.numerics import SequenceLinears

        protection = SequenceLinears(self.model)
        self.sequence_linears = protection if preserve_sequence_gemm else None
        self.native_choice_guard = not protection.quantized
        self.choice_tasks = {}
        self.stable_requests = 0
        self.stable_seconds = 0.0

    def stats(self):
        return {
            "requested_batch_size": self.requested_batch,
            "actual_batches": dict(self.batch_counts),
            "batch_probe_seconds": self.search.seconds,
            "batch_probe_attempts": list(self.search.attempts),
            "oom_retries": self.oom_retries,
            "reused_probe_batches": self.reused_probe_batches,
            "batch_search_policy": AUTO_BATCH_POLICY
            if self.requested_batch == "auto"
            else "fixed",
            "batch_candidates": list(AUTO_BATCH_CANDIDATES)
            if self.requested_batch == "auto"
            else [],
            "valid_input_tokens": self.valid_tokens,
            "padded_input_tokens": self.padded_tokens,
            "scored_requests": self.scored_requests,
            "scoring_seconds": self.scoring_seconds,
            "scoring_backend": self.scoring,
            "preserve_sequence_gemm": bool(
                self.sequence_linears and self.sequence_linears.quantized
            ),
            "preserve_sequence_norm": bool(
                self.sequence_linears and self.sequence_linears.quantized
            ),
            "preserve_sequence_attention": bool(
                self.sequence_linears and self.sequence_linears.quantized
            ),
            "native_integer_gemm": bool(
                self.sequence_linears and self.sequence_linears.native_integer
            ),
            "peak_memory_bytes": self.search.peak_memory(),
            "native_choice_guard": self.native_choice_guard,
            "stable_requests": self.stable_requests,
            "stable_seconds": self.stable_seconds,
        }

    def loglikelihood(self, requests, disable_tqdm=False):
        answers = super().loglikelihood(requests, disable_tqdm=disable_tqdm)
        if not self.native_choice_guard or self.requested_batch == 1:
            return answers
        from twinquant.evaluation.choices import close_choices

        selected = close_choices(
            requests, answers, self.choice_tasks, self.softmax_dtype or self.model.dtype
        )
        if not selected:
            return answers
        previous = (self.requested_batch, self.scoring)
        started = time.perf_counter()
        self.requested_batch, self.scoring = (1, "reference")
        try:
            refined = super().loglikelihood(
                [requests[i] for i in selected], disable_tqdm=True
            )
        finally:
            self.requested_batch, self.scoring = previous
        for index, answer in zip(selected, refined, strict=True):
            answers[index] = answer
        self.stable_requests += len(selected)
        self.stable_seconds += time.perf_counter() - started
        return answers

    def decode(self, inputs):
        return self.model.model(input_ids=inputs, use_cache=False, return_dict=True)[0]

    def head(self, hidden):
        logits = self.model.lm_head(hidden)
        return logits.float() if self.fp32_logits else logits

    @staticmethod
    def _graph_key(groups):
        return ("causal_no_kv_v1", tuple((len(tokens) for tokens, _ in groups)))

    def _decode(self, ids, groups):
        if self.graph is not None and not self.probing:
            return self.graph(ids, graph_key=self._graph_key(groups))
        return self.decode(ids)

    @torch.no_grad()
    def score(self, groups):
        from contextlib import nullcontext

        lengths = [len(tokens) for tokens, _ in groups]
        context = (
            self.sequence_linears.bind(lengths)
            if self.sequence_linears is not None
            else nullcontext()
        )
        with context:
            return self._score(groups)

    def _score(self, groups):
        if self.stop is not None and self.stop():
            raise InterruptedError("Evaluation deadline reached")
        length = max((len(tokens) for tokens, _ in groups))
        ids = torch.zeros((len(groups), length), dtype=torch.long, device=self.device)
        rows, positions, targets, sizes = ([], [], [], [])
        for row, (tokens, members) in enumerate(groups):
            ids[row, : len(tokens)] = torch.tensor(
                tokens, dtype=torch.long, device=self.device
            )
            for _, request in members:
                continuation = request[2]
                n = len(continuation)
                rows.extend([row] * n)
                positions.extend(range(len(tokens) - n, len(tokens)))
                targets.extend(continuation)
                sizes.append(n)
        if self.scoring == "reference":
            if (
                self.graph is not None
                and self.sequence_linears is not None
                and self.sequence_linears.native_integer
            ):
                logits = self.head(self._decode(ids, groups))
            else:
                logits = self._model_call(ids)
            probabilities = F.log_softmax(logits, dim=-1, dtype=self.softmax_dtype)
            row_ids = torch.tensor(rows, device=logits.device)
            pos_ids = torch.tensor(positions, device=logits.device)
            token_ids = torch.tensor(targets, device=logits.device)
            values, greedy = ([], [])
            for start in range(0, len(targets), 256):
                end = start + 256
                selected = probabilities[row_ids[start:end], pos_ids[start:end]]
                target = token_ids[start:end]
                values.append(selected.gather(-1, target[:, None]).squeeze(-1))
                greedy.append(selected.argmax(-1).eq(target))
            values, greedy = (torch.cat(values), torch.cat(greedy))
        else:
            hidden = self._decode(ids, groups)
            row_ids = torch.tensor(rows, device=hidden.device)
            pos_ids = torch.tensor(positions, device=hidden.device)
            token_ids = torch.tensor(targets, device=hidden.device)
            values, greedy = ([], [])
            for start in range(0, len(targets), 256):
                end = start + 256
                logits = self.head(hidden[row_ids[start:end], pos_ids[start:end]])
                log_probs = F.log_softmax(logits, dim=-1, dtype=self.softmax_dtype)
                target = token_ids[start:end].to(logits.device)
                values.append(log_probs.gather(-1, target[:, None]).squeeze(-1))
                greedy.append(log_probs.argmax(-1).eq(target))
            values, greedy = (torch.cat(values), torch.cat(greedy))
        sums, exact = ([], [])
        offset = 0
        for size in sizes:
            sums.append(values[offset : offset + size].clone().sum())
            exact.append(greedy[offset : offset + size].all())
            offset += size
        return list(
            zip(
                torch.stack(sums).float().cpu().tolist(),
                torch.stack(exact).cpu().tolist(),
            )
        )

    def _loglikelihood_tokens(self, requests, disable_tqdm=False, override_bs=None):
        if not requests:
            return []
        grouped = {}
        for index, request in enumerate(requests):
            _, context, continuation = request
            if not context or not continuation or len(continuation) > self.max_length:
                raise ValueError(
                    "Expected nonempty context/continuation within max_length"
                )
            tokens = (context + continuation)[-(self.max_length + 1) :][:-1]
            key = tuple(context + continuation[:-1]) if self.logits_cache else (index,)
            if key not in grouped:
                grouped[key] = (tokens, [])
            grouped[key][1].append((index, request))
        groups = sorted(grouped.values(), key=lambda g: (-len(g[0]), tuple(g[0])))
        automatic = isinstance(self.requested_batch, str) and override_bs is None
        fixed = override_bs or (self.requested_batch if not automatic else None)
        answers = [None] * len(requests)
        batches = {}
        graph_plan = None
        cursor = 0
        bar = tqdm(
            total=len(requests),
            disable=disable_tqdm or self.rank != 0,
            desc="Scoring requests",
        )
        try:
            while cursor < len(groups):
                length = len(groups[cursor][0])
                bucket = min(self.max_length, 1 << max(0, (length - 1).bit_length()))
                key = bucket
                end = cursor + 1
                while end < len(groups) and len(groups[end][0]) > bucket // 2:
                    end += 1
                if automatic and key not in batches:
                    self.probing = True
                    try:
                        batches[key] = self.search.find(self.score, groups[cursor:end])
                    finally:
                        self.probing = False
                size = min(
                    batches[key] if automatic else fixed,
                    (end if automatic else len(groups)) - cursor,
                )
                if self.graph is not None:
                    planned_size = batches[key] if automatic else fixed
                    plan_key = (key if automatic else None, planned_size)
                    if graph_plan != plan_key:
                        stop = end if automatic else len(groups)
                        chunks = [
                            groups[start : min(start + planned_size, stop)]
                            for start in range(cursor, stop, planned_size)
                        ]
                        self.graph.planned_shapes = Counter(
                            (
                                (
                                    (
                                        len(part),
                                        max((len(tokens) for tokens, _ in part)),
                                    ),
                                    self._graph_key(part),
                                )
                                for part in chunks
                            )
                        )
                        graph_plan = plan_key
                chunk = groups[cursor : cursor + size]
                started = time.perf_counter()
                try:
                    scores = self.search.take_result(size) if automatic else None
                    if scores is None:
                        scores = self.score(chunk)
                    else:
                        self.reused_probe_batches += 1
                except torch.OutOfMemoryError:
                    if not automatic or size == 1:
                        raise
                    if self.graph is not None:
                        self.graph.clear()
                    release_temporaries(self.search.devices)
                    batches[key] = max(
                        (
                            candidate
                            for candidate in AUTO_BATCH_CANDIDATES
                            if candidate < size
                        )
                    )
                    self.oom_retries += 1
                    graph_plan = None
                    continue
                self.scoring_seconds += time.perf_counter() - started
                members = [member for _, entries in chunk for member in entries]
                for (index, request), answer in zip(members, scores, strict=True):
                    answers[index] = answer
                    if request[0] is not None:
                        self.cache_hook.add_partial("loglikelihood", request[0], answer)
                self.batch_counts[f"{size}x{length}"] += 1
                self.valid_tokens += sum((len(tokens) for tokens, _ in chunk))
                self.padded_tokens += size * length
                self.scored_requests += len(members)
                if self.graph is not None:
                    shape_key = ((len(chunk), length), self._graph_key(chunk))
                    self.graph.planned_shapes[shape_key] -= 1
                cursor += size
                bar.update(len(members))
                if self.progress_callback is not None:
                    self.progress_callback(self.stats(), cursor, len(groups))
        finally:
            if self.graph is not None:
                self.graph.planned_shapes = None
            bar.close()
        return answers

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        windows, counts = ([], [])
        for request in requests:
            pieces = list(
                map(
                    utils.make_disjoint_window,
                    utils.get_rolling_token_windows(
                        token_list=self.tok_encode(request.args[0]),
                        prefix_token=self.prefix_token_id,
                        max_seq_len=self.max_length,
                        context_len=1,
                    ),
                )
            )
            counts.append(len(pieces))
            windows.extend(
                ((None, context, continuation) for context, continuation in pieces)
            )
        scores = self._loglikelihood_tokens(windows, disable_tqdm=disable_tqdm)
        totals, cursor = ([], 0)
        for request, count in zip(requests, counts, strict=True):
            total = sum((score[0] for score in scores[cursor : cursor + count]))
            totals.append(total)
            self.cache_hook.add_partial("loglikelihood_rolling", request.args, total)
            cursor += count
        return totals
