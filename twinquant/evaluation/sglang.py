"""Original lm-eval request preparation, independent SGLang model execution."""
import json
import os
from pathlib import Path
import select
import subprocess
import tempfile

import torch
from transformers import AutoConfig, PreTrainedModel
from twinquant.evaluation.scoring import BatchedLM


class ScoringClient:
    def __init__(self, args):
        root = Path(__file__).resolve().parents[2]
        python = Path(args.sglang_python or root / ".cache/sglang-0.5.23/bin/python").absolute()
        if not python.is_file():
            raise FileNotFoundError(python)
        self.temporary = tempfile.TemporaryDirectory(prefix="twinquant-score-")
        self.directory = Path(self.temporary.name)
        self.log_path = Path(args.output_path).with_suffix(".worker.log")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("x")
        settings = dict(
            model_path=str(Path(args.model_path).resolve()),
            directory=str(self.directory),
            attention_backend=args.attention_backend,
            prefill_attention_backend=args.prefill_attention_backend,
            decode_attention_backend=args.decode_attention_backend,
            attention_profile="upstream",
            max_running_requests=32,
            max_total_tokens=max(16384, args.max_length + 128),
            context_length=args.max_length + 8,
            mem_fraction_static=0.8,
            skip_tokenizer_init=True,
            base_gpu_id=int(args.device.split(":")[-1]),
            random_seed=1234,
        )
        r1_mode = getattr(args, "sglang_r1_fusion", "auto")
        development = getattr(args, "sglang_development", False)
        profile = getattr(args, "sglang_execution_profile", "eager")
        settings.update(r1_fusion=r1_mode, _development=development, execution_profile=profile)
        if profile in ("decode_graph", "service"):
            if not development:
                raise ValueError("Unqualified SGLang evaluation requires explicit development")
            if profile == "service":
                settings.update(
                    chunked_prefill_size=getattr(args, "sglang_chunk_size", 1024),
                    disable_overlap_schedule=True,
                )
        elif profile == "adaptive":
            settings.update(disable_radix_cache=True)
        config = self.directory / "worker.json"
        config.write_text(json.dumps(settings))
        reader, writer = os.pipe()
        env = dict(os.environ, PYTHONPATH=str(root))
        try:
            self.process = subprocess.Popen(
                [str(python), "-m", "twinquant.integrations.sglang.scoring_worker",
                 "--config", str(config), "--response-fd", str(writer)],
                cwd=root, env=env, stdin=subprocess.PIPE, stdout=self.log,
                stderr=subprocess.STDOUT, text=True, pass_fds=(writer,), start_new_session=True,
            )
        except BaseException:
            os.close(reader)
            self.log.close()
            self.temporary.cleanup()
            raise
        finally:
            os.close(writer)
        self.reader = os.fdopen(reader)
        try:
            ready = self.receive()
            if ready.get("max_req_input_len", 0) <= args.max_length:
                raise ValueError("SGLang effective input capacity cannot hold untruncated evaluation windows")
            self.identity = ready["server_info"]
            states = [state["twinquant"] for state in self.identity.get("internal_states", []) if "twinquant" in state]
            if (len(states) != 1 or self.identity.get("model_path") != settings["model_path"] or
                    self.identity.get("dtype") != args.dtype or
                    states[0].get("execution_contract") != "sglang_e2e_v2"):
                raise ValueError("Scoring worker identity does not match requested deployment")
            if states[0].get("execution_profile", "eager") != profile:
                raise ValueError("Scoring worker silently changed the requested execution profile")
            r1 = states[0].get("r1_fusion") or {}
            if (r1.get("requested") != r1_mode or
                    (r1_mode != "auto" and r1.get("effective") != r1_mode) or
                    (r1_mode == "auto" and r1.get("effective") != "none" and not r1.get("qualified"))):
                raise ValueError("Scoring worker silently changed requested R1 folding")
            if any(value not in ("fa3", "flashinfer") for value in states[0]["attention_backends"].values()):
                raise ValueError("Framework selected an attention backend outside the validated adapter scope")
        except BaseException:
            self.close()
            raise

    def receive(self):
        if not select.select([self.reader], [], [], 1800)[0]:
            raise TimeoutError(f"SGLang scoring worker timed out; see {self.log_path}")
        line = self.reader.readline()
        if not line:
            raise RuntimeError(f"SGLang worker exited ({self.process.poll()}); see {self.log_path}")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"] + "\n" + result.get("traceback", ""))
        return result

    def score(self, groups):
        payload = []
        for tokens, members in groups:
            positions, targets, sizes = [], [], []
            for _, request in members:
                continuation = request[2]
                sizes.append(len(continuation))
                positions.extend(range(len(tokens) - len(continuation), len(tokens)))
                targets.extend(continuation)
            payload.append(dict(input_ids=list(tokens), positions=positions, targets=targets, sizes=sizes))
        self.process.stdin.write(json.dumps({"op": "score", "groups": payload}) + "\n")
        self.process.stdin.flush()
        response = self.receive()
        self.identity = response["server_info"]
        records = response["results"]
        if len(records) != len(payload):
            raise ValueError("Missing scoring response")
        answers = []
        for expected, record in zip(payload, records, strict=True):
            if (len(record["scores"]) != len(expected["sizes"]) or
                    record["scored_tokens"] != len(expected["targets"])):
                raise ValueError("Scoring response coverage mismatch")
            answers.extend((float(score), bool(exact)) for score, exact in record["scores"])
        return answers

    def close(self):
        import signal
        if getattr(self, "_closed", False):
            return
        self._closed = True
        process = getattr(self, "process", None)

        def stop(sig):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass

        try:
            if process is not None and process.poll() is None:
                try:
                    process.stdin.write('{"op":"close"}\n')
                    process.stdin.flush()
                    process.wait(timeout=30)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    stop(signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        stop(signal.SIGKILL)
                        process.wait()
        finally:
            if process is not None:
                process.stdin.close()
            if hasattr(self, "reader"):
                self.reader.close()
            self.log.close()
            self.temporary.cleanup()


class ScoringProxy(PreTrainedModel):
    """CPU-only metadata for HFLM; never a replacement model forward."""
    def __init__(self, args):
        super().__init__(AutoConfig.from_pretrained(args.model_path, local_files_only=args.offline))
        self.anchor = torch.nn.Parameter(torch.empty(0, dtype=getattr(torch, args.dtype)), requires_grad=False)
        self.client = ScoringClient(args)
        from hashlib import sha256
        self.deployment_metadata = dict(manifest_sha256=sha256(
            (Path(args.model_path) / "twinquant.json").read_bytes()
        ).hexdigest())
        self.fp32_logits = self.config.model_type == "llama"

    def forward(self, *args, **kwargs):
        raise RuntimeError("The scoring proxy cannot execute a local model")


class SGLangLM(BatchedLM):
    def __init__(self, *args, **kwargs):
        kwargs["preserve_sequence_gemm"] = False
        super().__init__(*args, **kwargs)
        self.native_choice_guard = False

    def score(self, groups):
        if self.stop is not None and self.stop():
            raise InterruptedError("Evaluation interrupted")
        return self.model.client.score(groups)

    def get_model_info(self):
        return dict(
            model_dtype=str(self.model.dtype),
            model_revision="immutable_checkpoint",
            execution_runtime="sglang",
            metadata_proxy=True,
        )

    def stats(self):
        result = super().stats()
        result.update(
            scoring_backend="sglang_full_vocabulary",
            native_integer_gemm=True,
            head_batching="logical_batch_256_rotation_v2",
            timing_eligible=False,
            worker_identity=self.model.client.identity,
        )
        return result
