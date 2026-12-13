"""One frozen model, tokenizer and task cache per evaluation worker."""


def align_sharded_logits(lm, model):
    """Keep lm-eval's continuation indices and logits on the input device."""
    if not getattr(model, "_pipeline_placement", None):
        return
    original = lm._model_call

    def call(inputs, **kwargs):
        return original(inputs, **kwargs).to(inputs.device)

    lm._model_call = call


class EvaluationSession:
    def __init__(self):
        self.key = self.model = self.tokenizer = self.lm = None
        self.lm_key = None
        self.tasks = {}
        self.document_hashes = {}
        self.manager = None
        self.manager_options = None
        self.loads = 0
        self.graph = None
        from twinquant.evaluation.graph import ForwardTimer

        self.forward_timer = ForwardTimer()

    def bind(self, key, model, tokenizer):
        if self.key is not None:
            raise ValueError("A session must retain one model")
        self.key, self.model, self.tokenizer = key, model, tokenizer
        self.loads += 1

    def get_lm(self, args, model, tokenizer):
        from twinquant.evaluation.scoring import BatchedLM
        from twinquant.evaluation.config import parse_batch_size

        self.stop = getattr(args, "stop_requested", None)
        batch = parse_batch_size(args.batch_size)
        key = (id(model), str(batch), args.max_length, getattr(args, "scoring", None))
        if key != self.lm_key:
            if self.graph is not None:
                self.graph.clear()
                self.graph = None
            lm_class = BatchedLM
            if getattr(args, "runtime", "native") == "sglang":
                from twinquant.evaluation.sglang import SGLangLM
                lm_class = SGLangLM
            self.lm = lm_class(
                pretrained=model,
                tokenizer=tokenizer,
                device=args.device,
                dtype=args.dtype,
                batch_size=batch,
                max_length=args.max_length,
                trust_remote_code=False,
                scoring=args.scoring,
                stop=self.stop,
            )
            from pathlib import Path
            from twinquant.artifacts.io import atomic_json
            import time

            last_write = [0.0]

            def progress(stats, completed, total):
                now = time.monotonic()
                if self.output_path is None:
                    return
                if now - last_write[0] >= 10 or completed == total:
                    path = Path(self.output_path).with_suffix(".progress.json")
                    atomic_json(
                        path,
                        {
                            "status": "scoring",
                            "completed_batches_requests": completed,
                            "total_batches_requests": total,
                            **stats,
                        },
                    )
                    last_write[0] = now

            self.lm.progress_callback = progress

            def probe_progress(attempt):
                if self.output_path is not None:
                    atomic_json(
                        Path(self.output_path).with_suffix(".progress.json"),
                        {"status": "probing", "updated_at": time.time(), **attempt},
                    )

            self.lm.search.progress_callback = probe_progress
            original_call = self.lm._model_call
            # Full-model guards cost more than the grouped MoE launch savings
            # on the real 30B workload. Keep its default on the measured faster
            # eager path; ExactGraph remains available for validated workloads.
            graph_ready = model.config.model_type != "qwen3_moe"
            if args.backend == "int4_cuda" and len(self.lm.search.devices) == 1 and graph_ready:
                from twinquant.evaluation.graph import ExactGraph

                self.graph = ExactGraph(
                    model,
                    self.lm.decode,
                    min_calls=12,
                    max_graphs=4,
                    max_bytes=8 * 1024**3,
                    headroom_bytes=8 * 1024**3,
                )
                self.lm.graph = self.graph

            def guarded(inputs, **kwargs):
                if self.stop is not None and self.stop():
                    raise InterruptedError("Evaluation deadline reached")
                return self.forward_timer.run(original_call, inputs, **kwargs)

            self.lm._model_call = guarded
            self.lm_key = key
        self.output_path = getattr(args, "output_path", None)
        return self.lm

    def task_manager(self, include_path=None, *, names=()):
        from lm_eval.tasks import TaskManager
        from twinquant.evaluation.tasks import task_index_options

        options = task_index_options(names, include_path)
        if self.manager is None or options != self.manager_options:
            self.manager = TaskManager(**options)
            self.manager_options = options
            self.tasks.clear()
            self.document_hashes.clear()
        return self.manager

    def task_objects(self, names, include_path=None):
        from lm_eval.tasks import get_task_dict

        self.task_manager(include_path, names=names)
        for name in names:
            if name not in self.tasks:
                self.tasks.update(get_task_dict([name], task_manager=self.manager))
            # build_all_requests replaces instances; never carry shard responses.
            self.tasks[name]._instances = None
        return {name: self.tasks[name] for name in names}

    def close(self):
        if self.graph is not None:
            self.graph.clear()
            self.graph = None
        if self.model is not None and hasattr(self.model, "client"):
            self.model.client.close()
        self.model = self.tokenizer = self.lm = self.key = self.lm_key = None
        self.tasks.clear()
        self.document_hashes.clear()
        self.manager = None
        self.manager_options = None

    def task_hashes(self, name):
        if name not in self.document_hashes:
            from twinquant.evaluation.shards import document_hash

            self.document_hashes[name] = tuple(
                document_hash(doc) for doc in self.tasks[name].eval_docs
            )
        return self.document_hashes[name]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
