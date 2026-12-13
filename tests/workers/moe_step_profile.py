"""Real full-loss rotation/QAT pilots; never an abbreviated training recipe."""

import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from twinquant.artifacts.io import atomic_json, atomic_save, load
from twinquant.training.stages.telemetry import StepTrace
from tests.workers.common import read, source_digest
from tests.workers.moe_acceleration import device_identity


def check_deadline():
    if time.time() >= float(os.environ.get("TWINQUANT_PILOT_DEADLINE", "inf")):
        raise TimeoutError("Diagnostic GPU budget exhausted")


def write_primary_report(path, report):
    # torchrun exports RANK before the process group is initialized.
    if int(os.environ.get("RANK", "0")) == 0:
        atomic_json(path, report)


def install_candidate(model, backend):
    if backend == "optimized":
        from twinquant.training.moe.backend import install

        install(model)
        return
    if backend in ("activation_qat", "activation_rotation"):
        from twinquant.training.kernels.activation_qdq import install

        install(model)
        backend = "checked_qat" if backend == "activation_qat" else "prepared_optimizer"
    if backend == "prepared_optimizer":
        backend = "prepared_grouped"
    if backend == "checked_qat":
        model._moe_batched_validation = True
        backend = "prepared_qat"
    if backend != "reference":
        from twinquant.training.moe.backend import install_routing

        install_routing(model)
    if backend in ("grouped", "fused_grouped", "prepared_grouped", "prepared_qat"):
        from twinquant.training.moe.qdq_experts import install_grouped_qdq

        install_grouped_qdq(model)
    if backend in ("rotation", "grouped", "cache", "fused", "fused_grouped", "graph", "fused_graph", "preparation", "prepared_grouped", "prepared_qat"):
        from twinquant.training.modeling.cache import enable_fast_metadata

        enable_fast_metadata(model)
    if backend in ("fused", "fused_grouped", "fused_graph", "prepared_qat"):
        from twinquant.training.kernels.frozen_lsq import install

        install(model)
    if backend in ("graph", "fused_graph"):
        from twinquant.training.kernels.polar_graph import install

        install(model)
    if backend in ("preparation", "prepared_grouped"):
        from twinquant.training.kernels.preparation_graph import install

        install(model)
    if backend == "prepared_qat":
        from twinquant.training.kernels.effective_preparation_graph import install

        install(model)


def states(model):
    return {name: {"parameter": p.detach().cpu().clone(),
                   "gradient": p.grad.detach().cpu().clone() if p.grad is not None else None}
            for name, p in model.named_parameters() if p.requires_grad}


def save_states(model, args, suffix=""):
    """Reject a failed real numeric gate before starting another pilot update."""
    actual = states(model)
    target = args.output.with_name(args.output.stem + suffix + ".pt")
    atomic_save(target, actual)
    if args.reference is None:
        return
    from tests.workers.moe_compare import compare, json_safe

    reference = (args.reference_first if suffix == "_first" and args.reference_first is not None
                 else args.reference.with_name(args.reference.stem + suffix + ".pt"))
    initial = load(args.output.with_name(args.output.stem + "_initial.pt"))
    reference_initial = load(getattr(args, "reference_initial", None)
                             or args.reference.with_name(args.reference.stem + "_initial.pt"))
    if any(name not in reference_initial or not torch.equal(initial[name], reference_initial[name])
           for name in actual):
        result = {"passed": False, "reason": "Pilot initial state changed"}
    else:
        result = compare(load(reference), actual, initial)
    result.update(source_sha256=source_digest(), reference=str(reference), candidate=str(target))
    atomic_json(target.with_name(target.stem + "_comparison.json"), json_safe(result))
    if not result["passed"]:
        raise FloatingPointError(f"Real-model numeric gate failed: {target.stem}")


def rotation(args, report, began):
    from twinquant.adapters import ModelLayout
    from twinquant.training.artifacts.prepared import load_prepared
    from twinquant.training.stages.rotation.checkpoint import load_checkpoint
    from twinquant.training.stages.rotation.distributed import (initialize_distributed, configure_trainables,
                                                shard_model, build_optimizers, synchronize_and_clip,
                                                rank, world_size)
    from twinquant.training.stages.data import TeacherRecords, anchor_index
    from twinquant.training.modeling import qdq_context, checkpoint_contexts
    from twinquant.training.pipeline.manifest import worker_config
    from twinquant.training.stages.rotation.runner import anchor_loss, clamp_trainable_scales
    from twinquant.data.recipe import DataRecipe

    device = initialize_distributed()
    spec = read(args.source_run / "pipeline.json")
    config = worker_config(args.source_run, spec)
    model = load_prepared(args.source_run / "prepared", 8)
    if config.options.rotation_branch_weight:
        from twinquant.training.modeling import attach_branch_references

        attach_branch_references(model)
    install_candidate(model, args.backend)
    rates = configure_trainables(model, "rotate", rotation_options=config.options)
    model = shard_model(model, device)
    optimizers = build_optimizers(model, rates)
    if args.backend in ("rotation", "grouped", "fused", "fused_grouped", "graph", "fused_graph", "preparation", "prepared_grouped", "prepared_optimizer", "activation_rotation"):
        from twinquant.training.moe.rotation import install_batched_rotation

        install_batched_rotation(optimizers, graphs=args.backend in ("prepared_optimizer", "activation_rotation"))
    snapshot = args.snapshot or args.source_run / "checkpoints/rotated"
    meta = read(snapshot / "metadata.json")
    load_checkpoint(snapshot, model, fingerprint=spec["fingerprint"])
    report["optimizer_initialization"] = "fresh_from_model_weights"
    if args.backend in ("graph", "fused_graph"):
        from twinquant.training.kernels.polar_graph import warm, statistics

        warm(model)
        report["polar_graph"] = statistics()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={
        "use_reentrant": False, "context_fn": lambda: checkpoint_contexts(model)})
    model.train()
    data = load(args.source_run / "prepared/data.pt")
    recipe = DataRecipe(**spec["identity"]["recipe"])
    records = TeacherRecords(args.source_run / "prepared/teacher/anchors",
                             len(data["splits"].train.blocks))
    anchors = ModelLayout.from_config(model.config).anchors
    report.update(setup_seconds=time.monotonic() - began, snapshot=str(snapshot),
                  source_step=meta.get("stage_step", meta.get("completed_step", 0)), steps=[], world_size=world_size(),
                  fingerprint=spec["fingerprint"], block_length=recipe.block_size,
                  accumulation=config.options.rotation_accumulation, devices=device_identity())
    if rank() == 0:
        atomic_json(args.output, report)
        atomic_save(args.output.with_name(args.output.stem + "_initial.pt"),
                    {name: p.detach().cpu().clone() for name, p in model.named_parameters()
                     if p.requires_grad})
    torch.cuda.reset_peak_memory_stats(device)
    for offset in range(args.steps):
        check_deadline()
        if world_size() > 1:
            # Rank 0 saves/compares diagnostic states between updates. Keep
            # that pilot-only I/O out of the following rank's training timer.
            dist.barrier()
        step = meta["stage_step"] + offset
        trace, values = StepTrace((device,)), []
        profiler = None
        if args.profile_first and offset == 0:
            import cProfile

            profiler = cProfile.Profile()
            profiler.enable()
        started = time.monotonic()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        for micro in range(config.options.rotation_accumulation // world_size()):
            index = anchor_index(config.options.rotation_accumulation * step + micro * world_size() + rank(), recipe)
            statistics = {}
            with qdq_context(model, factors=True, branches=bool(config.options.rotation_branch_weight),
                             branch_tokens=config.options.rotation_branch_tokens):
                with trace.measure("forward_objective"):
                    loss = anchor_loss(model, data["splits"].train.blocks[index], records[index],
                                       device, anchors, statistics=statistics, options=config.options,
                                       branch_weight=config.options.rotation_branch_weight)
                with trace.measure("backward"):
                    loss.backward()
            values.append(statistics)
        with trace.measure("synchronize_clip"):
            norm = synchronize_and_clip(model, recipe.max_grad_norm,
                                        config.options.rotation_accumulation // world_size(), mode="legacy")
        with trace.measure("optimizer"):
            for optimizer in optimizers:
                optimizer.step()
            clamp_trainable_scales(model)
        row = {"step": step + 1, "seconds": time.monotonic() - started,
               "phases": trace.seconds, "losses": values, "gradient_norm": norm}
        if args.backend in ("preparation", "prepared_grouped", "prepared_optimizer", "activation_rotation", "optimized"):
            from twinquant.training.kernels.preparation_graph import statistics as graph_statistics

            row["preparation_graph"] = graph_statistics()
        if args.backend in ("prepared_optimizer", "activation_rotation", "optimized"):
            from twinquant.training.kernels.rotation_update_graph import statistics as update_statistics

            row["optimizer_graph"] = update_statistics()
        if profiler is not None:
            profiler.disable()
            profiler.dump_stats(str(args.output.with_suffix(f".rank{rank()}.prof")))
        gathered = [None] * world_size()
        if world_size() > 1:
            dist.all_gather_object(gathered, row)
        else:
            gathered = [row]
        report["steps"].append({"seconds": max(r["seconds"] for r in gathered), "ranks": gathered})
        if rank() == 0:
            atomic_json(args.output, report)
            print(json.dumps(report["steps"][-1]), flush=True)
            if args.save_first and offset == 0:
                save_states(model, args, "_first")
    if rank() == 0:
        save_states(model, args)
        report.update(wall_seconds=time.monotonic() - began, status="complete",
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
        atomic_json(args.output, report)
    if dist.is_initialized():
        dist.destroy_process_group()


def qat(args, report, began):
    from twinquant.training.pipeline.manifest import qat_inputs, source_model
    from twinquant.training.stages.qat import (TransformTrainingConfig, attach_transforms,
        configure_window, capture_prefix, build_optimizer, transform_state, restore_transforms)
    from twinquant.training.stages.qat.runner import train_step, sample_order, measure
    from twinquant.training.modeling import qdq_context
    from twinquant.training.modeling.cache import frozen_training_cache, clear_training_caches
    from twinquant.training.stages.runtime import FullTeacherTargets

    spec = read(args.source_run / "pipeline.json")
    train, valid, identity = qat_inputs(args.source_run, spec)
    model = source_model(args.source_run, spec)
    install_candidate(model, args.backend)
    attach_transforms(model)
    if args.backend in ("graph", "fused_graph"):
        from twinquant.training.kernels.polar_graph import warm, statistics

        warm(model)
        report["polar_graph"] = statistics()
    config = TransformTrainingConfig(**spec["settings"]["training"])
    teacher = FullTeacherTargets(args.source_run / "data/teacher")
    initial = transform_state(model)
    atomic_save(args.output.with_name(args.output.stem + "_initial.pt"), initial)
    report.update(setup_seconds=time.monotonic() - began, windows=[],
                  config=vars(config), fingerprint=spec["fingerprint"],
                  training_tokens=len(train[0]["input_ids"]), world_size=2, devices=device_identity())
    atomic_json(args.output, report)
    for start in args.windows:
        check_deadline()
        report["progress"] = {"phase": "prepare_window", "window": start}
        atomic_json(args.output, report)
        restore_transforms(model, initial)
        model.train()
        params = configure_window(model, "qsd", start, config)
        optimizer = build_optimizer(params, config)
        order = sample_order(train, spec["seed"] + start // config.window_size)
        prefixes = [None] * len(train)
        window = {"start": start, "steps": []}
        report["windows"].append(window)
        with qdq_context(model), frozen_training_cache(model):
            started = time.monotonic()
            needed = sorted({order[i % len(order)] for i in range(args.steps * config.accumulation)})
            for index in needed:
                check_deadline()
                prefixes[index] = capture_prefix(model, train[index], start)
            torch.cuda.synchronize(0)
            torch.cuda.synchronize(1)
            window["prefix_seconds"] = time.monotonic() - started
            for step in range(1, args.steps + 1):
                check_deadline()
                report["progress"] = {"phase": "train_step", "window": start, "step": step}
                atomic_json(args.output, report)
                trace = StepTrace(("cuda:0", "cuda:1"))
                profiler = None
                if args.profile_first and step == 1:
                    import cProfile

                    profiler = cProfile.Profile()
                    profiler.enable()
                started = time.monotonic()
                result = train_step(model, params, optimizer, train, prefixes, teacher,
                                    start, step, config, order=order, diagnostics=step == 1,
                                    moe_backend="reference" if args.backend == "reference" else "optimized",
                                    trace=trace)
                trace.synchronize()
                row = {**result, "seconds": time.monotonic() - started, "phases": trace.seconds}
                if args.backend in ("prepared_qat", "checked_qat", "activation_qat", "optimized"):
                    from twinquant.training.kernels.effective_preparation_graph import statistics

                    row["effective_preparation_graph"] = statistics()
                if profiler is not None:
                    profiler.disable()
                    profiler.dump_stats(str(args.output.with_suffix(f".window{start}.prof")))
                window["steps"].append(row)
                atomic_json(args.output, report)
                print(json.dumps({"window": start, **row}), flush=True)
                if args.save_first and step == 1:
                    save_states(model, args, f"_window_{start}_first")
            save_states(model, args, f"_window_{start}")
            if args.validation_blocks:
                # This diagnostic samples full validation work without changing
                # the production schedule or its complete selection coverage.
                window["validation"] = []
                window["training_probe"] = []
                for label, blocks in (("validation", valid), ("training_probe", train)):
                    for index, block in enumerate(blocks[:args.validation_blocks]):
                        check_deadline()
                        prefix = capture_prefix(model, block, start)
                        trace = StepTrace(("cuda:0", "cuda:1"))
                        with trace.measure(label):
                            value = measure(model, [block], lambda: False, prefixes=[prefix],
                                            start=start, config=config,
                                            teacher=[teacher.target(block, index, model.lm_head.weight.device)]
                                            if label == "training_probe" else None)
                        window[label].append({"seconds": trace.seconds[label], "metrics": value})
                        atomic_json(args.output, report)
            if args.measure_prefix and start + config.window_size < len(model.model.layers):
                from twinquant.training.stages.qat import advance_prefix

                for parameter in params.values():
                    parameter.requires_grad_(False)
                cached = [(index, prefix) for index, prefix in enumerate(prefixes) if prefix is not None][:4]
                if len(cached) != 4:
                    raise ValueError("Incremental prefix timing requires four cached training blocks")
                timing = {"scope": "incremental_prefix", "start": start,
                          "end": start + config.window_size, "blocks_total": len(train) + len(valid),
                          "block_length": len(train[0]["input_ids"]), "samples": []}
                window["incremental_prefix"] = timing
                for index, prefix in cached:
                    check_deadline()
                    trace = StepTrace(("cuda:0", "cuda:1"))
                    with trace.measure("prefix"):
                        advanced = advance_prefix(model, prefix, start, start + config.window_size)
                    timing["samples"].append({"seconds": trace.seconds["prefix"], "block_index": index})
                    del advanced
                    atomic_json(args.output, report)
        clear_training_caches(model)
        del prefixes, optimizer, params
    report.update(wall_seconds=time.monotonic() - began, status="complete",
                  peak_allocated_bytes=[torch.cuda.max_memory_allocated(i) for i in range(2)])
    report.pop("progress", None)
    atomic_json(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rotation", "qat"), required=True)
    parser.add_argument("--backend", choices=("reference", "optimized", "rotation", "grouped", "cache",
                                             "fused", "fused_grouped", "graph", "fused_graph", "preparation", "prepared_grouped",
                                             "prepared_qat", "checked_qat", "prepared_optimizer",
                                             "activation_qat", "activation_rotation"), default="reference")
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--windows", type=int, nargs="+", default=[0, 24, 44])
    parser.add_argument("--validation-blocks", type=int, default=0)
    parser.add_argument("--measure-prefix", action="store_true",
                        help="Time the unchanged four-layer incremental prefix work")
    parser.add_argument("--save-first", action="store_true")
    parser.add_argument("--profile-first", action="store_true")
    parser.add_argument("--reference", type=Path, help="Completed reference report for automatic state gates")
    parser.add_argument("--reference-first", type=Path, help="Optional separately saved first rotation state")
    parser.add_argument("--reference-initial", type=Path, help="Explicit initial state for an older reference report")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("steps must be positive")
    if args.measure_prefix and (args.mode != "qat" or args.steps < 2):
        parser.error("Incremental prefix timing requires at least two QAT updates")
    if args.mode == "qat" and args.backend in ("preparation", "prepared_grouped", "prepared_optimizer", "activation_rotation"):
        parser.error("The native preparation graph candidate applies only to rotation")
    if args.mode != "qat" and args.backend in ("prepared_qat", "checked_qat", "activation_qat"):
        parser.error("The effective preparation graph candidate applies only to QAT")
    if args.reference is not None:
        previous = read(args.reference)
        if previous.get("status") != "complete" or previous.get("mode") != args.mode:
            parser.error("Automatic comparison requires a completed report in the same mode")
        if Path(previous["source_run"]).resolve() != args.source_run.resolve():
            parser.error("The candidate and reference must use the same diagnostic source")
        counts = ({row["start"]: len(row["steps"]) for row in previous["windows"]}
                  if args.mode == "qat" else {0: len(previous["steps"])})
        if any(counts.get(start) != args.steps for start in (args.windows if args.mode == "qat" else [0])):
            parser.error("The reference must cover the same number of updates in each requested window")
        expected = [args.reference_initial or args.reference.with_name(args.reference.stem + "_initial.pt")]
        if args.mode == "rotation":
            expected.extend((args.reference.with_suffix(".pt"),
                             args.reference_first or args.reference.with_name(args.reference.stem + "_first.pt")))
        else:
            expected.extend(args.reference.with_name(args.reference.stem + suffix + ".pt")
                            for start in args.windows for suffix in (f"_window_{start}", f"_window_{start}_first"))
        if any(not path.is_file() for path in expected):
            parser.error("A required reference state is missing; check --reference-initial/--reference-first")
        args.save_first = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    report = {"scope": "full_loss_diagnostic", "mode": args.mode, "backend": args.backend,
              "source_run": str(args.source_run), "source_sha256": source_digest(),
              "profile_first": args.profile_first,
              "whole_pipeline_speedup": None, "status": "running"}
    write_primary_report(args.output, report)
    try:
        globals()[args.mode](args, report, time.monotonic())
    except BaseException as error:
        report.update(status="failed", failure=f"{type(error).__name__}: {error}")
        write_primary_report(args.output, report)
        raise


if __name__ == "__main__":
    main()
