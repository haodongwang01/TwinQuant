"""RTN rotation warmup, fresh distributed updates and single-GPU resume."""

from __future__ import annotations
from twinquant.training.artifacts.prepared import load_prepared
import gc
import json
import math
import time
import torch
import torch.distributed as dist
from torch.nn import functional as F
from twinquant.adapters import ModelLayout
from twinquant.training.modeling import (
    iter_linears,
    qdq_context,
    attach_branch_references,
    checkpoint_contexts,
)
from twinquant.training.stages.data import TeacherRecords, capture_forward, anchor_index
from twinquant.artifacts.io import atomic_json, load
from twinquant.training.stages.rotation.distributed import (
    world_size,
    rank,
    barrier,
    configure_trainables,
    shard_model,
    build_optimizers,
    synchronize_and_clip,
)
from twinquant.training.stages.rotation.checkpoint import save_checkpoint, load_checkpoint


def rank_zero_value(value):
    """Broadcast selection decisions so every rank follows the same branch."""
    values = [value if rank() == 0 else None]
    if world_size() > 1:
        dist.broadcast_object_list(values, src=0)
    return values[0]


@torch.no_grad()
def clamp_trainable_scales(model):
    from torch.distributed.tensor import DTensor

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
        if name.endswith(".log_delta"):
            local.clamp_(-math.log(4), math.log(4))
        elif name.endswith(".log_scale"):
            master = model.get_submodule(name.rsplit(".", 1)[0])
            initial = master.initial_scale
            if isinstance(parameter, DTensor):
                if len(parameter.placements) != 1 or not parameter.placements[0].is_shard(0):
                    raise ValueError("Scale clamp expects one-dimensional FSDP row sharding")
                initial = initial.chunk(world_size(), dim=0)[rank()]
            local.copy_(
                torch.maximum((initial * 0.5).log(), torch.minimum(local, (initial * 2).log()))
            )


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def initialize_scales(model, device):
    model.R1.to(device)
    for i, layer in enumerate(model.model.layers):
        layer.to(device)
        for _, module in iter_linears(layer):
            module.initialize_scales()
        layer.cpu()
        print(f"Packed scales: layer {i + 1}/{len(model.model.layers)}", flush=True)
    model.R1.cpu()


def anchor_loss(
    model, block, record, device, anchors, *, branch_weight=0.0, statistics=None, options=None
):
    length = options.rotation_length if options else None
    temperature = options.rotation_temperature if options else 2.0
    if record.get("temperature", temperature) != temperature:
        raise ValueError("Rotation teacher temperature mismatch")
    ids = torch.tensor([block["input_ids"][:length]], device=device)
    labels = torch.tensor([block.get("labels", block["input_ids"])[:length]], device=device)[:, 1:]
    logits, captured = capture_forward(model, ids, anchors)
    student = logits[:, :-1].float()
    ce = F.cross_entropy(student.reshape(-1, student.shape[-1]), labels.reshape(-1))
    logp = F.log_softmax(student / temperature, dim=-1)
    target = record["logp"][:, :labels.shape[1]].to(device)
    selected = logp.gather(-1, record["indices"][:, :labels.shape[1]].to(device))
    mass = (1 - target.exp().sum(-1)).clamp_min(1e-12)
    other = (1 - selected.exp().sum(-1)).clamp_min(1e-12)
    kl = (target.exp() * (target - selected)).sum(-1) + mass * (mass.log() - other.log())
    kl = kl[labels != -100].mean() * temperature**2
    nmse = []
    for index in anchors:
        reference = record["blocks"][index][:, :ids.shape[1]].to(device).float()
        aligned = captured[index].float() @ model.R1.weight.float().T
        nmse.append(
            (aligned - reference).square().mean() / reference.square().mean().clamp_min(1e-12)
        )
    factors = [m.factor_loss for _, m in iter_linears(model) if m.factor_loss is not None]
    factor_loss = torch.stack(factors).mean() if factors else ce.new_zeros(())
    weights = (
        (
            options.rotation_ce_weight,
            options.rotation_kd_weight,
            options.rotation_hidden_weight,
            options.rotation_factor_weight,
        )
        if options
        else (0.5, 1.0, 0.5, 0.1)
    )
    base = (
        weights[0] * ce
        + weights[1] * kl
        + weights[2] * torch.stack(nmse).mean()
        + weights[3] * factor_loss
    )
    branch = base.new_zeros(())
    if branch_weight:
        values = [m.branch_loss for _, m in iter_linears(model) if m.branch_loss is not None]
        if not values:
            raise RuntimeError("Branch reconstruction requested without collected branch losses")
        branch = torch.stack(values).mean()
    if statistics is not None:
        statistics.update(
            base=float(base.detach()),
            branch=float(branch.detach()),
            ce=float(ce.detach()),
            teacher_kl=float(kl.detach()),
            hidden_nmse=float(torch.stack(nmse).mean().detach()),
            factor_loss=float(factor_loss.detach()),
        )
    return base + branch_weight * branch if branch_weight else base


class RotationRunner:

    def __init__(self, config, recipe, interval, device, digest):
        self.config, self.recipe, self.interval = (config, recipe, interval)
        self.device, self.digest, self.root = (device, digest, config.output_root)
        from twinquant.training.artifacts.resume import require_single_device, validate_run_resume

        if config.rotation_checkpoint:
            validate_run_resume(self.root, config.gpus)
            meta = json.loads((config.rotation_checkpoint / "metadata.json").read_text())
            require_single_device(meta.get("training_devices", meta["world_size"]))
        if self.root.joinpath("run_state.json").exists():
            validate_run_resume(self.root, config.gpus)
            require_single_device(world_size(), len(config.gpus.split(",")) if config.gpus else 1)
        self.data = load(self.root / "prepared/data.pt")
        teacher_root = self.root / "prepared/teacher"
        self.records = TeacherRecords(
            teacher_root / "anchors", len(self.data["splits"].train.blocks)
        )

        self.state_path = self.root / "run_state.json"
        self.state = (
            json.loads(self.state_path.read_text())
            if self.state_path.exists()
            else {"fingerprint": digest}
        )
        if self.state["fingerprint"] != digest:
            raise ValueError("Run state fingerprint mismatch")
        self.model = None

    def save_state(self):
        if rank() == 0:
            atomic_json(self.state_path, self.state)
        barrier()

    def rebuild(self, source, stage="frozen"):
        self.model = None
        clear_memory()
        model = load_prepared(self.root / "prepared", 8, group_size=self.config.group_size)
        if self.config.moe_backend == "optimized":
            from twinquant.training.moe.backend import install

            install(model)
        if self.config.options.rotation_branch_weight and stage != "frozen":
            attach_branch_references(model)
        rates = configure_trainables(model, stage, rotation_options=self.config.options)
        self.model = shard_model(model, self.device)
        if source:
            load_checkpoint(source, self.model, fingerprint=self.digest)
        self.model.eval()
        return rates

    def stage(self, steps, *, stop_requested=None):
        """Run rotation warmup; retry nonfinite updates once at half learning rate."""
        resume = self.config.rotation_checkpoint
        resume_meta = json.loads((resume / "metadata.json").read_text()) if resume else None
        for attempt, multiplier in enumerate((1.0, 0.5)):
            if (
                resume_meta
                and resume_meta["stage_name"] == "rotate"
                and (attempt < resume_meta["attempt"])
            ):
                continue
            rates = self.rebuild(None, "rotate")
            optimizers = build_optimizers(self.model, rates, multiplier)
            start_step = 0
            if (
                resume_meta
                and resume_meta["stage_name"] == "rotate"
                and (resume_meta["attempt"] == attempt)
            ):
                load_checkpoint(
                    resume,
                    self.model,
                    fingerprint=self.digest,
                    optimizers=optimizers,
                    restore_rng=True,
                )
                start_step = resume_meta["stage_step"]
            checkpoint_options = {"use_reentrant": False}
            if self.config.options.rotation_branch_weight or (
                self.model.config.model_type == "qwen3_moe"
                and self.config.options.rotation_factor_weight
            ):
                checkpoint_options["context_fn"] = lambda: checkpoint_contexts(self.model)
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=checkpoint_options
            )
            self.model.train()
            anchors = ModelLayout.from_config(self.model.config).anchors
            checkpoint_root = self.root / "checkpoints" / "rotate" / f"attempt_{attempt}"
            checkpoint = checkpoint_root / f"step_{steps:06d}"
            meta = {
                "fingerprint": self.digest,
                "stage_name": "rotate",
                "stage": "rotate",
                "attempt": attempt,
                "decision_lambda": 0,
                "layer": None,
                "source": None,
                "trained_layers": [],
                "completed_before": 0,
            }
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            started = time.monotonic()
            previous_seconds = resume_meta.get("training_seconds", 0.0) if start_step else 0.0
            actual_step, stopped = (start_step, False)

            def commit_progress():
                nonlocal checkpoint
                options = self.config.options
                accumulation = options.rotation_accumulation if options else 2
                meta.update(
                    stage_step=actual_step,
                    completed_step=actual_step,
                    sample_cursor=accumulation * (actual_step),
                    training_seconds=previous_seconds + time.monotonic() - started,
                )
                checkpoint = checkpoint_root / f"step_{actual_step:06d}"
                save_checkpoint(checkpoint, self.model, optimizers, meta)
                if world_size() == 1:
                    atomic_json(self.root / "latest.json", {"checkpoint": str(checkpoint), **meta})

            try:
                for step in range(start_step, steps):
                    if stop_requested and rank_zero_value(bool(stop_requested())):
                        stopped = True
                        break
                    for optimizer in optimizers:
                        optimizer.zero_grad(set_to_none=True)
                    losses, components = [], []
                    options = self.config.options
                    accumulation = options.rotation_accumulation if options else 2
                    for micro in range(accumulation // world_size()):
                        global_index = accumulation * (step) + micro * world_size() + rank()
                        index = anchor_index(global_index, self.recipe)
                        statistics = {}
                        with qdq_context(
                            self.model,
                            factors=True,
                            branches=bool(self.config.options.rotation_branch_weight),
                            branch_tokens=self.config.options.rotation_branch_tokens,
                        ):
                            loss = anchor_loss(
                                self.model,
                                self.data["splits"].train.blocks[index],
                                self.records[index],
                                self.device,
                                anchors,
                                branch_weight=self.config.options.rotation_branch_weight,
                                statistics=statistics,
                                options=options,
                            )
                            loss.backward()
                        losses.append(float(loss.detach()))
                        components.append((statistics["base"], statistics["branch"]))
                    gradient_statistics = {}
                    norm = synchronize_and_clip(
                        self.model,
                        self.recipe.max_grad_norm,
                        accumulation // world_size(),
                        mode="legacy",
                        statistics=gradient_statistics,
                    )
                    observe = step == 0 or (step + 1) % self.interval == 0 or step + 1 == steps
                    before = None
                    if observe and rank() == 0:
                        from twinquant.training.stages.telemetry import rank_update_snapshot

                        before = rank_update_snapshot(self.model)
                    for optimizer in optimizers:
                        optimizer.step()
                    clamp_trainable_scales(self.model)
                    diagnostic_error = None
                    if before is not None:
                        from twinquant.training.stages.telemetry import rank_update_report

                        try:
                            diagnostic = rank_update_report(self.model, before)
                            diagnostic.update(
                                stage="rotate",
                                attempt=attempt,
                                step=step + 1,
                                global_gradient_norm=norm,
                                clip_coefficient=min(
                                    1.0, self.recipe.max_grad_norm / max(norm, 1e-12)
                                ),
                            )
                            atomic_json(
                                self.root
                                / "diagnostics"
                                / "rotate"
                                / f"attempt_{attempt}_step_{step + 1:06d}.json",
                                diagnostic,
                            )
                        except (FloatingPointError, RuntimeError, ValueError, OSError) as error:
                            diagnostic_error = str(error)
                    if observe:
                        diagnostic_error = rank_zero_value(diagnostic_error)
                        if diagnostic_error:
                            raise FloatingPointError(f"Rank diagnostic failed: {diagnostic_error}")
                    mean_loss = torch.tensor(sum(losses) / len(losses), device=self.device)
                    if world_size() > 1:
                        dist.all_reduce(mean_loss)
                        mean_loss.div_(world_size())
                    component_means = torch.tensor(components, device=self.device).mean(0)
                    if world_size() > 1:
                        dist.all_reduce(component_means)
                        component_means.div_(world_size())
                    if rank() == 0:
                        print(
                            f"rotate attempt={attempt} step={step + 1}/{steps} anchor={float(mean_loss):.6g} base={float(component_means[0]):.6g} branch={float(component_means[1]):.6g} grad={norm:.6g}",
                            flush=True,
                        )
                    actual_step = step + 1
                    if actual_step % self.interval == 0 or actual_step == steps:
                        commit_progress()
                if stopped:
                    commit_progress()
                elif start_step == steps:
                    checkpoint = resume
                elapsed = previous_seconds + time.monotonic() - started
                peak = torch.tensor(
                    (
                        torch.cuda.max_memory_allocated(self.device)
                        if self.device.type == "cuda"
                        else 0
                    ),
                    device=self.device,
                )
                peaks = [torch.zeros_like(peak) for _ in range(world_size())]
                if world_size() > 1:
                    dist.all_gather(peaks, peak)
                else:
                    peaks[0] = peak
                passed = rank_zero_value(not stopped)
                record = {
                    "checkpoint": str(checkpoint),
                    "decision_lambda": 0,
                    "completed_step": actual_step,
                    "stage_step": actual_step,
                    "status": "stopped" if stopped else "complete",
                    "attempt": attempt,
                    "passed": passed,
                    "trained_layers": [],
                    "training_peak_allocated_bytes": [int(p) for p in peaks],
                    "training_seconds": elapsed,
                    "anchor_length": self.recipe.block_size,
                }
            except FloatingPointError as error:
                record = {
                    "passed": False,
                    "reason": str(error),
                    "attempt": attempt,
                    "decision_lambda": 0,
                }
            optimizers = None
            if record["passed"] or stopped:
                return record
            if rank() == 0:
                print(f"rotate: nonfinite update rejected attempt {attempt}", flush=True)
        return record

    def rotate(self, *, stop_requested=None):
        if "rotated" in self.state:
            return
        steps = 1 if self.config.phase == "smoke" else self.config.options.rotation_steps
        if steps:
            record = self.stage(steps, stop_requested=stop_requested)
            if record.get("status") == "stopped":
                raise InterruptedError("Rotation interrupted after saving its checkpoint")
            if not record["passed"]:
                raise RuntimeError("Rotation warmup failed both finite-gradient attempts")
            source = record["checkpoint"]
            self.state["rotation_record"] = record
        else:
            self.rebuild(None)
            source = self.root / "checkpoints/rotation_identity"
            save_checkpoint(
                source,
                self.model,
                [],
                {
                    "fingerprint": self.digest,
                    "trained_layers": [],
                    "stage_name": "rotation_identity",
                },
            )
        self.model = None
        clear_memory()
        model = load_prepared(self.root / "prepared", 8, group_size=self.config.group_size)
        load_checkpoint(source, model, fingerprint=self.digest)
        rotated = self.root / "checkpoints/rotated"
        save_checkpoint(
            rotated,
            model,
            [],
            {
                "fingerprint": self.digest,
                "trained_layers": [],
                "stage_name": "rotated",
                "stage_step": steps,
                "completed_step": steps,
            },
        )
        del model
        clear_memory()
        self.state["rotated"] = str(rotated)
        self.state["rotation_steps"] = steps
        self.save_state()
