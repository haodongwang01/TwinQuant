"""MoE layer-parallel GPTQ calibration."""

from concurrent.futures import ThreadPoolExecutor
import copy
import weakref

import torch

from twinquant.training.moe.calibrate import worker_devices

@torch.no_grad()
def calibrate_moe_layer(layer, samples, device, *, layer_index, folding_checks, **options):
    from twinquant.training.stages.gptq.calibrate import GROUPS, _check_stop, _move, calibrate_layer
    from twinquant.training.modeling import iter_linears, training_cache

    stop = options.get("stop_requested")
    checks = folding_checks if folding_checks is not None else []
    layer.mlp.gate.fold()

    class StopForward(Exception):
        pass

    def stop_attention(_module, _args):
        raise StopForward

    def attention_forward(*args, **kwargs):
        try:
            layer(*args, **kwargs)
        except StopForward:
            pass

    handle = layer.post_attention_layernorm.register_forward_pre_hook(stop_attention)
    try:
        records = calibrate_layer(
            layer, samples, device, groups=GROUPS[:2], forward=attention_forward,
            layer_index=layer_index, folding_checks=checks, **options,
        )
    finally:
        handle.remove()

    routed = [[] for _ in layer.mlp.experts]

    def capture(_module, args):
        hidden = args[0]
        _, _, indices = layer.mlp.gate(hidden)
        hidden = hidden.detach().reshape(-1, hidden.shape[-1]).cpu()
        indices = indices.detach().cpu()
        for expert_id, blocks in enumerate(routed):
            _, tokens = torch.where(indices.T == expert_id)
            blocks.append(((hidden[tokens].contiguous(),), {}))
        raise StopForward

    handle = layer.mlp.register_forward_pre_hook(capture)
    try:
        with training_cache(layer, dense=True):
            for args, kwargs in samples:
                _check_stop(stop)
                try:
                    layer(*_move(args, device), **_move(kwargs, device))
                except StopForward:
                    pass
    finally:
        handle.remove()

    devices = worker_devices(device)
    exemplar = layer.mlp.experts[0].gate_proj
    r1, _ = exemplar.rotations()
    smooth = exemplar._smooth_ref()
    owners = {
        d: (copy.deepcopy(r1).to(d), copy.deepcopy(smooth).to(d))
        for d in devices
    }

    @torch.no_grad()
    def calibrate(expert_id, target):
        expert = layer.mlp.experts[expert_id]
        old_refs = [(m, m._r1_ref, m._smooth_ref) for _, m in iter_linears(expert)]
        local_checks = []
        try:
            expert.to(target)
            for module, _, _ in old_refs:
                object.__setattr__(module, "_r1_ref", weakref.ref(owners[target][0]))
                object.__setattr__(module, "_smooth_ref", weakref.ref(owners[target][1]) if module._smooth_ref else None)
            local_options = {k: v for k, v in options.items() if k != "references"}
            local_options["fused_columns"] = target.type == "cuda" and torch.cuda.get_device_capability(target) == (9, 0)
            references = options.get("references") or {}
            prefix = f"mlp.experts.{expert_id}."
            local_options["references"] = {
                name.removeprefix(prefix): type(reference)(
                    reference.a.to(target), reference.b.to(target), reference.e.to(target)
                )
                for name, reference in references.items() if name.startswith(prefix)
            }
            result = calibrate_layer(
                expert, routed[expert_id], target,
                groups=(("gate_proj", "up_proj"), ("down_proj",)),
                layer_index=layer_index, name_prefix=f"mlp.experts.{expert_id}.",
                folding_checks=local_checks, **local_options,
            )
            return result, local_checks
        finally:
            expert.cpu()
            for module, original_r1, original_smooth in old_refs:
                object.__setattr__(module, "_r1_ref", original_r1)
                object.__setattr__(module, "_smooth_ref", original_smooth)

    for expert in layer.mlp.experts:
        expert.cpu()
    pools = [ThreadPoolExecutor(max_workers=1) for _ in devices]
    try:
        jobs = [pools[i % len(pools)].submit(calibrate, i, devices[i % len(devices)])
                for i in range(len(layer.mlp.experts))]
        for index, job in enumerate(jobs):
            local_records, local_checks = job.result()
            records.extend(local_records)
            checks.extend(local_checks)
            routed[index].clear()
            if (index + 1) % 8 == 0 or index + 1 == len(jobs):
                print(f"GPTQ experts: layer {layer_index + 1}, {index + 1}/{len(jobs)}", flush=True)
    finally:
        for pool in pools:
            pool.shutdown(wait=True)
        layer.to(device)
    return records
