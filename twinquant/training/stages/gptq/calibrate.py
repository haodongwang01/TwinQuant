"""Layer-sequential GPTQ initialization for native Qwen low-rank projections."""

import hashlib
import time
import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_map
from twinquant.training.quantization.gptq import GPTQ
from twinquant.training.modeling import iter_linears, training_cache

GROUPS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)


def _check_stop(stop_requested):
    if stop_requested and stop_requested():
        raise InterruptedError("GPTQ calibration stopped before completion")


def _move(value, device):
    return tree_map(lambda item: item.to(device) if torch.is_tensor(item) else item, value)


@torch.no_grad()
def _install(module, part, result):
    parameter = {"rtl2": module.L2, "l1r": module.L1, "e": module.weight}[part]
    parameter.copy_(result.master)
    master = module._v12_weight_scale_masters[part]
    master.initial_scale.copy_(result.scales.float())
    master.log_scale.copy_(result.scales.float().log())
    torch.testing.assert_close(master(parameter), result.weight, rtol=0, atol=0)


@torch.no_grad()
def calibrate_layer(
    layer,
    samples,
    device,
    *,
    damp=0.01,
    block_size=128,
    stop_requested=None,
    references=None,
    rank_training=None,
    layer_index=0,
    folding_checks=None,
    groups=GROUPS,
    forward=None,
    name_prefix="",
    fused_columns=False,
    clip_grid=0,
):
    """Samples contain native decoder arguments, including masks and RoPE."""
    records = []
    references = references if references is not None else {}
    for roles in groups:
        modules = {
            name: layer.get_submodule(name)
            for name in roles
            if layer.get_submodule(name).packed_weight_bits < 16
        }
        if rank_training is not None:
            from twinquant.training.stages.gptq.rank_training import native_reference, train_projection
            from twinquant.training.stages.gptq.reconstruction import fold_projection

            references.update(
                {
                    name: native_reference(module)
                    for name, module in modules.items()
                    if module.packed_weight_bits == 4
                }
            )
        for part in ("input", "hidden"):
            _check_stop(stop_requested)
            collectors = {
                name: GPTQ(
                    module.in_features if part == "input" else module.rank,
                    device,
                    damp=damp,
                    block_size=block_size,
                    fused_columns=fused_columns,
                )
                for name, module in modules.items()
            }
            if not collectors:
                continue
            from twinquant.training.stages.gptq.reconstruction import OutputReconstruction

            fits = {
                name: OutputReconstruction(
                    references[name],
                    prior_a=modules[name].L1 if rank_training is not None else None,
                )
                for name in modules
                if part == "hidden" and references and (name in references)
            }
            training_inputs = {name: [] for name in modules}
            handles = []
            for name, module in modules.items():

                def capture(module, args, name=name):
                    x = args[0]
                    scale = module._smooth_ref()() if module._smooth_ref else None
                    if scale is not None:
                        x = (x.float() / scale).to(x.dtype)
                    scaled = x
                    if (
                        rank_training is not None
                        and part == "input"
                        and (module.packed_weight_bits == 4)
                    ):
                        training_inputs[name].append(
                            scaled.detach().reshape(-1, scaled.shape[-1]).clone()
                        )
                    x = module.activation_qdq(x, module.train_act_groupsize)
                    xq = x
                    if not x.numel():
                        return
                    if part == "hidden":
                        _, b = module.factors(scale)
                        b = module.quantize(b, "rtl2")
                        x = F.linear(x, b.to(x.dtype)).half()
                        x = module.activation_qdq(x, module.train_hidden_groupsize)
                    collectors[name].add_batch(x)
                    if name in fits:
                        reference_output = fits[name].reference.output(scaled)
                        residual = torch.cat(
                            [
                                F.linear(
                                    xq,
                                    module.residual_quantized(
                                        i,
                                        min(i + module.residual_chunk_rows, module.out_features),
                                        scale,
                                    ).to(xq.dtype),
                                )
                                for i in range(0, module.out_features, module.residual_chunk_rows)
                            ],
                            dim=-1,
                        )
                        fits[name].add_batch(
                            x,
                            reference_output - residual.float(),
                            reference_output,
                            residual=residual,
                            output_dtype=xq.dtype,
                        )

                handles.append(module.register_forward_pre_hook(capture))
            try:
                with training_cache(
                    layer, dense=rank_training is not None
                ):
                    for args, kwargs in samples:
                        _check_stop(stop_requested)
                        (forward or layer)(*_move(args, device), **_move(kwargs, device))
            finally:
                for handle in handles:
                    handle.remove()
            for name, module in modules.items():
                collector = collectors.pop(name)
                learned = residual_result = None
                if rank_training is not None and part == "input":
                    qualified = module.packed_weight_bits == 4
                    if qualified and collector.tokens:
                        residual_result = collector.quantize(
                            references[name].e,
                            bits=4,
                            group_size=module.packed_residual_group_size,
                            clip_grid=clip_grid,
                        )
                        blocks = training_inputs.pop(name)
                        fitting = sum(x.shape[0] for x in blocks[:rank_training.train_blocks])
                        validation = sum(x.shape[0] for x in blocks[rank_training.train_blocks:])
                        learned = (
                            train_projection(
                                module, blocks, references[name], residual_result.weight,
                                rank_training, name=f"model.layers.{layer_index}.{name_prefix}{name}",
                                stop_requested=stop_requested,
                                use_graph=(getattr(module, "_moe_local_graph", False)
                                           and module.weight.is_cuda),
                            ) if fitting and validation else
                            {"status": "skipped", "reason": "missing_fit_or_validation_tokens",
                             "fit_tokens": fitting, "validation_tokens": validation}
                        )
                    _, check = fold_projection(module, f"model.layers.{layer_index}.{name_prefix}{name}")
                    if folding_checks is not None:
                        folding_checks.append({"layer": layer_index, **check})
                for target in ("rtl2", "e") if part == "input" else ("l1r",):
                    _check_stop(stop_requested)
                    if not collector.tokens:
                        records.append({"projection": name_prefix + name, "part": target,
                                        "bits": module.packed_weight_bits, "tokens": 0,
                                        "fallback": "rtn_unobserved_expert"})
                        continue
                    weight = {"rtl2": module.L2, "l1r": module.L1, "e": module.weight}[target]
                    reconstruction = None
                    old_weight = module.quantize(weight, target)
                    old_scales = module._v12_weight_scale_masters[target].exported_scales().float()
                    if target == "l1r" and name in fits:
                        fitted, reconstruction = fits[name].solve()
                        reconstruction["actual_probe_nmse_before"] = fits[name].actual_probe_error(
                            old_weight
                        )
                        weight = fitted
                    result = (
                        residual_result
                        if target == "e" and residual_result is not None
                        else collector.quantize(
                            weight,
                            bits=module.packed_weight_bits,
                            group_size=(
                                module.packed_residual_group_size
                                if target == "e"
                                else module.packed_lowrank_group_size
                            ),
                            clip_grid=clip_grid if module.packed_weight_bits == 4 else 0,
                        )
                    )
                    old_codes = (
                        old_weight
                        / old_scales.repeat_interleave(module.packed_residual_group_size if target == "e" else module.packed_lowrank_group_size, dim=1)[:, : old_weight.shape[1]]
                    ).round()
                    new_codes = (
                        result.weight
                        / result.scales.float().repeat_interleave(module.packed_residual_group_size if target == "e" else module.packed_lowrank_group_size, dim=1)[
                            :, : old_weight.shape[1]
                        ]
                    ).round()
                    code_changed = float((old_codes != new_codes).float().mean())
                    if reconstruction is not None:
                        reconstruction["fp32_accumulation_nmse_quantized"] = fits[name].error(
                            result.weight
                        )
                        reconstruction["actual_probe_nmse_after"] = fits[name].actual_probe_error(
                            result.weight
                        )
                    _install(module, target, result)
                    records.append(
                        {
                            "projection": name_prefix + name,
                            "part": target,
                            "bits": module.packed_weight_bits,
                            "tokens": collector.tokens,
                            "gptq_error": result.error,
                            "dead_columns": result.dead_columns,
                            "inverse_factorization": collector.factorization,
                            **({"column_backend": "cuda_ordered"} if fused_columns and torch.device(device).type == "cuda" else {}),
                            "code_changed_fraction": code_changed,
                            **(
                                {"reconstruction": reconstruction}
                                if reconstruction is not None
                                else {}
                            ),
                            **(
                                {"rank_training": learned}
                                if learned is not None and target == "rtl2"
                                else {}
                            ),
                        }
                    )
                    del result, old_weight, old_scales, old_codes, new_codes
                del collector
    return records


@torch.no_grad()
def initialize_gptq(
    model,
    blocks,
    device,
    *,
    damp=0.01,
    block_size=128,
    stop_requested=None,
    on_layer=None,
    effective=False,
    rank_mix=False,
    output_refit=False,
    rank_training=None,
    clip_grid=0,
    pre_gptq_smooth=False,
    smooth_alpha=0.5,
):
    """Initialize before rotation/QAT; retain native prepared checkpoint layout."""
    if rank_training is not None and (not effective or rank_mix or (not output_refit)):
        raise ValueError(
            "Rank training requires effective output-refit calibration without fixed rank mixing"
        )
    if not blocks:
        raise ValueError("GPTQ requires at least one calibration block")
    from twinquant.adapters import resolve_adapter

    resolve_adapter(model.config).validate_attention(model.config)
    if (rank_mix or output_refit) and (not effective):
        raise ValueError("Rank mixing and output reconstruction require effective coordinates")
    if any(
        (getattr(m, "weight_coordinates", "native") != "native" for _, m in iter_linears(model))
    ):
        raise ValueError("Recalibration must start from native original floating weights")
    if any(
        (
            not getattr(m, "use_learned_scales", True) or m._force_identity_qdq
            for _, m in iter_linears(model)
        )
    ):
        raise ValueError("GPTQ preparation requires the packed QDQ path")
    if effective and any((p.requires_grad for p in model.parameters())):
        raise ValueError("Effective calibration requires frozen transforms and weights")
    if not effective:
        if not torch.equal(
            model.R1.weight, torch.eye(model.R1.weight.shape[0], device=model.R1.weight.device)
        ):
            raise ValueError("GPTQ preparation requires identity R1")
        for layer in model.model.layers:
            r2 = layer.self_attn.R2.weight
            if not torch.equal(r2, torch.eye(r2.shape[0], device=r2.device)):
                raise ValueError("GPTQ preparation requires identity R2")
            if torch.count_nonzero(layer.smooth_attn.log_delta) or torch.count_nonzero(
                layer.smooth_mlp.log_delta
            ):
                raise ValueError("GPTQ preparation requires identity SmoothScale")
        for _, module in iter_linears(model):
            r = module.R
            if (
                torch.count_nonzero(r.A)
                or torch.count_nonzero(r.log_alpha)
                or (not torch.equal(r.Q, torch.eye(r.k, device=r.Q.device)))
            ):
                raise ValueError("GPTQ preparation requires identity rank rotations")
    _check_stop(stop_requested)
    started = time.monotonic()
    previous_training, previous_tf32 = (model.training, torch.backends.cuda.matmul.allow_tf32)
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    samples = []
    records = []
    folding_checks = []

    class CapturedInput(Exception):
        pass

    def capture(module, args, kwargs):
        samples.append((_move(args, "cpu"), _move(kwargs, "cpu")))
        raise CapturedInput

    handle = None
    try:
        model.R1.to(device)
        model.model.embed_tokens.to(device)
        model.model.rotary_emb.to(device)
        handle = model.model.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
        for block in blocks:
            _check_stop(stop_requested)
            ids = torch.tensor([block["input_ids"]], device=device)
            try:
                model.model(input_ids=ids, use_cache=False)
            except CapturedInput:
                pass
        handle.remove()
        handle = None
        model.model.embed_tokens.cpu()
        model.model.rotary_emb.cpu()
        if pre_gptq_smooth and effective and model.config.model_type != "qwen3_moe":
            from twinquant.training.stages.gptq.smooth import enable_o_input_scale

            enable_o_input_scale(model)
        for index, layer in enumerate(model.model.layers):
            _check_stop(stop_requested)
            layer.to(device)
            if pre_gptq_smooth and effective and model.config.model_type != "qwen3_moe":
                from twinquant.training.stages.gptq.smooth import calibrate_layer_smooth

                calibrate_layer_smooth(layer, samples, device, alpha=smooth_alpha)
            references = None
            if effective and rank_training is None:
                from twinquant.training.stages.gptq.reconstruction import fold_layer

                references, checks = fold_layer(layer, index, mix=rank_mix, references=output_refit)
                folding_checks.extend(({"layer": index, **check} for check in checks))
            calibration = calibrate_layer
            if model.config.model_type == "qwen3_moe":
                from twinquant.training.stages.gptq.moe import calibrate_moe_layer

                calibration = calibrate_moe_layer
            records.extend(
                (
                    {"layer": index, **record}
                    for record in calibration(
                        layer,
                        samples,
                        device,
                        damp=damp,
                        block_size=block_size,
                        stop_requested=stop_requested,
                        references=references,
                        rank_training=rank_training,
                        layer_index=index,
                        folding_checks=folding_checks,
                        **({"clip_grid": clip_grid} if calibration is calibrate_layer else {}),
                    )
                )
            )
            del references
            following = []
            with training_cache(layer):
                for args, kwargs in samples:
                    _check_stop(stop_requested)
                    output = layer(*_move(args, device), **_move(kwargs, device))
                    hidden = output[0] if isinstance(output, tuple) else output
                    following.append(((hidden.cpu(),), kwargs))
            samples = following
            layer.cpu()
            elapsed = time.monotonic() - started
            print(
                f"GPTQ initialization: layer {index + 1}/{len(model.model.layers)} elapsed={elapsed:.1f}s",
                flush=True,
            )
            if on_layer:
                on_layer(index + 1, len(model.model.layers), elapsed)
    finally:
        if handle is not None:
            handle.remove()
        model.cpu()
        model.train(previous_training)
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    if effective:
        model.config.weight_coordinates = "effective"
    return {
        **(
            {
                "weight_coordinates": "effective",
                "rank_mix": rank_mix,
                "output_refit": output_refit,
                "folding_checks": folding_checks,
            }
            if effective
            else {}
        ),
        "method": "gptq",
        "groups": f"static_symmetric_gs{getattr(model.config, 'twinquant_group_size', 32)}",
        "damp": damp,
        "block_size": block_size,
        **({"clip_grid": clip_grid} if clip_grid else {}),
        **({"pre_gptq_smooth": True, "smooth_alpha": smooth_alpha} if pre_gptq_smooth else {}),
        "calibration_blocks": len(blocks),
        "calibration_tokens": sum((len(b["input_ids"]) for b in blocks)),
        "calibration_token_hashes": [
            hashlib.sha256(torch.tensor(b["input_ids"]).numpy().tobytes()).hexdigest()
            for b in blocks
        ],
        "parts": records,
    }
