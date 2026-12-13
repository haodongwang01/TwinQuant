"""Independent HF and INT4 evaluation CLI."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from twinquant.adapters import families, resolve_adapter
from twinquant.adapters.config import model_config
from twinquant.evaluation.config import EvalConfig, parse_sample_shard


def eval_parser():
    p = argparse.ArgumentParser(
        description="Evaluate original HF or standalone integer models",
        allow_abbrev=False,
    )
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--model-family", choices=("auto", *families()), default="auto")
    p.add_argument("--runtime", choices=("native", "sglang"), default="native")
    p.add_argument("--attention-backend", choices=("auto", "fa3", "flashinfer"), default="auto")
    p.add_argument("--prefill-attention-backend", choices=("auto", "fa3", "flashinfer"), default="auto")
    p.add_argument("--decode-attention-backend", choices=("auto", "fa3", "flashinfer"), default="auto")
    p.add_argument("--sglang-r1-fusion", choices=("auto", "none", "embedding", "embedding_head"), default="auto")
    p.add_argument("--sglang-python", help="Independent SGLang environment interpreter")
    p.add_argument("--sglang-execution-profile", choices=("eager", "decode_graph", "service", "adaptive"), default="eager")
    p.add_argument("--sglang-development", action=argparse.BooleanOptionalAction, default=False,
                   help="Permit unqualified SGLang execution profiles")
    p.add_argument("--sglang-chunk-size", type=int, choices=(1024, 2048, 4096), default=1024)
    p.add_argument("--model-type", choices=("auto", "hf", "int4"), default="auto")
    p.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32"), default="auto")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpus", help="One, two or four visible CUDA IDs for evaluation")
    p.add_argument("--parallel", choices=("auto", "data", "layer"), default="auto")
    p.add_argument(
        "--tasks",
        default="wikitext,arc_easy,arc_challenge,hellaswag,piqa,lambada_openai,winogrande",
    )
    from twinquant.evaluation.config import parse_batch_size

    p.add_argument("--batch-size", type=parse_batch_size, default="auto")
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--output-path", type=Path, required=True)
    p.add_argument("--data-cache", type=Path, default=EvalConfig().data_cache)
    p.add_argument("--online", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--log-samples", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--sample-shard")
    p.add_argument("--print-config", action=argparse.BooleanOptionalAction, default=False)
    return p


def normalize_eval(config):
    from dataclasses import replace
    from twinquant.inference.manifest import read_manifest

    path = Path(config.model_path)
    if (
        (path / "int4_config.json").exists()
        or (path / "prepared/manifest.json").exists()
        or (path / "root.pt").exists()
        or (path / "metadata.json").exists()
    ):
        raise ValueError("Historical checkpoints are unsupported; use a standalone deployment")
    kind = config.model_type
    if kind == "auto":
        kind = "int4" if (path / "twinquant.json").is_file() else "hf"
    if kind not in ("hf", "int4"):
        raise ValueError("model-type must be auto, hf or int4")
    hf = model_config(path)
    adapter = resolve_adapter(hf, config.model_family)
    expected = read_manifest(path)["dtype"] if kind == "int4" else "bfloat16"
    dtype = expected if config.dtype == "auto" else config.dtype
    if kind == "int4" and dtype != expected:
        raise ValueError("Deployment activation dtype cannot be changed")
    device = config.device
    if config.gpus:
        ids = config.gpus.split(",")
        if (
            len(ids) not in (1, 2, 4)
            or len(set(ids)) != len(ids)
            or any(not x.isdecimal() for x in ids)
        ):
            raise ValueError("gpus requires one, two or four distinct visible CUDA IDs")
        device = "cuda:" + ids[0]
    if config.runtime not in ("native", "sglang"):
        raise ValueError("Unknown evaluation runtime")
    if config.runtime == "sglang" and (
        kind != "int4" or (config.gpus and len(config.gpus.split(",")) != 1) or config.parallel == "layer"
    ):
        raise ValueError("SGLang evaluation supports a single GPU and TwinQuant deployment")
    if config.sglang_r1_fusion not in ("auto", "none", "embedding", "embedding_head"):
        raise ValueError("Unknown SGLang R1 folding mode")
    if config.sglang_r1_fusion != "auto" and config.runtime != "sglang":
        raise ValueError("R1 folding options require runtime=sglang")
    if config.sglang_execution_profile not in ("eager", "decode_graph", "service", "adaptive"):
        raise ValueError("Unknown SGLang execution profile")
    experimental = config.sglang_execution_profile in ("decode_graph", "service")
    if (config.sglang_execution_profile != "eager" or config.sglang_development) and config.runtime != "sglang":
        raise ValueError("SGLang execution/development options require runtime=sglang")
    if experimental and not config.sglang_development:
        raise ValueError("Unqualified SGLang profiles require --sglang-development")
    if config.runtime == "sglang":
        import re
        if device == "cuda":
            device = "cuda:0"
        if not re.fullmatch(r"cuda:[0-9]+", device):
            raise ValueError("SGLang evaluation requires a CUDA device such as cuda:0")
    if config.max_length < 2 or not config.tasks.strip():
        raise ValueError("Invalid evaluation length or tasks")
    if config.sample_shard:
        parse_sample_shard(config.sample_shard)
        if "," in config.tasks or config.limit is not None or config.sample_ids is not None:
            raise ValueError("A document shard needs one task and no additional sample filter")
    return replace(
        config,
        model_path=path,
        model_type=kind,
        model_family=adapter.family,
        dtype=dtype,
        device=device,
        log_samples=config.log_samples or config.sample_shard is not None,
    )


def resolve_eval(args):
    return normalize_eval(
        EvalConfig(
            model_path=args.model_path,
            model_family=args.model_family,
            model_type=args.model_type,
            runtime=args.runtime,
            attention_backend=None if args.attention_backend == "auto" else args.attention_backend,
            prefill_attention_backend=None if args.prefill_attention_backend == "auto" else args.prefill_attention_backend,
            decode_attention_backend=None if args.decode_attention_backend == "auto" else args.decode_attention_backend,
            sglang_python=args.sglang_python,
            sglang_execution_profile=args.sglang_execution_profile,
            sglang_development=args.sglang_development,
            sglang_chunk_size=args.sglang_chunk_size,
            sglang_r1_fusion=args.sglang_r1_fusion,
            dtype=args.dtype,
            device=args.device,
            tasks=args.tasks,
            batch_size=args.batch_size,
            parallel=args.parallel,
            max_length=args.max_length,
            output_path=args.output_path,
            data_cache=args.data_cache,
            offline=not args.online,
            log_samples=args.log_samples,
            sample_shard=args.sample_shard,
            gpus=args.gpus,
        )
    )


def eval_main(argv=None):
    values = list(sys.argv[1:] if argv is None else argv)
    p = eval_parser()
    args = p.parse_args(values)
    try:
        config = resolve_eval(args)
    except (ValueError, FileNotFoundError) as error:
        p.error(str(error))
    print(json.dumps(asdict(config), indent=2, default=str), flush=True)
    if args.print_config:
        return 0
    from twinquant.evaluation.api import evaluate

    evaluate(config)
    return 0
