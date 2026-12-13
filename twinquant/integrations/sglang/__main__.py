"""python -m twinquant.integrations.sglang --model-path CHECKPOINT."""
import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description="TwinQuant SGLang server; strict/eager by default")
    parser.add_argument("--model-path", required=True)
    from .r1_fusion import MODES
    parser.add_argument("--r1-fusion", choices=MODES, default="auto")
    parser.add_argument("--execution-profile", choices=("eager", "decode_graph", "service", "adaptive"), default="eager")
    parser.add_argument("--development", action="store_true", help="Explicitly enable an unqualified execution profile")
    parser.add_argument("--kernel-policy", choices=("strict", "int8_fast"), default="strict")
    parser.add_argument("--attention-backend", choices=("flashinfer", "fa3"), default=None)
    parser.add_argument("--prefill-attention-backend", choices=("flashinfer", "fa3"))
    parser.add_argument("--decode-attention-backend", choices=("flashinfer", "fa3"))
    parser.add_argument("--attention-split-policy", choices=("auto", "g95", "g95_exact"), default=None)
    parser.add_argument("--attention-profile", choices=("g95", "upstream"),
                        default="upstream", help="Official implementation by default")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--audit", action="store_true", help="Verify checkpoint hashes/tensor contracts on CPU and exit")
    parser.add_argument("--dry-run", action="store_true", help="Print selected settings without starting workers")
    parser.add_argument("--sglang-options", type=json.loads, default={},
                        help="JSON object of supported SGLang Engine options")
    args = parser.parse_args(argv)
    if args.audit:
        from .checkpoint import Checkpoint
        print(json.dumps(Checkpoint(args.model_path).audit(), indent=2))
        return
    from .engine import engine_options, enable
    options = dict(args.sglang_options)
    options.setdefault("host", args.host)
    options.setdefault("port", args.port)
    settings = engine_options(
        args.model_path,
        r1_fusion=args.r1_fusion,
        execution_profile=args.execution_profile,
        _development=args.development,
        kernel_policy=args.kernel_policy,
        attention_backend=args.attention_backend,
        attention_profile=args.attention_profile,
        attention_split_policy=args.attention_split_policy,
        prefill_attention_backend=args.prefill_attention_backend,
        decode_attention_backend=args.decode_attention_backend,
        **options,
    )
    if args.dry_run:
        print(json.dumps(settings, indent=2))
        return
    from .compat import check_runtime, check_device
    check_runtime()
    check_device(f"cuda:{settings.get('base_gpu_id', 0)}")
    enable()
    from sglang.srt.server_args import ServerArgs
    from sglang.launch_server import run_server
    run_server(ServerArgs(**settings))


if __name__ == "__main__":
    main()
