#!/usr/bin/env python3
"""Standard offline Engine and online HTTP benchmark for TwinQuant and Official SGLang."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import urllib.request


def _strip_proxies(env: dict[str, str]) -> dict[str, str]:
    cleaned = dict(env)
    for key in list(cleaned):
        if "proxy" in key.lower():
            cleaned.pop(key, None)
    cleaned["NO_PROXY"] = "127.0.0.1,localhost"
    cleaned["no_proxy"] = "127.0.0.1,localhost"
    return cleaned


def _http_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _make_prompts(count: int, input_tokens: int) -> list[list[int]]:
    base = [151, 319, 812, 1044, 2219, 3571, 4901, 6311]
    return [[base[(i + j) % len(base)] for j in range(input_tokens)] for i in range(count)]


def run_engine_benchmark(args) -> dict:
    import sglang

    engine = sglang.Engine(
        model_path=str(args.model_path),
        mem_fraction_static=args.mem_fraction_static,
        max_running_requests=max(args.batch_sizes) if args.batch_sizes else 32,
        log_level="error",
    )
    try:
        warmup = _make_prompts(1, min(128, max(args.input_lengths)))
        engine.generate(
            input_ids=warmup,
            sampling_params={"temperature": 0.0, "max_new_tokens": 8, "ignore_eos": True},
        )
        single_stream = []
        for length in args.input_lengths:
            prompt = _make_prompts(1, length)
            ttfts, tpots = [], []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                engine.generate(
                    input_ids=prompt,
                    sampling_params={"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True},
                )
                ttft = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                engine.generate(
                    input_ids=prompt,
                    sampling_params={
                        "temperature": 0.0,
                        "max_new_tokens": args.output_tokens + 1,
                        "ignore_eos": True,
                    },
                )
                total = (time.perf_counter() - t1) * 1000.0
                ttfts.append(ttft)
                tpots.append(max(0.0, total - ttft) / args.output_tokens)
            single_stream.append(
                {
                    "input_tokens": length,
                    "output_tokens": args.output_tokens,
                    "ttft_ms_p50": round(statistics.median(ttfts), 2),
                    "tpot_ms_p50": round(statistics.median(tpots), 2),
                    "decode_tok_s": round(1000.0 / max(1e-6, statistics.median(tpots)), 2),
                }
            )
        batched = []
        for bs in args.batch_sizes:
            prompts = _make_prompts(bs, args.batch_input_tokens)
            e2e_ms, prefill_ms = [], []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                engine.generate(
                    input_ids=prompts,
                    sampling_params={"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True},
                )
                prefill_ms.append((time.perf_counter() - t0) * 1000.0)
                t1 = time.perf_counter()
                engine.generate(
                    input_ids=prompts,
                    sampling_params={
                        "temperature": 0.0,
                        "max_new_tokens": args.output_tokens + 1,
                        "ignore_eos": True,
                    },
                )
                e2e_ms.append((time.perf_counter() - t1) * 1000.0)
            med_e2e = statistics.median(e2e_ms)
            med_decode = max(1e-6, med_e2e - statistics.median(prefill_ms))
            batched.append(
                {
                    "batch_size": bs,
                    "input_tokens": args.batch_input_tokens,
                    "output_tokens": args.output_tokens,
                    "e2e_tok_s": round((bs * (args.output_tokens + 1)) / (med_e2e / 1000.0), 2),
                    "pure_decode_tok_s": round((bs * args.output_tokens) / (med_decode / 1000.0), 2),
                }
            )
        return {
            "mode": "engine",
            "model_path": str(args.model_path),
            "single_stream": single_stream,
            "batched": batched,
        }
    finally:
        engine.shutdown()


def run_server_benchmark(args) -> dict:
    env = _strip_proxies(os.environ)
    opener = _http_opener()
    base_url = f"http://{args.host}:{args.port}"
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(args.model_path),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--mem-fraction-static",
        str(args.mem_fraction_static),
        "--log-level",
        "error",
    ]
    proc = subprocess.Popen(cmd, env=env)
    try:
        deadline = time.time() + 300.0
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"sglang.launch_server exited early with code {proc.returncode}")
            try:
                with opener.open(f"{base_url}/health_generate", timeout=5) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(1.5)
        else:
            raise TimeoutError("Timed out waiting for sglang.launch_server /health_generate")

        results = []
        for concurrency in args.concurrencies:
            total_reqs = max(concurrency * 2, 4)
            prompts = _make_prompts(total_reqs, args.batch_input_tokens)

            def one_request(input_ids):
                payload = json.dumps(
                    {
                        "input_ids": input_ids,
                        "sampling_params": {
                            "temperature": 0.0,
                            "max_new_tokens": args.output_tokens,
                            "ignore_eos": True,
                        },
                    }
                ).encode()
                req = urllib.request.Request(
                    f"{base_url}/generate",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                t0 = time.perf_counter()
                with opener.open(req, timeout=180) as resp:
                    json.loads(resp.read().decode())
                return (time.perf_counter() - t0) * 1000.0

            one_request(prompts[0])
            t_start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                latencies = list(pool.map(one_request, prompts))
            wall = time.perf_counter() - t_start
            results.append(
                {
                    "concurrency": concurrency,
                    "requests": total_reqs,
                    "output_tok_s": round((total_reqs * args.output_tokens) / wall, 2),
                    "latency_ms_p50": round(statistics.median(latencies), 2),
                }
            )
        return {"mode": "server", "model_path": str(args.model_path), "http": results}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark TwinQuant or Official SGLang inference")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--mode", choices=("engine", "server"), default="engine")
    parser.add_argument("--input-lengths", type=int, nargs="+", default=[128, 1024, 4096])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--batch-input-tokens", type=int, default=128)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--mem-fraction-static", type=float, default=0.85)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = run_engine_benchmark(args) if args.mode == "engine" else run_server_benchmark(args)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
