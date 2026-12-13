"""Independent native-versus-grouped QDQ projection and gradient gate."""

import argparse
import statistics
import time

import torch
from torch.nn import functional as F

from twinquant.artifacts.io import atomic_json
from twinquant.training.kernels.grouped_qdq import grouped_linear
from twinquant.training.quantization.reference import symmetric_quant_ste


def error(actual, reference):
    a, b = actual.detach().double().flatten(), reference.detach().double().flatten()
    norm = b.norm()
    if not norm:
        return {"relative_l2": 0.0 if torch.equal(a, b) else float("inf"),
                "cosine": 1.0 if torch.equal(a, b) else 0.0}
    return {"relative_l2": float((a - b).norm() / norm),
            "cosine": float(a @ b / (a.norm() * norm)) if a.norm() else 0.0}


def probe(counts, n, k, dtype, bits=4, frozen=False):
    ends = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    x = symmetric_quant_ste(torch.randn(sum(counts), k, device="cuda", dtype=dtype),
                            bits=bits, group_size=32)
    weight = symmetric_quant_ste(torch.randn(len(counts), n, k, device="cuda", dtype=dtype),
                                 bits=bits, group_size=32)
    upstream = torch.randn(sum(counts), n, device="cuda", dtype=dtype)
    results, outputs, gradients = {}, {}, {}
    for backend in ("reference", "grouped"):
        samples = []
        for repeat in range(4):
            if backend == "grouped":
                a, b = x.detach().clone().requires_grad_(), weight.detach().clone().requires_grad_(not frozen)
            else:
                # Native experts own independent weights and activations.
                # Slicing one giant leaf would benchmark O(E^2) gradient
                # scatter allocations which do not exist in the real model.
                a = [part.detach().clone().requires_grad_() for part in x.split(counts)]
                b = [part.detach().clone().requires_grad_(not frozen) for part in weight.unbind()]
            torch.cuda.synchronize()
            started = time.perf_counter()
            if backend == "grouped":
                output = grouped_linear(a, b, ends)
            else:
                output = torch.cat([F.linear(left, right) for left, right in zip(a, b)])
            output.backward(upstream)
            torch.cuda.synchronize()
            if repeat:
                samples.append(time.perf_counter() - started)
            else:
                outputs[backend] = output.detach()
                dx = a.grad.detach() if backend == "grouped" else torch.cat([v.grad for v in a])
                gradients[backend] = (dx,)
                if not frozen:
                    dw = b.grad.detach() if backend == "grouped" else torch.stack([v.grad for v in b])
                    gradients[backend] += (dw,)
        results[backend] = {"samples": samples, "seconds": statistics.median(samples)}
    forward = error(outputs["grouped"], outputs["reference"])
    backward = [error(a, b) for a, b in zip(gradients["grouped"], gradients["reference"])]
    return {"n": n, "k": k, "dtype": str(dtype), "counts": counts,
            "forward": forward, "backward": backward, "timing": results,
            "speedup": results["reference"]["seconds"] / results["grouped"]["seconds"],
            "passed": forward["relative_l2"] <= 1e-4
                      and all(v["relative_l2"] <= 1e-4 and v["cosine"] >= 0.999999 for v in backward)}


def execution_profile(dtype, frozen=False):
    """Expose fallback launches without including profiler overhead in timing."""
    from torch.profiler import ProfilerActivity, profile

    ends = torch.arange(1, 129, device="cuda", dtype=torch.int32) * 256
    inputs = torch.randn(32768, 64, device="cuda", dtype=dtype, requires_grad=True)
    weights = torch.randn(128, 768, 64, device="cuda", dtype=dtype, requires_grad=not frozen)
    upstream = torch.randn(32768, 768, device="cuda", dtype=dtype)
    grouped_linear(inputs, weights, ends).backward(upstream)
    inputs.grad = weights.grad = None
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        grouped_linear(inputs, weights, ends).backward(upstream)
        torch.cuda.synchronize()
    return {"dtype": str(dtype), "scope": "grouped_linear_forward_backward",
            "operations": [{"name": event.key, "count": event.count,
                            "cpu_us": event.self_cpu_time_total,
                            "device_us": event.self_device_time_total}
                           for event in trace.key_averages()]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--frozen", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(184)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    from tests.workers.common import source_digest
    from tests.workers.moe_acceleration import device_identity

    report = {"scope": "QDQ_projection_forward_and_backward", "rows": [],
              "reference": "independent_expert_leaves_v2",
              "weight_gradients": not args.frozen, "source_sha256": source_digest(),
              "devices": device_identity(), "torch_version": str(torch.__version__),
              "whole_pipeline_speedup": None}
    if args.profile:
        report["profiles"] = [execution_profile(dtype, args.frozen) for dtype in (torch.bfloat16, torch.float16)]
        atomic_json(args.output, report)
        return
    for dtype, n, k in ((torch.bfloat16, 768, 2048), (torch.bfloat16, 64, 2048),
                        (torch.float16, 768, 64), (torch.float16, 2048, 64),
                        (torch.bfloat16, 2048, 768)):
        for counts in ([0, 1, 7, 64, 257], [256] * 128):
            bits = 8 if k == 768 or n == 2048 else 4
            row = probe(counts, n, k, dtype, bits=bits, frozen=args.frozen)
            report["rows"].append(row)
            report["passed"] = all(r["passed"] for r in report["rows"])
            atomic_json(args.output, report)
            print({k: v for k, v in row.items() if k not in ("counts", "timing")}, flush=True)
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
