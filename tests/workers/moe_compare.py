"""Compare complete real-model pilot states, including absent gradients."""

import argparse
import math
from pathlib import Path

import torch

from twinquant.artifacts.io import atomic_json, load
from tests.workers.common import source_digest
from tests.workers.moe_qdq_probe import error


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def compare(reference, candidate, initial=None):
    if reference.keys() != candidate.keys():
        return {"passed": False, "reason": "Trainable parameter whitelist changed"}
    worst = {kind: {"relative_l2": 0.0, "cosine": 1.0, "name": None}
             for kind in ("parameter", "gradient", "update")}
    failures = []
    for name, target in reference.items():
        actual = candidate[name]
        pairs = [("parameter", actual["parameter"], target["parameter"], 1e-5),
                 ("gradient", actual["gradient"], target["gradient"], 1e-4)]
        if initial is not None:
            pairs.append(("update", actual["parameter"].double() - initial[name].double(),
                          target["parameter"].double() - initial[name].double(), 1e-5))
        for kind, left, right, tolerance in pairs:
            if left is None or right is None:
                if (left is None) != (right is None):
                    failures.append({"name": name, "kind": kind, "reason": "Absent gradient changed"})
                continue
            measured = error(left, right)
            if measured["relative_l2"] > worst[kind]["relative_l2"]:
                worst[kind].update(relative_l2=measured["relative_l2"], name=name)
            worst[kind]["cosine"] = min(worst[kind]["cosine"], measured["cosine"])
            if (not torch.isfinite(left).all() or not torch.isfinite(right).all()
                    or measured["relative_l2"] > tolerance
                    or measured["cosine"] < 0.999999):
                failures.append({"name": name, "kind": kind, **measured})
    return {"passed": not failures, "parameters": len(reference), "worst": worst,
            "failure_count": len(failures), "failures": failures[:100],
            "update_checked": initial is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    result = compare(load(args.reference), load(args.candidate), load(args.initial) if args.initial else None)
    result.update(source_sha256=source_digest(), reference=str(args.reference),
                  candidate=str(args.candidate), initial=str(args.initial) if args.initial else None)
    atomic_json(args.output, json_safe(result))
    print({key: value for key, value in result.items() if key != "failures"})
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
