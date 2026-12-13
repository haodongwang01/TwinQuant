"""Strict export probes with actionable, bounded failure diagnostics."""

from contextlib import contextmanager
import hashlib
import torch

from twinquant.training.modeling import qdq_context, training_cache
from twinquant.artifacts.io import atomic_json


def tensor_digest(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


@contextmanager
def layer_digests(model, values):
    handles = []
    for index, layer in enumerate(model.model.layers):
        def capture(module, args, output, index=index):
            value = output[0] if isinstance(output, tuple) else output
            values[str(index)] = tensor_digest(value)
        handles.append(layer.register_forward_hook(capture))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


class ExportProbes:
    def __init__(self, ids, lengths, path):
        self.ids, self.lengths, self.path = ids, lengths, path
        self.reference, self.layers, self.report = {}, {}, {}

    @torch.no_grad()
    def run(self, model, phase):
        checks = {}
        with qdq_context(model), training_cache(model, dense=True):
            for n in self.lengths:
                layers = {}
                with layer_digests(model, layers):
                    ids = torch.tensor([self.ids[:n]], device=next(model.parameters()).device)
                    actual = model(ids, use_cache=False).logits.detach().cpu()
                if phase == "live":
                    self.reference[n], self.layers[n] = actual, layers
                    checks[str(n)] = {"exact": True, "sha256": tensor_digest(actual),
                                      "layer_digests": layers}
                    continue
                expected = self.reference[n]
                delta = actual.float() - expected.float()
                checks[str(n)] = {
                    "exact": torch.equal(actual, expected),
                    "max_abs": float(delta.abs().max()),
                    "relative_l2": float(delta.norm() / expected.float().norm().clamp_min(1e-12)),
                    "first_different_layer": next(
                        (int(i) for i, digest in layers.items() if digest != self.layers[n][i]), None
                    ),
                }
        self.report[phase] = checks
        atomic_json(self.path, self.report)
        if phase != "live" and not all(v["exact"] for v in checks.values()):
            raise ValueError(f"Export {phase} changed logits; inspect {self.path}")
        return {n: v["exact"] for n, v in checks.items()}
