"""Automatic batch selection from a small, fixed set of presets."""

import gc
import time

import torch

from twinquant.evaluation.config import AUTO_BATCH_CANDIDATES


def cuda_devices(model):
    return sorted({p.device for p in (*model.parameters(), *model.buffers()) if p.is_cuda}, key=str)


def headroom(device):
    return max(2 * 1024**3, int(torch.cuda.get_device_properties(device).total_memory * 0.05))


def release_temporaries(devices):
    gc.collect()
    for device in devices:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


class BatchSearch:
    def __init__(self, model):
        self.devices = cuda_devices(model)
        self.seconds = 0.0
        self.attempts = []
        self.peaks = {str(d): 0 for d in self.devices}
        self.result = None
        self.progress_callback = None

    def take_result(self, size):
        cached, self.result = self.result, None
        return cached[1] if cached is not None and cached[0] == size else None

    def peak_memory(self):
        for device in self.devices:
            key = str(device)
            self.peaks[key] = max(self.peaks[key], torch.cuda.max_memory_allocated(device))
        return dict(self.peaks)

    def find(self, score, groups):
        """Try descending presets once and reuse the first successful scores."""
        if not groups:
            raise ValueError("Batch selection requires at least one request")
        self.result = None
        started = time.perf_counter()
        length = len(groups[0][0])
        try:
            for size in reversed(AUTO_BATCH_CANDIDATES):
                if size > len(groups):
                    continue
                passed = False
                probe_started = time.perf_counter()
                try:
                    self.peak_memory()
                    for device in self.devices:
                        torch.cuda.reset_peak_memory_stats(device)
                    scores = score(groups[:size])
                    passed = True
                    for device in self.devices:
                        torch.cuda.synchronize(device)
                        free, _ = torch.cuda.mem_get_info(device)
                        allocated = torch.cuda.memory_allocated(device)
                        reusable = torch.cuda.memory_reserved(device) - allocated
                        transient = torch.cuda.max_memory_allocated(device) - allocated
                        passed &= free + reusable - transient >= headroom(device)
                except torch.OutOfMemoryError:
                    passed = False
                self.peak_memory()
                self.attempts.append({"batch": size, "length": length, "passed": bool(passed),
                                      "seconds": time.perf_counter() - probe_started})
                if not passed:
                    release_temporaries(self.devices)
                if self.progress_callback is not None:
                    self.progress_callback(self.attempts[-1])
                if passed:
                    self.result = (size, scores)
                    return size
            raise torch.OutOfMemoryError("Even batch-size 1 exceeds the evaluation memory budget")
        finally:
            self.seconds += time.perf_counter() - started
