"""Bounded expert-local preparation, independent of dense calibration order."""

from concurrent.futures import ThreadPoolExecutor
import copy
import weakref

import torch


@torch.no_grad()
def _decompose(weight, rank, seed, device):
    w = weight.detach().to(device=device, dtype=torch.float32)
    rank = min(rank, *w.shape)
    if min(w.shape) <= rank + 16:
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
    else:
        # Explicit generators avoid the process-global RNG races of fork_rng
        # when independent experts are decomposed on two CUDA devices.
        transposed = w.shape[0] < w.shape[1]
        matrix = w.T if transposed else w
        generator = torch.Generator(device=device).manual_seed(seed)
        omega = torch.randn(matrix.shape[1], rank + 16, generator=generator, device=device)
        q = torch.linalg.qr(matrix @ omega, mode="reduced").Q
        for _ in range(2):
            q = torch.linalg.qr(matrix.T @ q, mode="reduced").Q
            q = torch.linalg.qr(matrix @ q, mode="reduced").Q
        small_u, s, vh = torch.linalg.svd(q.T @ matrix, full_matrices=False)
        u = q @ small_u
        if transposed:
            u, vh = vh.T, u.T
    left = (u[:, :rank] * s[:rank].sqrt()).contiguous()
    right = (s[:rank].sqrt()[:, None] * vh[:rank]).contiguous()
    return left.cpu(), right.cpu(), (w - left @ right).contiguous().cpu()


def worker_devices(device):
    device = torch.device(device or "cpu")
    if device.type == "cuda" and torch.cuda.device_count() == 2:
        return (torch.device("cuda:0"), torch.device("cuda:1"))
    return (device,)


def decompose_layer(projections, rank, seed, index, device):
    devices = worker_devices(device)
    if len(devices) > 1:
        # PyTorch's CUDA linalg library has a process-wide lazy dispatcher.
        # Initialize it before threads enter QR concurrently (pytorch#90613).
        # A fixed identity matrix leaves all decomposition RNG streams intact.
        torch.linalg.qr(torch.eye(8, device=devices[0], dtype=torch.float32))
    pools = [ThreadPoolExecutor(max_workers=1) for _ in devices]
    try:
        jobs = {
            name: pools[i % len(pools)].submit(
                _decompose, module.weight, rank, seed + index * len(projections) + i,
                devices[i % len(devices)],
            )
            for i, (name, module) in enumerate(projections.items())
        }
        return {name: job.result() for name, job in jobs.items()}
    finally:
        for pool in pools:
            pool.shutdown(wait=True)


