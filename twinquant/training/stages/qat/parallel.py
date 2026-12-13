"""Two QAT replicas, each with an exclusive pair of layer-sharded GPUs.

This context is independent of rotation FSDP. Losses retain the global
accumulation divisor and gradients are SUM-reduced exactly once.
"""
from datetime import timedelta
import faulthandler
import os
import signal

import torch
import torch.distributed as dist

_ACTIVE = False


def initialize(gpu_count):
    global _ACTIVE
    if gpu_count != 4:
        return
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        raise ValueError("Four-GPU QAT requires two workers with two GPUs each")
    # A scoped SIGUSR1 request diagnoses a stalled worker without terminating it.
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(2 * local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=5),
                            device_id=torch.device("cuda", 2 * local_rank))
    _ACTIVE = True


def active():
    return _ACTIVE


def rank():
    return dist.get_rank() if active() else 0


def replicas():
    return dist.get_world_size() if active() else 1


def writer():
    return rank() == 0


def devices(gpu_count):
    if gpu_count == 4:
        if not active():
            raise ValueError("Initialize the QAT context before loading a four-GPU run")
        return [f"cuda:{2 * rank()}", f"cuda:{2 * rank() + 1}"]
    return [f"cuda:{i}" for i in range(gpu_count)]


def physical_devices(model):
    from twinquant.training.artifacts.resume import model_device_count
    return 4 if active() else model_device_count(model)


def microbatches(accumulation):
    if accumulation % replicas():
        raise ValueError("Global QAT accumulation must be divisible by replica count")
    return range(rank(), accumulation, replicas())


def owns(index):
    return index % replicas() == rank()


def gather(values):
    if not active():
        return values
    parts = [None] * replicas()
    dist.all_gather_object(parts, values)
    return [value for part in parts for value in part]


def all_finite(value):
    good = torch.isfinite(value.detach()).all().to(torch.int32)
    if active():
        good = good.to(torch.device("cuda", torch.cuda.current_device()))
        dist.all_reduce(good, op=dist.ReduceOp.MIN)
    return bool(good)


@torch.no_grad()
def synchronize_gradients(parameters, bucket_elements=2_000_000):
    """Stable collectives include inactive experts, preserving global grad=None."""
    if not active():
        return
    entries = sorted(parameters.items())
    device = torch.device("cuda", torch.cuda.current_device())
    mask = torch.tensor([p.grad is not None for _, p in entries], device=device, dtype=torch.int32)
    dist.all_reduce(mask, op=dist.ReduceOp.MAX)
    activity = mask.cpu().tolist()
    batch, size = [], 0

    def flush():
        if not batch:
            return
        flat = torch.cat([(p.grad.detach().reshape(-1).to(device) if p.grad is not None
                           else torch.zeros(p.numel(), device=device, dtype=p.dtype))
                          for p in batch])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        offset = 0
        for p in batch:
            value = flat[offset:offset + p.numel()].view_as(p).to(p.device)
            if p.grad is None:
                p.grad = value.clone()
            else:
                p.grad.copy_(value)
            offset += p.numel()
        batch.clear()

    for (_, parameter), used in zip(entries, activity):
        if not used:
            parameter.grad = None
            continue
        if size and size + parameter.numel() > bucket_elements:
            flush()
            size = 0
        batch.append(parameter)
        size += parameter.numel()
    flush()
