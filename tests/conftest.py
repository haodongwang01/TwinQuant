"""Deterministic, bounded CPU work for the default regression suite."""

import pytest


@pytest.fixture(scope="session", autouse=True)
def bounded_torch_threads():
    import torch

    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)
