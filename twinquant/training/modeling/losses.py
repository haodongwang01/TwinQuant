"""Reconstruction losses shared by training projections."""

from __future__ import annotations
import torch


def normalized_mse(value: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    value_f = value.float()
    target_f = target.detach().float()
    return (value_f - target_f).square().sum() / target_f.square().sum().clamp(min=eps)


def lowrank_product_nmse(
    left: torch.Tensor,
    right: torch.Tensor,
    target_left: torch.Tensor,
    target_right: torch.Tensor,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    left_f = left.float()
    right_f = right.float()
    target_left_f = target_left.detach().float()
    target_right_f = target_right.detach().float()
    left_gram = left_f.transpose(0, 1) @ left_f
    right_gram = right_f @ right_f.transpose(0, 1)
    target_left_gram = target_left_f.transpose(0, 1) @ target_left_f
    target_right_gram = target_right_f @ target_right_f.transpose(0, 1)
    cross_left = left_f.transpose(0, 1) @ target_left_f
    cross_right = target_right_f @ right_f.transpose(0, 1)
    value_energy = (left_gram * right_gram.transpose(0, 1)).sum()
    target_energy = (target_left_gram * target_right_gram.transpose(0, 1)).sum()
    cross = (cross_left * cross_right.transpose(0, 1)).sum()
    return (value_energy + target_energy - 2.0 * cross).clamp(min=0.0) / target_energy.clamp(
        min=float(eps)
    )
