"""Losses with explicit gradient directions and finite-environment semantics."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.strength * gradient, None


def gradient_reverse(x, strength=1.):
    return _Reverse.apply(x, float(strength))


def environment_head(dimension, count):
    return nn.Sequential(nn.Linear(dimension, 32), nn.GELU(), nn.Linear(32, count))


def robust_risk(risks, temperature):
    if risks.ndim != 1 or risks.numel() < 2 or temperature <= 0:
        raise ValueError("DRO requires at least two risks and a positive temperature")
    logits = risks / temperature
    value = temperature * (torch.logsumexp(logits, 0) - math.log(risks.numel()))
    return value, logits.softmax(0).detach()


def normalized_distance(a, b):
    return (F.normalize(a, dim=-1, eps=1e-8) - F.normalize(b, dim=-1, eps=1e-8)).square().sum(-1).mean()


def variance_loss(features, target=.1):
    if features.size(0) < 2:
        return features.sum() * 0
    std = (features.var(0, unbiased=False) + 1e-6).sqrt()
    return F.relu(target - std).mean()


def hsic(x, y):
    """Biased, nonnegative RBF-HSIC proxy; not an MI estimator."""
    if x.size(0) < 4:
        return x.sum() * 0

    def centered_kernel(z):
        distance = torch.cdist(z, z).square()
        offdiag = distance.detach()[~torch.eye(z.size(0), dtype=torch.bool, device=z.device)]
        bandwidth = offdiag.median().clamp_min(1e-6)
        kernel = torch.exp(-distance / (2 * bandwidth))
        return kernel - kernel.mean(0, keepdim=True) - kernel.mean(1, keepdim=True) + kernel.mean()

    return (centered_kernel(x) * centered_kernel(y)).sum() / (x.size(0) - 1) ** 2
