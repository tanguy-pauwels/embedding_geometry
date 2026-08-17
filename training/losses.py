from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def nt_xent(z1: Tensor, z2: Tensor, temperature: float) -> Tensor:
    """Symmetric SimCLR NT-Xent loss for two aligned batches."""
    if z1.shape != z2.shape or z1.ndim != 2:
        raise ValueError("z1 and z2 must have the same [batch, dim] shape")
    if z1.shape[0] < 2:
        raise ValueError("NT-Xent requires at least two samples")
    z = F.normalize(torch.cat((z1, z2), dim=0), dim=1)
    logits = z @ z.T / temperature
    size = z.shape[0]
    logits.fill_diagonal_(float("-inf"))
    half = size // 2
    targets = (torch.arange(size, device=z.device) + half) % size
    return F.cross_entropy(logits, targets)

