"""SBS target construction, without a training objective or experiment runner."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def soft_boundary_target(
    target: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Construct the two-sided interface (1) and its adjacent band (0.5).

    Args:
        target: Binary region labels, shaped [N, H, W] or [N, 1, H, W].
        valid: Optional mask with the same spatial shape. Invalid pixels do
            not create interfaces and have zero target value.

    Returns:
        A float32 tensor [N, 1, H, W] with values in {0, 0.5, 1}.

    This is the auxiliary target definition, not an image-space prediction,
    uncertainty estimate, boundary evaluator, or loss/optimization pipeline.
    """
    if target.ndim == 3:
        target = target.unsqueeze(1)
    if target.ndim != 4 or target.shape[1] != 1:
        raise ValueError("Expected labels with shape [N, H, W] or [N, 1, H, W].")
    if valid is None:
        valid = torch.ones_like(target, dtype=torch.bool)
    elif valid.ndim == 3:
        valid = valid.unsqueeze(1)
    if valid.shape != target.shape:
        raise ValueError("Labels and the validity mask must have identical shapes.")
    valid = valid.bool()
    target = target.masked_fill(~valid, 0)
    foreground = (target > 0.5) & valid
    background = (target <= 0.5) & valid
    adjacent_foreground = F.max_pool2d(foreground.float(), 3, 1, 1) > 0
    adjacent_background = F.max_pool2d(background.float(), 3, 1, 1) > 0
    interface = (
        (foreground & adjacent_background) | (background & adjacent_foreground)
    ).float()
    band = F.max_pool2d(interface, 3, 1, 1)
    return torch.maximum(interface, 0.5 * band) * valid
