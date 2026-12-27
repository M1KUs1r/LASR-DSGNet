"""The ALC and CFA blocks and the training-only SBS prediction head.

Operations and submodule names are retained from the experimental model.
See THIRD_PARTY_NOTICES.md for the inherited DSGNet implementation.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class AdaptiveLocalContext(nn.Module):
    """Position-dependent mixture of dilation-1/2/3 depthwise responses."""

    def __init__(self, channels: int = 64, width: int = 16):
        super().__init__()
        self.reduce = nn.Conv2d(channels, width, 1, bias=False)
        self.paths = nn.ModuleList(
            nn.Conv2d(
                width, width, 3, padding=dilation, dilation=dilation,
                groups=width, bias=False,
            )
            for dilation in (1, 2, 3)
        )
        self.route = nn.Conv2d(width, len(self.paths), 1)
        self.project = nn.Conv2d(width, channels, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        reduced = F.silu(self.reduce(feature))
        weights = self.route(reduced).softmax(dim=1)
        mixture = sum(
            weights[:, index:index + 1] * path(reduced)
            for index, path in enumerate(self.paths)
        )
        return feature + self.project(F.silu(mixture))


class CoarseFeatureAlignment(nn.Module):
    """Fine-guided, bounded resampling of a coarse decoder feature.

    Offsets are measured in coarse-grid pixels. A positive horizontal offset
    samples to the right of the output position. The fine input is not warped.
    """

    def __init__(
        self,
        coarse_channels: int = 64,
        fine_channels: int = 32,
        width: int = 16,
        limit: float = 1.0,
    ):
        super().__init__()
        self.coarse_projection = nn.Conv2d(coarse_channels, width, 1, bias=False)
        self.fine_projection = nn.Conv2d(fine_channels, width, 1, bias=False)
        self.offset_features = nn.Conv2d(width * 2, width, 3, padding=1)
        self.offsets = nn.Conv2d(width, 2, 1)
        self.limit = limit
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.offsets.bias)

    def forward(self, coarse: torch.Tensor, fine: torch.Tensor) -> torch.Tensor:
        fine_context = F.adaptive_avg_pool2d(fine, coarse.shape[-2:])
        paired = torch.cat(
            (self.coarse_projection(coarse), self.fine_projection(fine_context)),
            dim=1,
        )
        offsets = (
            self.offsets(F.silu(self.offset_features(paired))).float().tanh()
            * self.limit
        )
        height, width = coarse.shape[-2:]
        yy = (
            (torch.arange(height, device=coarse.device, dtype=torch.float32) + 0.5)
            * (2 / height) - 1
        )
        xx = (
            (torch.arange(width, device=coarse.device, dtype=torch.float32) + 0.5)
            * (2 / width) - 1
        )
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
        grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
        displacement = torch.stack(
            (offsets[:, 0] * (2 / width), offsets[:, 1] * (2 / height)), dim=-1,
        )
        aligned = F.grid_sample(
            coarse.float(), grid + displacement, mode="bilinear",
            padding_mode="border", align_corners=False,
        )
        return aligned.to(coarse.dtype)


class SoftBoundaryHead(nn.Sequential):
    """Auxiliary logits from the shared post-LBMSA feature; no fusion feedback."""

    def __init__(self, channels: int = 32):
        super().__init__(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.SiLU(),
            nn.Conv2d(channels, 1, 1),
        )
