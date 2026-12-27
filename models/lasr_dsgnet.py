"""LASR-DSGNet: Lightweight Adaptive Spatial Refinement.

The backbone and inherited fusion are attributed in THIRD_PARTY_NOTICES.md.
Only the model definition is provided here; this module does not implement
data processing, a training loop, checkpoint selection, or dataset evaluation.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .backbone.dsgnet import DSGNet
from .modules import AdaptiveLocalContext, CoarseFeatureAlignment, SoftBoundaryHead


BLOCK_CHANNELS = (3, 32, 64, 128, 128, 256)


class LASRDSGNet(DSGNet):
    """Binary segmentation network with ALC, CFA, and an SBS auxiliary head.

    Args:
        context_width: Reduced width used by ALC and CFA; paper setting is 16.
        alignment_limit: Maximum offset in coarse-grid pixels; paper setting is 1.
        auxiliary_boundary: Register the training-only boundary head if True.

    Input:
        A floating-point RGB tensor of shape [N, 3, H, W].
    Output:
        In eval mode: region logits [N, 1, H, W].
        In train mode with the auxiliary head: (region_logits, boundary_logits),
        each [N, 1, H, W]. No sigmoid or dataset-specific resizing is applied.
    """

    def __init__(
        self,
        context_width: int = 16,
        alignment_limit: float = 1.0,
        auxiliary_boundary: bool = True,
    ):
        if not isinstance(context_width, int) or context_width < 1:
            raise ValueError("context_width must be a positive integer.")
        if not math.isfinite(alignment_limit) or alignment_limit <= 0:
            raise ValueError("alignment_limit must be finite and positive.")
        super().__init__(in_channels=3, n_classes=1, block_channels=BLOCK_CHANNELS)
        self.context_width = context_width
        self.alignment_limit = alignment_limit
        self.local_context = AdaptiveLocalContext(BLOCK_CHANNELS[2], context_width)
        self.feature_alignment = CoarseFeatureAlignment(
            BLOCK_CHANNELS[2], BLOCK_CHANNELS[1], context_width, alignment_limit,
        )
        self.boundary_head = (
            SoftBoundaryHead(BLOCK_CHANNELS[1]) if auxiliary_boundary else None
        )

    def forward(self, image: torch.Tensor):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Expected an RGB tensor of shape [N, 3, H, W].")
        if image.shape[0] < 1 or min(image.shape[-2:]) < 1:
            raise ValueError("Batch and spatial dimensions must be positive.")
        height, width = image.shape[-2:]
        pad_h, pad_w = (-height) % 32, (-width) % 32
        if pad_h or pad_w:
            image = F.pad(image, (0, pad_w, 0, pad_h), mode="replicate")
        padded_size = image.shape[-2:]
        x2, x4, x8, x16, x32 = self.encoder(image)
        fusion = self.up_fuse4(x32, x16)
        fusion = self.up_fuse3(fusion, x8)
        fusion = self.up_fuse2(fusion, x4)
        fusion = self.local_context(fusion)
        fusion = self.feature_alignment(fusion, x2)
        features = self.featureEnhance6(self.up_fuse1(fusion, x2))
        logits = self.seg_head(features, padded_size)[..., :height, :width]
        if not self.training or self.boundary_head is None:
            return logits
        boundary = F.interpolate(
            self.boundary_head(features), size=padded_size,
            mode="bilinear", align_corners=True,
        )
        return logits, boundary[..., :height, :width]

    def to_deploy(self, inplace: bool = False) -> "LASRDSGNet":
        """Remove the auxiliary head and select eval mode; retain region weights.

        A copy is returned by default. This does not train the network, load
        weights, fuse operators, or change the region forward computation.
        """
        model = self if inplace else copy.deepcopy(self)
        model.boundary_head = None
        return model.eval()


def build_model(
    context_width: int = 16,
    alignment_limit: float = 1.0,
    auxiliary_boundary: bool = True,
) -> LASRDSGNet:
    """Construct the full paper architecture with randomly initialized weights."""
    return LASRDSGNet(context_width, alignment_limit, auxiliary_boundary)
