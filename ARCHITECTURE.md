# Architecture notes

The encoder has five stages with channel counts 32, 64, 128, 128, and 256.
The original DSGNet fusion path produces a quarter-resolution, 64-channel
decoder feature. ALC and CFA operate at this interface, before the last fusion
with the unwarped, half-resolution, 32-channel skip.

1. **ALC** reduces 64 channels to 16, combines dilation-1/2/3 depthwise responses
   with a position-dependent three-way softmax, and adds a projected residual.
   Branch weights are shared across the intermediate channels. The final
   projection starts at zero.
2. **CFA** pools fine guidance to the coarse grid, projects both inputs, predicts
   bounded two-component offsets, and resamples only the coarse feature. Sampling
   uses FP32, bilinear interpolation, border padding, and `align_corners=False`.
   The offset prediction starts at zero. A positive x-offset samples to the right.
3. **SBS** attaches a depthwise 3x3 / SiLU / pointwise 1x1 head to the shared
   post-LBMSA feature. Its output is auxiliary and is not fed into the region
   path. The target is 1 on the two-sided interface, 0.5 on the adjacent band,
   and 0 elsewhere; invalid pixels do not create interfaces. The head executes
   during training and is removed for deployment.

The inherited fusion interpolation and the output heads retain
`align_corners=True`; this is separate from CFA's sampling-grid convention.

For the default binary/RGB architecture:

| Component or scope | Registered parameters |
|---|---:|
| Inherited DSGNet | 487,497 |
| ALC | 2,531 |
| CFA | 6,194 |
| SBS auxiliary head | 321 |
| Full model including the auxiliary head | 496,543 |
| Deployment model with the auxiliary head removed | 496,222 |

These are architecture parameter counts, not segmentation accuracy results.
The inherited `up_fuse3.align_low` remains registered even though that particular
equal-channel fusion skips its projection at runtime. It is retained to match
the experimental model and the manuscript's parameter-count convention.
