# Third-party source attribution

## Inherited DSGNet implementation

- Repository: https://github.com/young-zyy/DSGNet
- Fixed commit: `a90bfdd7e0ffd85a214db4a2e23ae9ef00af4eb2`
- Commit URL: https://github.com/young-zyy/DSGNet/tree/a90bfdd7e0ffd85a214db4a2e23ae9ef00af4eb2
- Paper: H. Lu, Y. Zhao, G. Yang, and S. Wu, *DSGNet: A Lightweight Network
  Integrating Depthwise Separable and Ghost Convolutions for Real-Time Surface
  Defect Segmentation*, https://doi.org/10.1111/exsy.70187

The following files are inherited from the pinned implementation:

| Bundled file | Inherited components |
|---|---|
| `models/backbone/dsgnet.py` | Five-stage encoder and DSGNet decoder assembly |
| `models/backbone/dsgnet_parts.py` | GDFB variants, Ghost blocks, fusion, ECA, segmentation head |
| `models/backbone/LBMSA.py` | Lightweight bidirectional multiscale strip attention |

The inherited computation and registered layers are retained. Standalone
`__main__` demonstrations are removed, including the upstream LBMSA demonstration
that references a different, undefined class. The package initializer is local.
The source files include an added attribution header; this is not a copyright or
license grant on behalf of the upstream authors.

LASR-specific organization and operations are in `models/lasr_dsgnet.py`, `models/modules.py`, and
`utils/boundary.py`. The inherited encoder, original fusion, LBMSA, and segmentation
head are not claimed as new LASR components. ALC, CFA, and SBS are the three
extensions described by the manuscript; their conceptual precedents are cited
there and do not alter the attribution of the inherited source.

## License status

No explicit license for these upstream files was located during preparation of
this archive. The checked repository page did not show a license entry, and
common license filenames at the pinned commit returned 404. A complete recursive
GitHub API tree query could not be completed because of public API rate limits.
This finding is recorded as **license not confirmed**, rather than a claim that
all possible repository paths were checked.

This archive does not assign a new license to third-party code. Upstream licensing
or author permission should be confirmed before public redistribution. See also
`LICENSE_STATUS.md`.
