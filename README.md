# DGMM: Dual-Space Gaussian Mixture Mapping for Open-Vocabulary Retrieval and Navigation

**Research implementation · IEEE RA-L manuscript companion · December 2026**

This repository provides the implementation of DGMM, our dual-space Gaussian mixture
mapping system. It couples adaptive continuous occupied/free geometry, instance-
constrained visual-language feature fusion and free-space-aware trajectory
optimization to support compact indoor–outdoor maps, text retrieval and navigation.

<p align="center"><img src="assets/system_overview.webp" alt="Dual-space Gaussian semantic map and retrieval/navigation workflow" width="760"></p>

## Overview

The system represents observed surfaces and free space by anisotropic 3D
Gaussian mixtures. A visual branch extracts class-agnostic entity observations;
the geometric branch incrementally integrates calibrated depth or projected
LiDAR. Cross-view association connects occupied components to persistent
objects. Open-vocabulary descriptors are accumulated at the object or region
level and are not replicated across every Gaussian. A text query retrieves an
object and its spatial support. The trajectory optimizer combines convex
free-ellipsoid domains with occupied-space collision constraints.

<p align="center"><img src="assets/system_architecture.webp" alt="Visual and geometric branches, cross-view association, instance-constrained feature fusion, retrieval and planning" width="900"></p>

- **Compact mapping:** stable component identities, occupancy geometry, causal
  object association, reversible lineage and sparse object responsibility.
- **Open-vocabulary retrieval:** instance-conditioned descriptors, compatible
  image/text encoders, sparse spatial readout and object ranking.
- **Free-space-aware navigation:** candidate free domains, occupied-space
  corridors, continuous Bézier trajectories, sparse QP and SOCP optimization.
- **Real-world demonstration:** recorded Go2-W RGB-D, indoor–outdoor map,
  retrieved objects and long-range approach trajectories.

[Mapping visualization](assets/mapping_results.webp) ·
[Navigation visualization](assets/navigation_results.webp) ·
[Real-world demonstration](assets/real_experiment.webp)

## Demonstration video

The companion video follows the paper's architecture, benchmark results and
Go2-W indoor–outdoor record. It synchronizes RGB and depth observations with
the geometric, entity and instance-semantic map panels, followed by measured
retrieval examples and approach trajectories. It visualizes recorded data and
saved planning outputs; it does not depict a new live robot execution.

<p align="center"><img src="assets/synchronized_mapping.webp" alt="Synchronized RGB, depth and Gaussian map construction panels" width="760"></p>

[Companion MP4 (GitHub release assets)](../../releases) ·
[Retrieval and planning preview](assets/real_retrieval_planning.webp)

## Results

The following values are taken from the manuscript's frozen evaluation ledger.
Mapping accuracies are percentages; Map is mean serialized native query-map
size in decimal MB. Indoor evaluation uses common TSDF surfaces. Outdoor
evaluation uses the project’s registered static final-map protocol. The complete
tables, scene/seed records and bootstrap intervals are in [`results/`](results/).

| Benchmark | Scenes | Instance mIoU | Semantic mIoU | Semantic fIoU | Map (MB) | Storage saving vs. smallest baseline¹ |
|---|---:|---:|---:|---:|---:|---:|
| Replica | 8 | 33.7 | 29.9 | 50.7 | 4.44 | 97.5% |
| ScanNet (NYU40) | 18 | 39.5 | 23.6 | 27.7 | 7.21 | 98.1% |
| KITTI-360 | 9 | 49.5 | 27.4 | 55.2 | 139.64 | 93.5% |
| SemanticKITTI | 11² | 54.0 | 26.7 | 54.9 | 73.58 | 94.0% |

¹ Outdoor savings include the complete hybrid semantic evaluation bundles
(150.96 MB and 80.23 MB), rather than only the native-map values in the Map
column. Indoor query map storage excludes the continuing-integration TSDF
tracking state. Storage measurements use seed 0; mapping accuracy uses three
seeds. ² Ten SemanticKITTI sequences contain eligible static instances.

**Motion planning:** 30 procedurally generated development scenes, 900 requests
per method, common native Gaussian map and a ground-constrained spherical robot
(radius 0.23 m), independently checked against the underlying solid geometry.

| Method | Success (%) | Mean planning (s) | P95 (s) | Mean path (m) |
|---|---:|---:|---:|---:|
| Ground-adapted Splat-Plan | 98.67 | 0.902 | 2.594 | 36.42 |
| RRT-Connect (CPU) | 97.44 | 13.828 | 44.191 | 38.48 |
| RRT-Connect (CUDA contact) | 97.44 | 11.992 | 35.040 | 38.48 |
| Ours: Free-QP | **100.00** | 0.610 | 1.373 | 37.50 |
| Ours: Free-SOCP | **100.00** | **0.605** | **1.341** | 37.36 |

These are resident-map planning-query times, not map-construction or robot
execution times. Free-SOCP reduces mean query time by 33.0% relative to the
ground-adapted Splat-Plan condition. The real-world demonstration uses a
separate 0.13 m body radius, an 81.30 MB final query map, recorded observations
and terrain-aware approach plans; it is not a closed-loop robot trial.

## Getting started

Start with the [installation guide](docs/INSTALL.md) and the
[reproduction guide](docs/REPRODUCE.md). We keep the mapping and navigation
source revisions separate because the later navigation extension additionally
exports the native covariance factor. Every reconstructed Git tree is identical
to the historical experimental source; public release commit identities use a
noreply address rather than historical private author email. The replay helper
verifies the release commit hashes and unchanged source trees.

```bash
git clone https://github.com/lxk0787/Dual-Space-Gaussian-Mapping.git
cd Dual-Space-Gaussian-Mapping
# Python 3.8 environment, as used for the reported experiments
python -m pip install -e .
# Clone only upstream source and reconstruct the pinned revisions
python release/setup_upstreams.py --profile all
# Check the frozen source lock and inspect the selected command (no mapping)
PYTHONPATH=src python scripts/run-three-branch.py --runtime converged --profile indoor
PYTHONPATH=src python scripts/run-three-branch.py --runtime converged --profile outdoor
```

The two architecture-resolution commands above do not launch models, download
weights or allocate GPUs. Follow the full setup guide before running mapping.
The source release contains neither licensed dataset files nor checkpoints.
Use the datasets and pretrained weights under their original access terms.

## Repository guide

| Path | Purpose |
|---|---|
| `src/gmmapro/core/`, `representation/`, `backends/` | Shared Gaussian map contracts, spatial support, instance responsibilities and incremental object GMMs |
| `src/gmmapro/segmentation/`, `tracking/`, `semantics/`, `outdoor/` | Visual/geometry adapters, identity formation, semantic fusion and outdoor field |
| `src/gmmapro/navigation/` | Retrieval ranking, free-space certificates, contact geometry, convex spline optimization and baselines |
| `src/gmmapro/real_capture/` | RGB-D capture processing, map adaptation, terrain and approach planning |
| `configs/system/three_branch_converged_v1.json` | Frozen mapping profiles and source lock |
| `configs/navigation/free_clearance_v2.json` | Frozen free-space navigation parameters |
| `scripts/` | Research runners, evaluation and historical ablations; the reproduction guide identifies the paper paths |
| `patches/` | Reviewable deltas against pinned upstream repositories |
| `release/` | Source reconstruction, frozen public-dataset sensor grids, synthetic navigation task grids and utility entrypoints |
| `results/` | Numeric paper tables, scene/seed evidence and source digests (no raw maps or predictions) |
| `tests/` | Deterministic implementation checks and research regression tests |

The published profiles share their Gaussian representation, sparse object
readout and object-language contracts. They retain the evaluated domain-specific
tracking and visual adapters: the indoor implementation uses OVI identity/TSDF
state and SigLIP; the outdoor implementation uses causal geometric tracking,
FastSAM proposals and complementary region/structural semantics. The indoor
result is not a TSDF-free integration claim. Development-only implementation
branches and configurations are retained to maintain dependency closure; they
are not selected adaptively by scene and are not additional paper results.

## Reproducibility and attribution

The release derives from the frozen integration source, including its
SHA-256 source/config lock updated only for anonymized commit identities and
patch headers. See [provenance](release/PROVENANCE.md),
[method audit](docs/METHOD_CODE_AUDIT.md) and
[equation-to-code ledger](docs/equation_code_ledger.md). Archived raw maps and
private robot recordings are not part of this distribution. The scene grids,
benchmark code and numeric summaries are provided so that an appropriately
configured environment can rerun public-dataset evaluation.

We build on [GMMap](https://github.com/mit-lean/GMMap),
[OVI-MAP](https://github.com/OVI-MAP/OVI-MAP),
[Splat-Nav](https://github.com/chengine/splatnav), and the visual-language
models and datasets credited in [`release/references.bib`](release/references.bib).
See [copyright and third-party notices](LICENSE-NOTICE.md).

## Citation

When referring to this implementation, please cite the accompanying manuscript
*DGMM: Dual-Space Gaussian Mixture Mapping for Open-Vocabulary Retrieval and Navigation*.
Bibliographic metadata will be updated when a public archival record is available.

No publication acceptance, DOI or license grant is implied by the availability
of this repository.
