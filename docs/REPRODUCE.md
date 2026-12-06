# Reproducing mapping, retrieval and planning

The implementation retains the paper’s frozen inputs, parameters and evaluator
definitions. Use [`INSTALL.md`](INSTALL.md) first. All shell examples are run
from the repository root. Select `GPU` only after checking `nvidia-smi`; the
examples are not invitations to allocate someone else's device. Outputs belong
in a new directory under `/runs`, not inside the source checkout.

The public release's upstream commit IDs differ from historical experiment
IDs solely because author email and the resulting parent hashes were
anonymized. Reconstruct the release pins using `release/setup_upstreams.py`;
the source trees and all numerical configuration parameters remain unchanged.

## 1. Indoor mapping: Replica and ScanNet

The indoor evaluation preserves the OVI class-agnostic entity extraction,
depth segments, online identity and view-coverage feature aggregation. Our
incremental object-conditioned GMM and sparse responsibility readout operate
on top of these identities. The reported surface is the common TSDF evaluation
surface. Obtain the approved benchmark assets and checkpoints from their
original providers and prepare the same masks, geometry segments and GT mesh
caches for both the baseline and our condition.

Replica uses `office0`–`office4` and `room0`–`room2`: frames 0–1990 in steps of
10, seeds 0/1/2. For an initial one-scene run:

```bash
nvidia-smi
export GPU=0  # replace with an explicitly selected available GPU
export PYTHONPATH="$PWD/src:$PWD/third_party/OVI-MAP/scripts:$PWD/third_party/OVI-MAP/mapping_ros_ws/devel/lib"
export LD_LIBRARY_PATH="$PWD/third_party/OVI-MAP/mapping_ros_ws/devel/lib:/opt/ros/noetic/lib:${LD_LIBRARY_PATH:-}"

# Prepare evaluator GT from the original public semantic meshes and cull mesh.
python third_party/OVI-MAP/scripts/datasets/preprocess_official_replica_gt.py \
  --official-root /data/Replica-official --cull-root /data/replica_gt/cull_mesh \
  --output-root /data/ovi_cache/gt/replica --scenes office0

# Frozen frontend observations (same inputs for every map method).
CUDA_VISIBLE_DEVICES="$GPU" python scripts/generate-cropformer-masks.py \
  --input '/data/Replica/office0/results/frame*.jpg' \
  --output /data/ovi_cache/cropformer/replica/office0 \
  --start 0 --end 2000 --step 10
python scripts/generate-depth-segments.py --dataset replica \
  --data-root /data/Replica --scene office0 \
  --output /data/ovi_cache/depth_segments/replica/office0 \
  --start 0 --end 2000 --step 10

# Print the exact resolved frozen command first.
python scripts/run-three-branch.py --runtime converged --profile indoor -- \
  --runs-root /runs/dsgm-release-replica --scenes office0 --seeds 0 \
  --start 0 --end 2000 --step 10 --gpu "$GPU" --gmmap-cuda \
  --postprocess-device cpu --num-threads 10 --stop-after evaluate

# Execute only after the resolved command, pins and resource selection are checked.
python scripts/run-three-branch.py --runtime converged --profile indoor --execute -- \
  --runs-root /runs/dsgm-release-replica --scenes office0 --seeds 0 \
  --start 0 --end 2000 --step 10 --gpu "$GPU" --gmmap-cuda \
  --postprocess-device cpu --num-threads 10 --stop-after evaluate
```

For the full Replica table, prepare all eight scenes identically and use
`--scenes office0,office1,office2,office3,office4,room0,room1,room2 --seeds 0,1,2`.
The same indoor runner supports `--methods ovi_tsdf` for the OVI comparison;
that baseline is not a Gaussian method. For ScanNet, extract the RGB-D images,
intrinsics and registered poses using the upstream `extract_scannet_sens.py`
utility. The following wrappers use the registered 18-scene list and each
scene’s approximately 200-frame official-style selection:

```bash
python scripts/prepare-scannet-ovi-gt.py --raw-root /data/ScanNet
python scripts/prepare-scannet-ovi-caches.py --gpu "$GPU" \
  --runs-root /runs/dsgm-release-scannet-caches
python scripts/run-scannet-benchmark.py \
  --runs-root /runs/dsgm-release-scannet --gpu "$GPU" --seeds 0,1,2 \
  --methods gmmap_ovi_instance_gmm --gmmap-config-preset three_branch_indoor_v1 \
  --gmmap-cuda --gmmap-native-build-dir /runs/gmmap-build-shape-coherent-v1-cuda \
  --postprocess-device cpu --num-threads 10 --stop-after evaluate
```

The ScanNet protocol is the local NYU40 adaptation, not ScanNet200. Do not pool
these numbers with a differently labeled benchmark. The runners record
per-scene artifacts, resolved arguments, source/checkpoint provenance and
failed conditions. All GT input is used only by the designated evaluator.

## 2. Outdoor mapping: KITTI-360 and SemanticKITTI

The fixed sequence lists, frame ranges, individual selected frame indices and
three seeds are in [`release/sensor_jobs/`](../release/sensor_jobs/). KITTI-360
uses public labeled sequences 0000, 0002–0007, 0009 and 0010. SemanticKITTI uses
00–10; only sequences with qualifying static instances contribute instance
metrics. These are observed static final-map protocols, not official online
segmentation leaderboard scores. Camera calibration, pose and projected
LiDAR/depth files must match the dataset adapters.

The sample below uses KITTI-360 sequence 0000 and seed 0. The sensor job passed
to the mapping pipeline intentionally contains no GT paths. If relocating a
dataset, adjust its root in a copied manifest and record the new input digest;
do not alter the registered frame grid or mapping thresholds.

```bash
export PYTHONPATH="$PWD/src:/runs/gmmap-build-shape-coherent-v1-cuda/python"
python scripts/generate-outdoor-fastsam-proposals.py \
  --dataset kitti360 --dataset-root /data/datasets/kitti360 \
  --sequence 0 --start 0 --end 11468 --step 11 --gpu "$GPU" \
  --output /runs/dsgm-release-kitti0000-proposals

python scripts/run-three-branch.py --runtime converged --profile outdoor --execute -- \
  --mode online --dataset kitti360 --gpu "$GPU" \
  --output /runs/dsgm-release-kitti0000-s0 \
  --sensor-job release/sensor_jobs/kitti360-0000-s0.json \
  --proposals /runs/dsgm-release-kitti0000-proposals
```

Evaluation is a separate process with its own registered job, public GT and
source lock. Install the official KITTI-360 scripts checkout at
`/data/external/kitti360Scripts` (reference `32f6d64eef27c32b52c542b4e95be8af9c9c6444`)
and obtain the original annotated data under its access terms. The supplied
evaluator jobs carry the exact registered query frame lists and GT scope.

```bash
CUDA_VISIBLE_DEVICES='' python scripts/evaluate-outdoor-full-baseline.py \
  --job release/evaluation_jobs/kitti360-0000.json \
  --queries /runs/dsgm-release-kitti0000-queries --queries-only
CUDA_VISIBLE_DEVICES='' python scripts/evaluate-outdoor-candidate-full.py \
  --job release/evaluation_jobs/kitti360-0000.json \
  --queries /runs/dsgm-release-kitti0000-queries \
  --surface /runs/dsgm-release-kitti0000-s0/raw_predictions/gmmap.npz \
  --output /runs/dsgm-release-kitti0000-s0/evaluation --native-instances
```

Keep the publication grid (0.5 m), 5-NN transfer, 0.5 m primary cutoff, 80 m
range and static-class rules from the frozen protocol. The scorer also retains
the sensitivity conditions. To reproduce the entire cohort use each registered
sensor job, matching proposal cache and its corresponding evaluator job with
the correct seed. The paper's native-identity results and class-derived CC26
baseline identities are distinct conditions. Existing final-map readout
re-evaluation code (`scripts/run-converged-full-evaluation.py`) refers to the
original private run archive; use the commands above for a new input-based run.

## 3. Open-vocabulary queries

Text queries use the matching visual-language space; an indoor SigLIP descriptor
must not be compared to an unrelated CLIP text embedding. The portable utility
delegates to the original ranking APIs and reads the real map artifacts rather
than a substitute model. The indoor `serialized_map` directory contains both
`object_table.npz` and `lineage_instance_gmm.bin`; the outdoor language bank
is `object_language_bank.npz` inside the native map outputs.

```bash
PYTHONPATH=src python release/query_map.py \
  --indoor-map /path/to/serialized_map --query 'chair' --top-k 5
PYTHONPATH=src python release/query_map.py \
  --outdoor-bank /path/to/object_language_bank.npz --query 'parked car' --top-k 5
```

The utility reports ranking latency separately from loading and text encoding.
It uses only the map descriptors, original encoder and object eligibility; no
GT object coordinate enters the query. Visualization code is in
`scripts/run-ellipsoid-retrieval.py` and `scripts/render-object-ellipsoid-retrieval.py`;
their archived sample source paths must be replaced by the newly generated maps.

## 4. Free-space-aware trajectory optimization

Use the separate planning environment and the pinned official Splat-Nav
checkout described in the installation guide. The benchmark consists of 30
procedurally generated ground-constrained environments, including two-storey
stair passages. All maps and tasks can be generated from source, with no scene
assets downloaded. `release/navigation_tasks/` preserves the original input
task packets as receipts. For this benchmark, native geometry is generated by
360 synthetic calibrated depth views per scene. No GT witness enters a planning
worker; the original solids are read independently by the verifier.

```bash
export PYTHONPATH="$PWD/src:/runs/gmmap-native-factor-build/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/prepare-ground-navigation.py --root /runs/navigation-ground-assets-v3
CUDA_VISIBLE_DEVICES='' python scripts/prepare-navigation-indoor-field.py \
  --source /runs/navigation-ground-assets-v3/inputs \
  --root /runs/navigation-ground-field-v1 --scenes all --views 360 --workers 4

# Audit CPU/CUDA contact agreement and deterministic path parity.
python scripts/audit-navigation-cuda-contact.py --gpu "$GPU" \
  --root /runs/dsgm-release-nav-contact-gate

# Choose available CPU cores and GPU(s). Each GPU has one active query.
python scripts/run-navigation-matched-complete.py \
  --root /runs/dsgm-release-nav-complete \
  --inputs /runs/navigation-ground-field-v1/inputs \
  --gpu-pairs "$GPU" --cores 12 --gate /runs/dsgm-release-nav-contact-gate/audit.json

CUDA_VISIBLE_DEVICES='' python scripts/evaluate-navigation-matched-complete.py \
  --root /runs/dsgm-release-nav-complete --workers 6
CUDA_VISIBLE_DEVICES='' python scripts/evaluate-navigation-matched-complete.py \
  --root /runs/dsgm-release-nav-complete --mode report \
  --output /runs/dsgm-release-nav-report
```

The suggested core is a placeholder for a valid, unoccupied core in your
environment. For paper-level matched timing, two independently available
GPUs and two CPU cores should be selected; exact time varies with hardware.
The method list is `splat_ground`, `splat_clearance_corridor` (Free-QP),
`splat_clearance_conic` (Free-SOCP), `rrt_cpu` and `rrt_cuda`. The last method
has a CPU tree and CUDA contact kernel; it is not an entirely GPU-native RRT.
The shared sphere radius is 0.23 m, occupied support 2σ, free proposal support
3σ, and the query limit for Splat-based methods is 60 s. RRT has no timeout or
iteration cap in this comparison. Independent validation is separate from
resident-map query timing. See `configs/navigation/free_clearance_v2.json` and
the [equation ledger](equation_code_ledger.md) for mathematical provenance.

### Fixed-domain Free-SOCP objective ablation (December 6)

The additional study retains **every** archived domain, seed path, endpoint
pair, occupied half-space, and free-cell constraint of the matched campaign.
It changes only the free metric or soft-clearance objectives. The equal-strength
isotropic arm uses the same center and average inverse-metric eigenvalue in
the active dimensions. This is a CPU replay, not a new full planning or timing
benchmark. The published results and failure accounting are in
[`results/navigation_dgmm_ablation_20261206/`](../results/navigation_dgmm_ablation_20261206/README.md).

First complete §4 with the same scene/map/task configuration and retain its
`workers/`, `evaluated/`, input maps and cached conic atlases. In particular, the
Free-SOCP worker must have saved the seed path, exact polytope planes,
free-component IDs and predicted splines for each of the 900 requests.
The replay requires those prior matched campaign artifacts; the original raw
campaign and maps are not bundled. Retain the Git revision that generated
the archive locally, so the report can independently check historical source
tree identities. Create a fresh ablation output directory; do not point it to
an older experiment. The two `scripts/*dgmm-free-socp-ablation.py` files are
byte-identical to the evaluated source. The release wrapper below only adapts
their input paths to a newly generated local archive (the atlas cache key is
the SHA-256 prefix of `free_conic_splat.py` used by that campaign).

```bash
# Use the original-style Linux/Python 3.8 planning environment:
# numpy 1.24.4, scipy 1.10.1, clarabel 0.9.0.
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DGMM_INPUTS=/runs/navigation-ground-field-v1/inputs
DGMM_ASSETS=/runs/navigation-ground-assets-v3/inputs
DGMM_ARCHIVE=/runs/dsgm-release-nav-complete
DGMM_ATLAS=/runs/navigation-free-equations-atlas-v1/$(sha256sum src/gmmapro/navigation/free_conic_splat.py | cut -c1-12)
DGMM_ABLATION=/runs/dsgm-release-objective-ablation

python release/replay_objective_ablation.py --stage solve \
  --root "$DGMM_ABLATION" --inputs "$DGMM_INPUTS" \
  --archive "$DGMM_ARCHIVE" --atlas "$DGMM_ATLAS" --workers 6
python release/replay_objective_ablation.py --stage evaluate \
  --root "$DGMM_ABLATION" --inputs "$DGMM_INPUTS" \
  --archive "$DGMM_ARCHIVE" --atlas "$DGMM_ATLAS" --workers 6
python release/replay_objective_ablation.py --stage report \
  --root "$DGMM_ABLATION" --inputs "$DGMM_INPUTS" \
  --archive "$DGMM_ARCHIVE" --atlas "$DGMM_ATLAS" --assets "$DGMM_ASSETS" \
  --output /runs/dsgm-release-objective-report
python -m pytest -q tests/test_dgmm_free_socp_ablation.py
```

Only replay trusted locally generated atlas files. The original study used
744 distinct domain fingerprints across 900 requests; no variant rebuilt a
domain. The full arm reproduced all original accepted requests. The report
records each of 3,600 variant/request results, solver statuses, paired
scene-bootstrap intervals, and the exact generator and parameter-gate history.

## 5. Real-world recorded RGB-D

The Go2-W experiments use data-specific pose recovery, frame selection,
calibration, dynamic-observation handling and stair/terrain adaptation. The
actual reusable implementation is in `src/gmmapro/real_capture/`, including
`mapping.py`, `native_ramp_planner.py`, `object_support.py`, `paper_metrics.py`
and `refined_navigation.py`. The release does not include private recordings,
their detailed pose/session configuration, or public-data-independent ground
truth. Public figures and the demonstration video describe the evaluated
workflow. The captured routes are approach-planning outputs, not records of
closed-loop autonomous robot execution.

## Reproduction scope

The source lock, patch reconstruction, selected CPU regression suites and
paper evidence were checked when packaging this release. No new complete
model or GPU benchmark was run during packaging. The full experiment requires
licensed datasets, exact model files, appropriate external dependencies and
substantial compute. The existing research scripts beyond the frozen entrypoints
also contain archived development workflows and references to excluded raw
artifacts; they should not be confused with self-contained published benchmarks.
