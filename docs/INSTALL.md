# Installation and runtime layout

The implementation was evaluated on Linux with Python 3.8.20, ROS Noetic for
OVI, PyTorch 2.1.1/CUDA 12.1, Eigen, CMake and pybind11. The mapping and
navigation environments were separated: the navigation optimizer additionally
requires Clarabel and optional C++/CUDA contact kernels. A CPU-only installation
can run the pure Python deterministic tests and inspect the frozen configurations.

## 1. Prepare a dedicated environment

Install Python 3.8, Git, a recent C++ compiler, Ninja, Eigen3, CMake-compatible
development tools and ROS Noetic / catkin tools on a suitable Ubuntu 20.04
environment. ROS Noetic is a historical dependency of the evaluated OVI pipeline.
Install CUDA-compatible PyTorch using the official wheel distribution if GPU
mapping or Splat-Plan is required. Do not install CUDA wheels on an unsupported
driver or initiate model runs in a shared environment without selecting a free GPU.

```bash
python -m pip install 'torch==2.1.1' 'torchvision==0.16.1' \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt -c release/mapping_constraints.txt
python -m pip install ultralytics timm open-clip-torch matplotlib \
  -c release/mapping_constraints.txt
python -m pip install -e .
```

For the navigation environment, install the modules below after PyTorch and
the integration package (use a separate Python 3.8 environment if needed):

```bash
python -m pip install -r release/navigation_requirements.txt
```

The requirements describe the evaluated package versions, not an independently
rebuilt complete OS image. CropFormer also needs its own compatible Detectron2
and HoRNet dependencies; follow the pinned upstream Entity instructions below.

## 2. Source reconstruction and native builds

`release/setup_upstreams.py` downloads only source repositories and reconstructs
the pinned release commits from the local patch series. It refuses to modify an
existing destination. Historical author email is replaced by a public noreply
identity, changing dependent commit IDs but not source trees. The helper checks
every resulting Git tree and release commit ID, permitting the converged
runner's strict pin checks to remain enabled. The two GMMap revisions differ
only by the later navigation-factor exposure patch. Original-to-release
commit and tree mappings are recorded in `release/upstream_tree_equivalence.json`.

```bash
python release/setup_upstreams.py --profile all
```

| Checkout | Base | Historical head | Tree-equivalent release head |
|---|---|---|---|
| `third_party/GMMap` | `4b82c5b` | `669a126` | `cda44b3` (mapping, patches 1–19) |
| `third_party/GMMap-navigation` | `4b82c5b` | `55bd212` | `6cd3fab` (navigation, patches 1–20) |
| `third_party/OVI-MAP` | `58a804e` | `12aa03c` | `df91117` (patches 1–78) |

Build the native mapping module at the directory recorded by the frozen runtime.
The later geometry/planning build is independent; do not overwrite a previously
used native binary. `JOBS` can be set to a suitable local CPU build count.

```bash
cmake -S third_party/GMMap -B /runs/gmmap-build-shape-coherent-v1-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGMMAP_BUILD_CUDA=ON \
  -DGMMAP_BUILD_EXAMPLES=OFF -DGMMAP_BUILD_TESTS=ON -DGMMAP_BUILD_PYTHON=ON \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build /runs/gmmap-build-shape-coherent-v1-cuda -j "${JOBS:-4}"
ctest --test-dir /runs/gmmap-build-shape-coherent-v1-cuda --output-on-failure

cmake -S third_party/GMMap-navigation -B /runs/gmmap-native-factor-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGMMAP_BUILD_CUDA=OFF \
  -DGMMAP_BUILD_EXAMPLES=OFF -DGMMAP_BUILD_TESTS=ON -DGMMAP_BUILD_PYTHON=ON \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build /runs/gmmap-native-factor-build -j "${JOBS:-4}"
ctest --test-dir /runs/gmmap-native-factor-build --output-on-failure
```

For the indoor OVI stage, source `/opt/ros/noetic/setup.bash` and use the
patched OVI `mapping_ros_ws/dependencies.lock.rosinstall` to populate its Catkin
dependencies. The existing `scripts/build-upstreams.sh` documents the working
configuration (including a wstool/PyYAML compatibility wrapper), builds
`depth_segmentation_py` and `consistent_gsm` and verifies their imports. It can
be run after the exact mapping checkout exists:

```bash
bash scripts/build-upstreams.sh
```

That historical helper additionally builds a CPU GMMap and runs the full
research test collection; some artifact-dependent tests may require the
external inputs listed in the reproduction guide. The release smoke test below
is independent of historic raw runs.

## 3. Visual frontends, language models and Splat-Plan

The original experiment scripts use mounted absolute paths. Create the
following directory layout (or mount your own local storage there). No dataset
or weight is included in the source release. Obtain assets from their official
owners; review their applicable licenses and disk requirements.

| Artifact | Runtime path / requirement |
|---|---|
| Replica RGB-D and poses | `/data/Replica/<scene>/results/`, trajectory and mesh files |
| ScanNet RGB-D and poses | `/data/ScanNet/processed/<scene>/{color,depth,pose}/` plus intrinsics and original annotations |
| KITTI-360 sensors and labels | `/data/datasets/kitti360` |
| SemanticKITTI sequences | path in `release/sensor_jobs/*.json` (adjust only dataset root for your mount) |
| CropFormer | [Entity](https://github.com/qqlu/Entity) at `6e7e13ac91ef508088e1b848167c01f19b00b512`, `/data/external/Entity`; model `/checkpoints/CropFormer/CropFormer_hornet_3x_03823a.pth` (889 MB) |
| SigLIP | [google/siglip-large-patch16-384](https://huggingface.co/google/siglip-large-patch16-384), `/checkpoints/huggingface/google/siglip-large-patch16-384` |
| FastSAM-S | `ultralytics==8.3.40`, `/checkpoints/FastSAM/FastSAM-s.pt` (23.9 MB) |
| Auxiliary structure segmentation | [SegFormer-B0 Cityscapes](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024), local Hugging Face cache `/checkpoints/huggingface` |
| NACLIP / CLIP | [RayFronts](https://github.com/RayFronts/RayFronts) source at `/data/external/RayFronts`, base `cfa0e6a`, historical patched head `6531827`, tree-equivalent release head `461107c`; OpenAI CLIP ViT-B/16 `/checkpoints/CLIP/ViT-B-16.pt` (351 MB) |
| Ground-adapted Splat-Plan | [Splat-Nav](https://github.com/chengine/splatnav), base `e996e229daca4e25703a13243541371290a6f7f8`, `/data/external/navigation_references/splatnav-official-e996e229` |

Run source clone/checkouts only into new directories. For the final matched
ground-sphere campaign, use the original Splat-Nav base; the first-party
`ground_splat_free.py` adapter extends it at runtime. The separate SO(3)
development patches in `patches/Splat-Nav` are not the basis of Table V.

```bash
python release/setup_upstreams.py --profile perception --destination /data/external
git clone https://github.com/chengine/splatnav.git \
  /data/external/navigation_references/splatnav-official-e996e229
git -C /data/external/navigation_references/splatnav-official-e996e229 \
  switch --detach e996e229daca4e25703a13243541371290a6f7f8
```

Model downloads are intentionally explicit and not initiated by the release
setup. See native frontend provenance and the paper evidence for model receipt
requirements. Keep all pretrained files and raw run directories outside Git.

## 4. Local smoke test

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  tests/test_gaussian_object_query.py tests/test_query_reuse.py \
  tests/test_lineage_gmm.py tests/test_incremental_instance_gmm.py \
  tests/test_object_language_bank.py tests/test_three_branch_integration.py
```

The source-only planner test subset can be run in the planning environment:

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  tests/test_ground_navigation.py tests/test_navigation_free_metric_qp.py \
  tests/test_navigation_free_conic.py tests/test_navigation_sparse_free.py \
  tests/test_navigation_certified_free.py tests/test_navigation_ellipsoid_constraints.py
```

Native CUDA/contact tests require the corresponding toolchain and a free device.
See `release/VALIDATION.md` for the exact release checks completed.
