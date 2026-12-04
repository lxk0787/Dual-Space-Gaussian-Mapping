#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/noetic/setup.bash

# wstool 0.1.18 calls yaml.load() without a Loader, which is rejected by the
# pinned PyYAML 6.x. Keep the workaround local to this process instead of
# weakening the environment-wide YAML loader.
wstool_compat() {
  python - "$@" <<'PY'
import sys
import yaml

original_load = yaml.load

def compatible_load(stream, Loader=None, *args, **kwargs):
    return original_load(
        stream, Loader=Loader or yaml.SafeLoader, *args, **kwargs)

yaml.load = compatible_load
from wstool.wstool_cli import wstool_main
raise SystemExit(wstool_main(sys.argv))
PY
}

GM_DIR="$ROOT_DIR/third_party/GMMap"
OVI_DIR="$ROOT_DIR/third_party/OVI-MAP"
[[ -d "$GM_DIR" && -d "$OVI_DIR" ]] || {
  printf 'Run ./scripts/clone-upstreams.sh core first.\n' >&2
  exit 1
}

cmake -S "$GM_DIR" -B "$GM_DIR/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGMMAP_BUILD_CUDA=OFF \
  -DGMMAP_BUILD_EXAMPLES=OFF -DGMMAP_BUILD_TESTS=ON \
  -DGMMAP_BUILD_PYTHON=ON \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$GM_DIR/build" -j"$(nproc)"
ctest --test-dir "$GM_DIR/build" --output-on-failure
PYTHONPATH="$GM_DIR/build/python:${PYTHONPATH:-}" \
  python -c 'import gmmap_cpp; print(gmmap_cpp.__file__)'

cd "$OVI_DIR/mapping_ros_ws"
if [[ ! -d .catkin_tools ]]; then catkin init; fi
catkin config --extend /opt/ros/noetic --merge-devel \
  --cmake-args -DCMAKE_CXX_STANDARD=14 -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
if [[ ! -f src/.rosinstall ]]; then wstool_compat init src; fi
if ! python - "src/.rosinstall" "dependencies.lock.rosinstall" <<'PY'
import sys
import yaml

def versions(path):
    with open(path, encoding="utf-8") as stream:
        entries = yaml.safe_load(stream) or []
    return {
        entry["git"]["local-name"]: entry["git"].get("version")
        for entry in entries
    }

raise SystemExit(0 if versions(sys.argv[1]) == versions(sys.argv[2]) else 1)
PY
then
  wstool_compat merge -y -t src dependencies.lock.rosinstall
fi
wstool_compat update -t src
catkin build depth_segmentation_py consistent_gsm --no-status --summarize

source devel/setup.bash
export PYTHONPATH="$PWD/devel/lib:${PYTHONPATH:-}"
python -c 'import consistent_gsm, depth_segmentation_py'

PYTHONPATH="$ROOT_DIR/src:$GM_DIR/build/python:$OVI_DIR/scripts:${PYTHONPATH:-}" \
  pytest -q "$ROOT_DIR/tests" "$OVI_DIR/scripts/tests"
