#!/usr/bin/env bash
# Local-only reproducible headers/build dependencies. No system upgrade/install.
set -euo pipefail
deps=/data/external/navigation_dependencies
mkdir -p "$deps"
if [[ ! -d "$deps/libccd-2.1/.git" ]]; then
  git clone https://github.com/danfis/libccd.git "$deps/libccd-2.1"
  git -C "$deps/libccd-2.1" switch --detach 7931e764a19ef6b21b443376c699bbc9c6d4fba8
fi
if [[ ! -d "$deps/fcl-0.6.1/.git" ]]; then
  git clone https://github.com/flexible-collision-library/fcl.git "$deps/fcl-0.6.1"
  git -C "$deps/fcl-0.6.1" switch --detach 97455a46de121fb7c0f749e21a58b1b54cd2c6be
fi
test "$(git -C "$deps/libccd-2.1" rev-parse HEAD)" = 7931e764a19ef6b21b443376c699bbc9c6d4fba8
test "$(git -C "$deps/fcl-0.6.1" rev-parse HEAD)" = 97455a46de121fb7c0f749e21a58b1b54cd2c6be
cmake -S "$deps/libccd-2.1" -B "$deps/libccd-build" -DCMAKE_INSTALL_PREFIX="$deps/prefix" -DBUILD_SHARED_LIBS=ON -DENABLE_DOUBLE_PRECISION=ON
cmake --build "$deps/libccd-build" -j2
cmake --install "$deps/libccd-build"
# HRM2D needs FCL's generated public headers, not its 3D collision library.
cmake -S "$deps/fcl-0.6.1" -B "$deps/fcl-build" -DCMAKE_PREFIX_PATH="$deps/prefix" -DCMAKE_INSTALL_PREFIX="$deps/prefix" -DFCL_WITH_OCTOMAP=OFF -DBUILD_TESTING=OFF
cmake -S scripts/navigation_hrm2d -B /data/external/navigation_benchmarks/hrm2d-controlled-build
cmake --build /data/external/navigation_benchmarks/hrm2d-controlled-build -j2
