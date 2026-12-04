#!/usr/bin/env bash
# Build the pinned official Hydra/Khronos sources, without changing algorithms.
set -euo pipefail
env_root=/data/envs/daaam-cpp
install_root=/data/daaam-install
build_root=/runs/outdoor-daaam-sam3-20260922/native-core
mkdir -p "$build_root"
export LD_LIBRARY_PATH="$env_root/lib:$install_root/lib:${LD_LIBRARY_PATH:-}"
export CMAKE_PREFIX_PATH="$install_root:$env_root:${CMAKE_PREFIX_PATH:-}"
export PKG_CONFIG_PATH="$install_root/lib/pkgconfig:$env_root/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
for item in 'small_gicp /data/external/daaam-deps/small_gicp' 'hydra /data/external/Hydra-DAAAM-audit' 'khronos /data/external/Khronos-DAAAM/khronos'; do
  read -r dep_name dep_path <<< "$item"
  printf '%s\n' "Building $dep_name"
  cmake -S "$dep_path" -B "$build_root/$dep_name" \
    -DCMAKE_C_COMPILER="$env_root/bin/x86_64-conda-linux-gnu-gcc" \
    -DCMAKE_CXX_COMPILER="$env_root/bin/x86_64-conda-linux-gnu-g++" \
    -DCMAKE_CXX_FLAGS="-I$env_root/include -include cstdint" \
    -DCMAKE_EXE_LINKER_FLAGS="-L$env_root/lib -Wl,-rpath,$env_root/lib" \
    -DCMAKE_SHARED_LINKER_FLAGS="-L$env_root/lib -Wl,-rpath,$env_root/lib" \
    -DCMAKE_INSTALL_RPATH="$install_root/lib;$env_root/lib" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$install_root" \
    -DCMAKE_PREFIX_PATH="$install_root;$env_root" -DBUILD_TESTING=OFF \
    -DHYDRA_ENABLE_EVAL=OFF -DHYDRA_ENABLE_PYTHON=OFF \
    -DHYDRA_ENABLE_ROS_INSTALL_LAYOUT=OFF \
    > "$build_root/$dep_name.configure.log" 2>&1
  cmake --build "$build_root/$dep_name" -j4 > "$build_root/$dep_name.build.log" 2>&1
  cmake --install "$build_root/$dep_name" > "$build_root/$dep_name.install.log" 2>&1
done
export CMAKE_BUILD_PARALLEL_LEVEL=4
export PIP_CACHE_DIR=/data/cache/pip
export CMAKE_ARGS="-DCMAKE_C_COMPILER=$env_root/bin/x86_64-conda-linux-gnu-gcc -DCMAKE_CXX_COMPILER=$env_root/bin/x86_64-conda-linux-gnu-g++ -DCMAKE_INSTALL_RPATH=$install_root/lib;$env_root/lib"
/data/envs/daaam-python/bin/python -m pip install --no-deps /data/external/Hydra-DAAAM-audit \
  > "$build_root/hydra-python.log" 2>&1
