#!/usr/bin/env bash
# ROS-free build attempt of the official DAAAM dependencies. No system installs.
set -euo pipefail
dep_root=/data/external/daaam-deps
build_root=/runs/outdoor-daaam-sam3-20260922/native-build-conda-r3
install_root=/data/daaam-install
env_root=/data/envs/daaam-cpp
mkdir -p "$build_root" "$install_root"
install -D adapters/daaam_transport/libglog.pc "$install_root/lib/pkgconfig/libglog.pc"
export LD_LIBRARY_PATH="$env_root/lib:${LD_LIBRARY_PATH:-}"
export CMAKE_PREFIX_PATH="$install_root:$env_root:${CMAKE_PREFIX_PATH:-}"
export PKG_CONFIG_PATH="$install_root/lib/pkgconfig:$env_root/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
for item in 'config_utilities config_utilities/config_utilities' 'spatial_hash spatial_hash' 'spark_dsg spark_dsg' 'kimera_rpgo kimera_rpgo' 'pose_graph_tools pose_graph_tools/pose_graph_tools' 'kimera_pgmo kimera_pgmo/kimera_pgmo' 'teaserpp teaserpp'; do
  read -r dep_name dep_path <<< "$item"
  printf '%s\n' "Building $dep_name"
  cmake -S "$dep_root/$dep_path" -B "$build_root/$dep_name" \
    -DCMAKE_C_COMPILER="$env_root/bin/x86_64-conda-linux-gnu-gcc" \
    -DCMAKE_CXX_COMPILER="$env_root/bin/x86_64-conda-linux-gnu-g++" \
    -DCMAKE_CXX_FLAGS="-I$env_root/include -include cstdint" \
    -DCMAKE_EXE_LINKER_FLAGS="-L$env_root/lib -Wl,-rpath,$env_root/lib" \
    -DCMAKE_SHARED_LINKER_FLAGS="-L$env_root/lib -Wl,-rpath,$env_root/lib" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$install_root" \
    -DCMAKE_PREFIX_PATH="$install_root;$env_root" -DBUILD_TESTING=OFF \
    -DCONFIG_UTILS_BUILD_DEMOS=OFF -DSPARK_DSG_BUILD_EXAMPLES=OFF \
    -DSPARK_DSG_BUILD_PYTHON=ON -DKIMERA_RPGO_BUILD_PYTHON_BINDINGS=OFF \
    -DBUILD_TEASER_PYTHON=OFF -DBUILD_TEASER_TESTS=OFF \
    -DPython_EXECUTABLE=/data/envs/sam3/bin/python \
    -DPYTHON_EXECUTABLE=/data/envs/sam3/bin/python \
    > "$build_root/$dep_name.configure.log" 2>&1
  cmake --build "$build_root/$dep_name" -j4 > "$build_root/$dep_name.build.log" 2>&1
  cmake --install "$build_root/$dep_name" > "$build_root/$dep_name.install.log" 2>&1
done
