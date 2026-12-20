#!/usr/bin/env bash
# CPU-only OpenMVS v2.3.0 build (InterfaceCOLMAP + DensifyPointCloud) for Ubuntu 22.04/24.04.
# Usage: bash build_openmvs.sh [install_dir]      -> binaries in install_dir/build/bin (set dense.openmvs_bin to it)
set -e
ROOT=${1:-$HOME/mvs}
# Ubuntu's default _FORTIFY_SOURCE aborts DensifyPointCloud with "buffer overflow detected"
export CXXFLAGS="-U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0" CFLAGS="-U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0"
sudo apt-get install -y libboost-iostreams-dev libboost-program-options-dev libboost-system-dev libboost-serialization-dev \
  libcgal-dev libjpeg-dev libpng-dev libtiff-dev libglu1-mesa-dev libopencv-dev libeigen3-dev cmake git build-essential
mkdir -p "$ROOT" && cd "$ROOT"
[ -d vcglib ] || git clone --depth 1 https://github.com/cdcseacave/VCG.git vcglib
[ -d openMVS ] || git clone --depth 1 --branch v2.3.0 https://github.com/cdcseacave/openMVS.git
rm -rf build && mkdir build && cd build
cmake ../openMVS -DCMAKE_BUILD_TYPE=Release -DVCG_ROOT="$ROOT/vcglib" -DOpenMVS_USE_CUDA=OFF \
  -DOpenMVS_USE_PYTHON=OFF -DOpenMVS_BUILD_VIEWER=OFF -DOpenMVS_USE_BREAKPAD=OFF
make -j"$(nproc)" InterfaceCOLMAP DensifyPointCloud
echo "Built: $ROOT/build/bin  (set dense.openmvs_bin to this folder)"
