set -e
export DEBIAN_FRONTEND=noninteractive
apt-get install -y -qq libboost-iostreams-dev libboost-program-options-dev libboost-system-dev libboost-serialization-dev \
  libcgal-dev libjpeg-dev libpng-dev libtiff-dev libglu1-mesa-dev libopencv-dev libeigen3-dev >/dev/null
mkdir -p ${NW_ROOT:-$PWD/workspace}/mvs && cd ${NW_ROOT:-$PWD/workspace}/mvs
[ -d vcglib ] || git clone -q --depth 1 https://github.com/cdcseacave/VCG.git vcglib
[ -d openMVS ] || git clone -q --depth 1 --branch v2.3.0 https://github.com/cdcseacave/openMVS.git
mkdir -p build && cd build
cmake ../openMVS -DCMAKE_BUILD_TYPE=Release -DVCG_ROOT=${NW_ROOT:-$PWD/workspace}/mvs/vcglib -DOpenMVS_USE_CUDA=OFF \
  -DOpenMVS_USE_PYTHON=OFF -DOpenMVS_BUILD_VIEWER=OFF -DOpenMVS_USE_BREAKPAD=OFF > cmake.log 2>&1 || { tail -30 cmake.log; exit 1; }
make -j2 InterfaceCOLMAP DensifyPointCloud 2>&1 | grep -E " error |Error " | head -20
ls -la bin/ && echo MVS_OK
