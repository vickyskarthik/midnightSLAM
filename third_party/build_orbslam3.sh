#!/usr/bin/env bash
# Headless ORB-SLAM3 build for Ubuntu 22.04/24.04 (GCC 11-13, OpenCV 4.x). Usage: bash build_orbslam3.sh [install_dir]
set -e
ROOT=${1:-$HOME/orb}
export CXXFLAGS="-include cstdint -w"
sudo apt-get install -y libeigen3-dev libopencv-dev libglew-dev libboost-serialization-dev libssl-dev \
     libepoxy-dev libgl1-mesa-dev git build-essential cmake
mkdir -p "$ROOT" && cd "$ROOT"
[ -d Pangolin ] || git clone --depth 1 --branch v0.8 https://github.com/stevenlovegrove/Pangolin.git
cd Pangolin && rm -rf build && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_TOOLS=OFF \
  -DBUILD_PANGOLIN_FFMPEG=OFF -DBUILD_PANGOLIN_LIBPNG=OFF -DBUILD_PANGOLIN_LIBJPEG=OFF -DBUILD_PANGOLIN_LIBTIFF=OFF \
  -DBUILD_PANGOLIN_LIBOPENEXR=OFF -DBUILD_PANGOLIN_REALSENSE2=OFF -DBUILD_PANGOLIN_OPENNI2=OFF
make -j"$(nproc)" && sudo make install && sudo ldconfig

cd "$ROOT"
[ -d ORB_SLAM3 ] || git clone --depth 1 https://github.com/UZ-SLAMLab/ORB_SLAM3.git
cd ORB_SLAM3
sed -i 's/-std=c++11/-std=c++14/g; s/CXX_STANDARD 11/CXX_STANDARD 14/g' CMakeLists.txt Thirdparty/*/CMakeLists.txt || true
sed -i 's/find_package(OpenCV 4.4)/find_package(OpenCV 4)/' CMakeLists.txt
sed -i 's/-march=native//g' CMakeLists.txt Thirdparty/*/CMakeLists.txt
# headless examples
sed -i 's/System::MONOCULAR, true)/System::MONOCULAR, false)/' Examples/Monocular/mono_euroc.cc
sed -i 's/ORB_SLAM3::System::MONOCULAR,true)/ORB_SLAM3::System::MONOCULAR,false)/' Examples/Monocular/mono_tum.cc
sed -i 's/ORB_SLAM3::System::MONOCULAR, true/ORB_SLAM3::System::MONOCULAR, false/; s/ORB_SLAM3::System::MONOCULAR,true/ORB_SLAM3::System::MONOCULAR,false/' Examples/Monocular/mono_tum_vi.cc
sed -i 's/ORB_SLAM3::System::IMU_MONOCULAR, true, 0, file_name)/ORB_SLAM3::System::IMU_MONOCULAR, false, 0, file_name)/' Examples/Monocular-Inertial/mono_inertial_tum_vi.cc
sed -i 's/System::IMU_MONOCULAR, true)/System::IMU_MONOCULAR, false)/' Examples/Monocular-Inertial/mono_inertial_euroc.cc
# save every map in the Atlas (not only the biggest)
if ! grep -q SaveAllMapsKeyFrames include/System.h; then
  sed -i '/void SaveKeyFrameTrajectoryEuRoC(const string &filename, Map\* pMap);/a\    void SaveAllMapsKeyFrames(const string &prefix);' include/System.h
  cat >> src/System.cc <<'CPP'

namespace ORB_SLAM3 {
void System::SaveAllMapsKeyFrames(const string &prefix)
{
    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    for (size_t i = 0; i < vpMaps.size(); ++i) {
        if (vpMaps[i]->KeyFramesInMap() < 2) continue;
        SaveKeyFrameTrajectoryEuRoC(prefix + "_map" + to_string(i) + ".txt", vpMaps[i]);
        ofstream f(prefix + "_map" + to_string(i) + "_points.txt");   // map points: ref-keyframe time [s], x y z, observations
        f << fixed << setprecision(6);
        for (MapPoint* pMP : vpMaps[i]->GetAllMapPoints()) {
            if (!pMP || pMP->isBad()) continue;
            Eigen::Vector3f p = pMP->GetWorldPos();
            KeyFrame* pRef = pMP->GetReferenceKeyFrame();
            f << (pRef ? pRef->mTimeStamp : 0.0) << " " << p(0) << " " << p(1) << " " << p(2) << " " << pMP->Observations() << "\n";
        }
        f.close();
    }
}
}
CPP
  sed -i 's#    SLAM.SaveKeyFrameTrajectoryEuRoC(kf_file);#    SLAM.SaveKeyFrameTrajectoryEuRoC(kf_file);\n    SLAM.SaveAllMapsKeyFrames(kf_file);#' \
      Examples/Monocular/mono_euroc.cc Examples/Monocular-Inertial/mono_inertial_euroc.cc \
      Examples/Monocular/mono_tum_vi.cc Examples/Monocular-Inertial/mono_inertial_tum_vi.cc
  sed -i 's#    SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");#    SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");\n    SLAM.SaveAllMapsKeyFrames("KeyFrameTrajectory.txt");#' Examples/Monocular/mono_tum.cc
fi
for d in DBoW2 g2o; do (cd Thirdparty/$d && mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j"$(nproc)"); done
(cd Thirdparty/Sophus && mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF && make -j"$(nproc)") || true
(cd Vocabulary && [ -f ORBvoc.txt ] || tar -xf ORBvoc.txt.tar.gz)
mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j"$(nproc)" mono_euroc mono_tum mono_tum_vi mono_inertial_euroc mono_inertial_tum_vi
echo "Built: $ROOT/ORB_SLAM3/Examples/Monocular/mono_euroc and Monocular-Inertial/mono_inertial_euroc"
