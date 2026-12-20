# ORB-SLAM3 build notes (Ubuntu 24.04, GCC 13, OpenCV 4.6)

`build_orbslam3.sh [install_dir]` builds Pangolin v0.8 + ORB-SLAM3 (main branch) headless and applies all of the following, including the save-all-maps patch:

- `CXXFLAGS="-include cstdint"`: Pangolin 0.8 and ORB-SLAM3 miss `<cstdint>` under GCC 13.
- `-std=c++11` -> `-std=c++14`; `find_package(OpenCV 4.4)` -> `find_package(OpenCV 4)`; `-march=native` removed.
- Viewer disabled in `mono_euroc.cc` / `mono_inertial_euroc.cc` (last `System(...)` argument `true` -> `false`).

Save-all-maps patch (applied by the script; it also writes each map's points to `*_mapN_points.txt`, which `midnightslam` uses for splicing). Keyframe part, for reference:

```cpp
// include/System.h, after SaveKeyFrameTrajectoryEuRoC(const string&, Map*)
void SaveAllMapsKeyFrames(const string &prefix);

// src/System.cc (append)
namespace ORB_SLAM3 {
void System::SaveAllMapsKeyFrames(const string &prefix) {
    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    for (size_t i = 0; i < vpMaps.size(); ++i) {
        if (vpMaps[i]->KeyFramesInMap() < 2) continue;
        SaveKeyFrameTrajectoryEuRoC(prefix + "_map" + to_string(i) + ".txt", vpMaps[i]);
    }
}}

// Examples/*/mono*_euroc.cc, after SLAM.SaveKeyFrameTrajectoryEuRoC(kf_file);
SLAM.SaveAllMapsKeyFrames(kf_file);
```

Night-walk result (monocular, `orbslam3_nightwalk_mono.yaml`): 3 maps covering 4.5-19.9 s, 27.1-60.4 s
and 65.7-94.4 s (77 of 94 s). Tracking is lost at the two dark turns, the same places COLMAP split.
Each map has its own arbitrary scale (monocular), so maps can't be joined without IMU or a prior.
