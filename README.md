<div align="center">

# midnightSLAM

**3D mapping from a handheld phone video: at night, no gimbal, CPU only**

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)
![Compute](https://img.shields.io/badge/compute-CPU%20only-success.svg)

<img src="media/demo.gif" alt="Camera view, top-down trajectory and live 3D map, side by side" width="900">

<sub>Camera view (faces and number plates blurred) · trajectory and sparse map · live 3D map</sub>

[**▶ Watch the full demo video**](media/midnightslam_demo.mp4)

</div>

---

## What it is

I recorded a 94-second walk on my phone and turned it into a camera trajectory, a dense 3D map and a demo render. The phone was held in hand at night, with no stabiliser and no motion sensors. Everything runs offline on a CPU.

<table>
<tr>
<td align="center"><b>~103 m</b><br><sub>path walked</sub></td>
<td align="center"><b>1.5 M</b><br><sub>dense 3D points</sub></td>
<td align="center"><b>94 s</b><br><sub>of handheld video</sub></td>
<td align="center"><b>0</b><br><sub>GPUs</sub></td>
</tr>
</table>

## Gallery

<table>
<tr>
<td width="50%"><img src="media/final_map_spin.gif" alt="Orbit around the finished 3D map"><br><sub><b>Final map:</b> one orbit around the full reconstruction</sub></td>
<td width="50%"><img src="media/topdown_map.png" alt="Top-down map coloured by height"><br><sub><b>Top-down map:</b> sparse points coloured by height, with the camera path</sub></td>
</tr>
<tr>
<td><img src="media/live_3d.jpg" alt="Live 3D view of the parking section"><br><sub><b>Live 3D view:</b> the dense parking section, with the camera model showing the live frame</sub></td>
<td><img src="media/camera_view.jpg" alt="Camera frame with tracked points"><br><sub><b>Camera view:</b> the same moment, with tracked points</sub></td>
</tr>
</table>

<img src="media/three_panel.jpg" alt="Full demo frame" width="100%">

## How it works

```mermaid
flowchart LR
    A[Phone video] --> B[Quality check<br/>blur, light, features]
    B --> C[Visual odometry<br/>keyframes]
    C --> D[Structure from motion<br/>COLMAP]
    C --> E[ORB-SLAM3<br/>cross-check]
    D --> F[Map stitching<br/>levelling, scale, gap bridging]
    E --> F
    F --> G[Dense MVS<br/>OpenMVS]
    A --> H[Privacy<br/>faces, people, plates]
    G --> I[Demo render<br/>+ web viewers]
    H --> I
```

| Step | Script | What it does |
|---|---|---|
| 1. Data check | `analysis/an.py` | per-frame brightness, blur, feature counts, tracking, loop-closure check |
| 2. Dataset export | `analysis/export.py` | upright grayscale frames + EuRoC / TUM timestamp lists |
| 3. Visual odometry | `odometry/vo2.py` | keyframe monocular VO, ground-plane scale, planar motion |
| 4. Structure from motion | `mapping/sfm.py` | COLMAP sub-models on the keyframes, self-calibrated intrinsics |
| 5. ORB-SLAM3 | `third_party/build_orbslam3.sh` | monocular cross-check, saves every Atlas map with its map points |
| 6. Map stitching | `mapping/merge_map3.py` | levels and scales each segment (1.4 m camera-height prior), splices ORB-SLAM3 where COLMAP lost registration, bridges gaps with VO |
| 7. Top-down map | `mapping/map_png.py` | PNG map coloured by height |
| 8. Dense reconstruction | `dense/` + `third_party/build_openmvs.sh` | OpenMVS on undistorted keyframes, moved into the stitched world frame |
| 9. Privacy | `privacy/` | plate / face / person detection, padded over time, pixelated |
| 10. Demo render | `render/render_demo.py` | 1080p three-panel video + final orbit |
| 11. Web viewers | `viewer/` | three.js point-cloud pages |

## Findings

- **Where both trackers worked, they agreed.** COLMAP and ORB-SLAM3 match to about 8 cm after alignment on the overlapping segments. That's agreement between methods, not ground-truth accuracy.
- **Both broke in the same places: the two darkest turns.** There's little texture, and the camera mostly rotates, so the images alone can't pin down the motion.
- **COLMAP mis-registered the last ~20 s.** ORB-SLAM3 tracked that stretch, so the map uses ORB-SLAM3 there.
- **Scale is approximate.** It comes from an assumed 1.4 m camera height; the three segments independently give walking speeds of 1.05–1.10 m/s.

## Recording kit

`kit/` has everything for a better second recording, with the phone's IMU:

| File | Purpose |
|---|---|
| `RECORDING_PROTOCOL.md` | app settings (OpenCamera Sensors), calibration, how to walk |
| `calibrate_camera.py` | checkerboard calibration |
| `ocs_to_euroc.py` | OpenCamera Sensors to EuRoC (images + IMU) |
| `imu_cam_check.py` | camera–IMU time offset and rotation from the data |
| `orbslam3_*.yaml`, `ORBSLAM3_NOTES.md` | ORB-SLAM3 configs and build notes |

## Getting started

```bash
pip install -r requirements.txt                 # numpy, opencv, pycolmap, ultralytics, ...
bash third_party/build_orbslam3.sh ~/orb         # optional: ORB-SLAM3 (headless)
bash third_party/build_openmvs.sh                # optional: OpenMVS (CPU)
export NW_ROOT=~/nightwalk                       # workspace for data and outputs
```

The scripts were written for one recording and are run step by step, in the order of the table above. Paths come from `NW_ROOT`:

```
$NW_ROOT/vid/in.mp4, vid/ts.csv          source video and per-frame timestamps
$NW_ROOT/work/                           dataset, VO output, stitched map, dense clouds, renders
$NW_ROOT/map/                            COLMAP keyframes and sub-models
$NW_ROOT/orbrun/                         ORB-SLAM3 outputs
$NW_ROOT/dense*/                         OpenMVS working folders
$NW_ROOT/priv/                           detector weights and detections
```

The recording epoch and a few segment-specific frame numbers are hard-coded for this recording.

## Data and privacy

No raw video, frames, detections or map data are in this repository. The media in `media/` comes from the anonymised video, with faces, people and number plates blurred. Anything made from a new recording should go through `privacy/` before it's shared.

## Acknowledgements

Built with assistance from [Claude](https://claude.ai) (Anthropic). Claude helped design the pipeline, write and debug the code, run the experiments, and produce the renders and this documentation.

Uses [COLMAP](https://colmap.github.io/), [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3), [OpenMVS](https://github.com/cdcseacave/openMVS), [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [open-image-models](https://github.com/ankandrew/open-image-models), [deface](https://github.com/ORB-HD/deface) and [three.js](https://threejs.org/).

## Licence

Apache License 2.0, see [LICENSE](LICENSE).
