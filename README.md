<div align="center">

# midnightSLAM

**3D mapping from a handheld phone video: at night, no gimbal, CPU only**

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)
![Compute](https://img.shields.io/badge/compute-CPU%20only-success.svg)
[![Live 3D viewer](https://img.shields.io/badge/live-3D%20viewer-ff6b4a.svg)](https://vickyskarthik.github.io/midnightSLAM/)

<img src="media/demo.gif" alt="Camera view, top-down trajectory and live 3D map, side by side" width="900">

<sub>Camera view (faces and number plates blurred) · trajectory and sparse map · live 3D map</sub>

[**▶ Watch the full demo**](media/midnightslam_demo.mp4) · [**🌐 Explore the map in your browser**](https://vickyskarthik.github.io/midnightSLAM/) · [**Try the 14 s sample**](#quick-start)

</div>

---

## What it is

One command turns a phone video into a camera trajectory, a dense 3D map, a demo video and a web viewer. The night walk shown here was a 94-second recording: the phone was held in hand, with no stabiliser and no motion sensors, and everything runs on a CPU.

<table>
<tr>
<td align="center"><b>~103 m</b><br><sub>path walked</sub></td>
<td align="center"><b>1.5 M</b><br><sub>dense 3D points</sub></td>
<td align="center"><b>94 s</b><br><sub>of handheld video</sub></td>
<td align="center"><b>0</b><br><sub>GPUs</sub></td>
</tr>
</table>

## Quick start

```bash
git clone https://github.com/vickyskarthik/midnightSLAM && cd midnightSLAM
pip install -e .                                   # needs ffmpeg on PATH
midnightslam run sample/parking_14s.mp4 --out runs/sample --config sample/sample.yaml
```

This takes under a minute on a laptop CPU and writes:

| Output | Path |
|---|---|
| Demo video (three panels + final orbit) | `runs/sample/render/demo.mp4` |
| Web viewer (`python -m http.server -d runs/sample/viewer`) | `runs/sample/viewer/index.html` |
| Top-down map | `runs/sample/map/topdown.png` |
| Trajectory (TUM format, metres) | `runs/sample/map/trajectory_tum.txt` |
| Sparse map | `runs/sample/map/sparse_map.ply` |
| What happened: sub-models, gaps, detected failures | `runs/sample/map/summary.json` |
| Dataset for other SLAM tools (EuRoC / TUM) | `runs/sample/dataset/` |

ORB-SLAM3 and dense reconstruction are optional. Build them with `third_party/build_orbslam3.sh` and `third_party/build_openmvs.sh`, then set their paths in the config.

For your own video:

```bash
midnightslam config > my.yaml                      # edit camera height, privacy, tool paths, titles
midnightslam run my_walk.mp4 --out runs/my_walk --config my.yaml
```

## Gallery

<table>
<tr>
<td width="50%"><img src="media/final_map_spin.gif" alt="Orbit around the finished 3D map"><br><sub><b>Final map:</b> one orbit around the full reconstruction</sub></td>
<td width="50%"><img src="media/topdown_map.png" alt="Top-down map coloured by height"><br><sub><b>Top-down map:</b> sparse points coloured by height, with the camera path</sub></td>
</tr>
<tr>
<td><img src="media/live_3d.jpg" alt="Live 3D view of the parking section"><br><sub><b>Live 3D view:</b> dense parking section, with the camera model showing the live frame</sub></td>
<td><img src="media/camera_view.jpg" alt="Camera frame with tracked points"><br><sub><b>Camera view:</b> the same moment, with tracked points</sub></td>
</tr>
</table>

<img src="media/three_panel.jpg" alt="Full demo frame" width="100%">

## How it works

```mermaid
flowchart LR
    A[Phone video] --> P[Privacy<br/>faces, people, plates]
    P --> V[Visual odometry]
    V --> S[Structure from motion<br/>self-calibration]
    S --> V2[Odometry again<br/>calibrated focal]
    V2 --> O[ORB-SLAM3<br/>optional]
    V2 --> M[Stitching<br/>failure check, level, scale]
    O --> M
    M --> D[Dense MVS<br/>optional]
    M --> R[Demo render<br/>+ web viewer]
    D --> R
```

`midnightslam steps` lists the steps. Each one writes to its own folder and is skipped if its output already exists; use `--force` to rerun, or `--from stitch` / `--steps render,viewer` for part of the pipeline.

| Step | What it does |
|---|---|
| `ingest` | reads frame timestamps, size and recording time from the video |
| `privacy` | blurs faces, people and number plates; every later step uses the blurred frames (optional) |
| `export` | upright grayscale frames as a EuRoC / TUM dataset |
| `vo` | keyframe monocular visual odometry: tracking, essential matrix, ground-plane scale |
| `sfm` | COLMAP on the keyframes, self-calibrating the focal length and lens distortion |
| `vo2` | visual odometry again with the calibrated focal length |
| `orbslam` | ORB-SLAM3 monocular run, used as a cross-check and to fill failures (optional) |
| `stitch` | finds where a sub-model lost registration, levels each one on the ground, scales it from the camera height, and joins them, bridging gaps with odometry |
| `topdown` | top-down map image |
| `dense` | OpenMVS multi-view stereo per sub-model, moved into the shared map frame (optional) |
| `render` | 1080p three-panel demo video with a final orbit |
| `viewer` | three.js web viewer of the map |

### Failure detection

A reconstruction can lose registration without reporting it: the path jumps, stretches or freezes while you keep walking. `stitch` compares each sub-model's camera speed with the odometry's. A jump, a freeze, or a 2-second mismatch flags a failure. When ORB-SLAM3 covers the stretch, it decides which side drifted:

- If ORB-SLAM3 agrees with the sub-model, the odometry was wrong and the sub-model is kept.
- Otherwise the sub-model is cut at the failure, and ORB-SLAM3's keyframes and points take over after it.

On the night walk this found the failure at 74.3 s without being told, and the result matched the hand-corrected map to 2 cm median.

## Findings from the night walk

- **Where both trackers worked, they agreed.** COLMAP and ORB-SLAM3 match to about 8 cm after alignment on the overlapping segments. That's agreement between methods, not ground-truth accuracy.
- **Both broke in the same places: the two darkest turns.** There's little texture there, and the camera mostly rotates, so the images alone can't pin down the motion.
- **Scale is approximate.** It comes from an assumed 1.4 m camera height (`camera.height_m`). The three segments independently give walking speeds of 1.07–1.10 m/s.

## Recording kit

`kit/` has everything for a better recording, with the phone's IMU:

| File | Purpose |
|---|---|
| `RECORDING_PROTOCOL.md` | app settings (OpenCamera Sensors), calibration, how to walk |
| `calibrate_camera.py` | checkerboard calibration |
| `ocs_to_euroc.py` | OpenCamera Sensors to EuRoC (images + IMU) |
| `imu_cam_check.py` | camera–IMU time offset and rotation from the data |
| `orbslam3_*.yaml`, `ORBSLAM3_NOTES.md` | ORB-SLAM3 configs and build notes |

## Limitations

- **Monocular, no IMU:** scale comes from the camera-height prior, and the motion model assumes the phone is held upright on level ground.
- **No loop closure:** sub-models are joined in time order, so drift is not corrected when you revisit a place.
- **Portrait framing:** the demo layout is designed for portrait video. Landscape works, letterboxed.
- **Spot-check the privacy step:** review `privacy/detections.json` and the output before sharing.

## Data and privacy

The repository has no raw footage. The `sample/` clip and `media/` come from the anonymised video, with faces, people and number plates blurred. Buildings and the layout of the place are still recognisable.

## Acknowledgements

Built with assistance from [Claude](https://claude.ai) (Anthropic).

Uses [COLMAP](https://colmap.github.io/) / [pycolmap](https://github.com/colmap/pycolmap), [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3), [OpenMVS](https://github.com/cdcseacave/openMVS), [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [open-image-models](https://github.com/ankandrew/open-image-models), [deface](https://github.com/ORB-HD/deface) and [three.js](https://threejs.org/).

## Licence

Apache License 2.0, see [LICENSE](LICENSE).
