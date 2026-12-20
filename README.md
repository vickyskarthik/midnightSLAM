# midnightSLAM

Phone night-walk mapping.

Turning a 94 s handheld phone video (night, no gimbal, no IMU) into a camera trajectory, a sparse and dense
3D map, an anonymised video, and a three-panel demo render. Everything runs on CPU.

Research code: the scripts were written for one recording and run step by step. They are kept close to what
was actually run, with paths taken from `NW_ROOT` (see [Workspace layout](#workspace-layout)).

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Data check | `analysis/an.py` | per-frame brightness, blur, feature counts, KLT tracking, loop-closure check |
| 2. Dataset export | `analysis/export.py` | upright grayscale frames + EuRoC / TUM timestamp lists |
| 3. Visual odometry | `odometry/vo2.py` | keyframe monocular VO (KLT + essential matrix), ground-plane scale, planar motion |
| 4. Structure from motion | `mapping/sfm.py` | COLMAP sub-models on the VO keyframes (self-calibrated intrinsics) |
| 5. ORB-SLAM3 (cross-check) | `third_party/build_orbslam3.sh`, `kit/orbslam3_nightwalk_mono.yaml` | monocular trajectory + map points per Atlas map |
| 6. Map stitching | `mapping/merge_map3.py` | levels and scales each sub-model (1.4 m camera-height prior), splices ORB-SLAM3 where COLMAP lost registration, bridges gaps with VO; saves per-model transforms |
| 7. Top-down map | `mapping/map_png.py` | PNG map coloured by height |
| 8. Dense reconstruction | `third_party/build_openmvs.sh`, `dense/dense_seg.sh`, `dense/dense_world2.py` | OpenMVS on undistorted keyframes, moved into the stitched world frame |
| 9. Privacy | `privacy/det.py`, `privacy/anon.py`, `privacy/crops.py` | plate / face / person detection, temporally padded pixelation, review crop sheets |
| 10. Demo render | `render/render_demo.py` | 1080p: camera, top-down trajectory + map, live 3D chase view, final orbit |
| 11. Web viewers | `viewer/` | three.js point-cloud pages |

## Phone recording kit (`kit/`)

For the next recording, with IMU:

- `RECORDING_PROTOCOL.md`: app settings (OpenCamera Sensors), calibration, and how to walk.
- `calibrate_camera.py`: checkerboard calibration.
- `ocs_to_euroc.py`: OpenCamera Sensors to EuRoC (images + IMU).
- `imu_cam_check.py`: camera-IMU time offset and rotation from the data.
- ORB-SLAM3 configs (mono, mono-inertial) and `ORBSLAM3_NOTES.md` (build fixes, save-all-maps patch).

## Results on the night walk

- ~103 m path, about 1.0-1.1 m/s, in three reconstructed segments.
- 7k sparse points and 1.5M dense points.
- Where COLMAP and ORB-SLAM3 both tracked, they agree to about 8 cm after Sim3 alignment. This is agreement between two methods, not accuracy against ground truth.
- Both methods lost tracking at the same two dark turns, where there is little texture and mostly rotation. COLMAP also mis-registered the last ~20 s, and ORB-SLAM3 is used there instead.
- Scale is approximate: it comes from an assumed 1.4 m camera height.

## Workspace layout

Set `NW_ROOT` to the workspace folder (default `./workspace`). The scripts expect:

```
$NW_ROOT/vid/in.mp4, vid/ts.csv          source video, per-frame timestamps (ffprobe pts_time)
$NW_ROOT/work/                           exported dataset, VO json, stitched map (map3.npz, map3_tf.pkl), dense npz, renders
$NW_ROOT/map/images, map/sparse/{0,1,2}   COLMAP keyframes and sub-models
$NW_ROOT/orbrun/                         ORB-SLAM3 outputs (kf_*_map*.txt, *_points.txt)
$NW_ROOT/dense*/                         OpenMVS working folders
$NW_ROOT/priv/                           detector weights (yolo11n.pt) and detections
$NW_ROOT/mvs/, orb/                      third-party builds
```

The recording epoch (1797692925) and a few segment-specific frame numbers are hard-coded for this recording.

## Requirements

Python 3.10+, `pip install -r requirements.txt`, ffmpeg. COLMAP comes through pycolmap. ORB-SLAM3 and OpenMVS
are built from source with the scripts in `third_party/` (Ubuntu 22.04/24.04, GCC 13 fixes included).

## Data and privacy

No video, frames, detections or map data are in this repository. The recording shows a residential area.
Anything derived from it should go through `privacy/` (faces, people, number plates) before sharing. Even then,
the location itself may be identifiable.

## Licence

Apache License 2.0, see [LICENSE](LICENSE).
