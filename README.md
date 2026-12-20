<div align="center">

# midnightSLAM

**3D mapping from a handheld phone video: at night, no gimbal, CPU only**

[![CI](https://github.com/vickyskarthik/midnightSLAM/actions/workflows/ci.yml/badge.svg)](https://github.com/vickyskarthik/midnightSLAM/actions/workflows/ci.yml)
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

The keyframe tracker is midnightSLAM's own (`tracker.backend: own`), so nothing else needs building. Dense reconstruction is optional: build OpenMVS with `third_party/build_openmvs.sh` and set `dense.openmvs_bin`. You can also switch the tracker to ORB-SLAM3 (`third_party/build_orbslam3.sh`, `tracker.backend: orbslam3`), which is currently more accurate.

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
    V2 --> O[Keyframe tracker<br/>own or ORB-SLAM3]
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
| `track` | keyframe tracker: midnightSLAM's own, or ORB-SLAM3; used as a cross-check and to fill failures |
| `stitch` | finds where a sub-model lost registration, levels each one on the ground, scales it from the camera height, and joins them, bridging gaps with odometry |
| `topdown` | top-down map image |
| `dense` | OpenMVS multi-view stereo per sub-model, moved into the shared map frame (optional) |
| `render` | 1080p three-panel demo video with a final orbit |
| `viewer` | three.js web viewer of the map |

### Failure detection

A reconstruction can lose registration without reporting it: the path jumps, stretches or freezes while you keep walking. `stitch` compares each sub-model's camera speed with the odometry's. A jump, a freeze, or a 2-second mismatch flags a failure. When the keyframe tracker covers the stretch, it decides which side drifted:

- If the tracker agrees with the sub-model, the odometry was wrong and the sub-model is kept.
- Otherwise the sub-model is cut at the failure, and the tracker's keyframes and points take over after it, but only if they fit the sub-model's last stretch to within one keyframe step.

On the night walk with ORB-SLAM3, this found the failure at 74.3 s without being told, and the result matched the hand-corrected map to 2 cm median.

### The tracker

`midnightslam/tracker.py` is a monocular keyframe tracker written for this project, so the pipeline doesn't depend on ORB-SLAM3:

- **Initialisation:** essential matrix and triangulation once tracks have moved 40 px.
- **Tracking:** KLT tracks matched to map points, then PnP RANSAC with LM refinement.
- **Re-finding points:** map points that lost their track are re-attached by projecting them and matching ORB descriptors.
- **Keyframes:** triangulated against the keyframe where each track started (3 px reprojection gate). Points under 1.5° of parallax are used for tracking but kept out of optimisation until a later keyframe gives them more parallax.
- **Optimisation:** local bundle adjustment over the 10 keyframes that share the most points with the newest one, with 10 more held fixed as anchors (Huber loss, sparse Jacobian), plus one full pass per map at the end. Corners are refined to subpixel accuracy when a keyframe is added.
- **Tracking loss:** for 2 s the tracker tries to relocalise, matching ORB descriptors of the current frame against the lost map and solving PnP. A relocalised pose is accepted only if it's reachable from the last good one, given the recent walking speed and how fast a hand can turn the phone. Otherwise a new map starts.
- **Map merging:** after tracking, neighbouring maps that share points are joined with a similarity transform found by RANSAC.
- **Scale correction:** a single camera can't measure scale, so it slowly drifts. After tracking, a ground plane is fitted under each keyframe and the trajectory is rescaled so the camera height above the ground stays constant (the phone was held at a steady height).

It writes the same files as ORB-SLAM3, so the two can be swapped in the config. Compared with COLMAP, aligned by a similarity transform (agreement between methods, not ground truth):

| Clip | Tracker | Time tracked | Maps | Trajectory RMSE |
|---|---|---|---|---|
| 14 s sample | midnightSLAM v1 | 13.0 s | 1 | 23 cm (2.5 %) |
| 14 s sample | midnightSLAM v3 | 13.0 s | 1 | 11 cm (1.2 %) |
| 14 s sample | ORB-SLAM3 | 13.9 s | 1 | 3 cm (0.3 %) |
| Night walk, parking (34 m) | midnightSLAM v1 | 72 of 94 s overall | 16 | 3.2 m (9.5 %) |
| Night walk, parking (42 m) | midnightSLAM v3 | 83 of 94 s overall | 9 | 29 cm (0.7 %) |
| Night walk, start (7 m) | midnightSLAM v3 | | | 22 cm (3.3 %) |
| Night walk, 65-74 s (10 m) | midnightSLAM v3 | | | 34 cm (3.3 %) |
| Night walk, parking (38 m) | ORB-SLAM3 | 80 of 94 s overall | 3 | 7 cm (0.2 %) |

What moved the numbers, measured on the night walk:

- **Triangulation gate, 2 px → 3 px:** the biggest single gain. A quarter of new points were being rejected, which starved the map of points, so tracking kept failing. Parking error fell from 2.1 % to 0.7 %, and the start of the walk from 12.5 % to 3.3 %. Sensitivity to the guessed focal length also dropped: across focal ratios 0.86-0.98, sample errors now range 10-18 cm instead of 18-62 cm.
- **Relocalisation:** 25 maps → 8-9.
- **Ground-height scale correction:** on the last 19 s, error against ORB-SLAM3 is 4.4 %, against 16 % without it.
- **What didn't help:** covisibility BA on its own, a ground-height term inside BA (`ground_weight`, off), discarding or clipping large scale corrections (`scale_height_gate`, `scale_clip`, off), more features, and a lower PnP inlier threshold.
- **Bridging thin-map stretches didn't help either.** When PnP runs out of map points, `bridge_s` estimates motion from all tracked corners with an essential matrix and adds a keyframe to refill the map. It joined the first 12 s into one map, but cost elsewhere: 11-13 maps and 1.2-5.3 % on the parking stretch, against 9 maps and 0.7 % without it. It is off by default.
- **Map merging doesn't fire on this walk.** Tracking is lost exactly when the map has run out of points, so neighbouring maps share almost no structure. The stitch step still bridges those gaps using ground height and motion.
- **Loop closure isn't implemented yet.** The walk never returns within 11 m of an earlier spot, so it couldn't be tested here.

Run `python -m midnightslam.bench WORKSPACE track orb` to reproduce the numbers.

#### Benchmark on public datasets (ground truth)

`midnightslam.dataset_bench` runs the tracker on a TUM RGB-D or EuRoC MAV sequence. It reports absolute trajectory error after similarity alignment (the usual measure for a single camera) and how much of the sequence was tracked:

```bash
python -m midnightslam.dataset_bench ~/data/rgbd_dataset_freiburg1_xyz
python -m midnightslam.dataset_bench ~/data/MH_01_easy --width 640 --compare orbslam3_MH01.txt --out mh01.json
```

TUM camera intrinsics and distortion are built in and picked from the folder name; EuRoC's are read from `sensor.yaml`. `--compare` scores another trajectory (TUM format) the same way, for example ORB-SLAM3's output on the same sequence. Ground-height scale correction is off by default here, because these cameras aren't held at a steady height looking forward.

Results on three TUM RGB-D sequences (640x480, handheld; ATE after similarity alignment, per map; ORB-SLAM3 monocular with its stock `TUM1.yaml`, run on the same machine):

| Sequence | Length | midnightSLAM (default) | midnightSLAM, `--config indoor` | ORB-SLAM3 |
|---|---|---|---|---|
| fr1_xyz | 27 s | 2 maps: 9.3, 2.6 cm | 1 map: 5.1 cm | 1 map: 0.7-1.0 cm (3 runs) |
| fr1_desk | 20 s | 3 maps: 26.7, 2.3, 50.2 cm | 3 maps, 9.2 cm (time-weighted) | 1 map: 2.3 cm |
| fr1_room | 45 s | 4 maps, 40.6 cm (time-weighted) | 6 maps, 37.1 cm (time-weighted) | 3 maps: 0.4-12.5 cm |
| Night walk (vs COLMAP) | 94 s | 9 maps, parking 0.7 % | | 3 maps, parking 0.2 % |

ORB-SLAM3 is still roughly 5-10x more accurate and keeps maps far longer. What the numbers showed:

- **Scale drift is the main failure.** On fr1_xyz the default's first map shrinks to 0.44 of the true scale by 10 s, and then tracking breaks.
- **On fr1_desk the cause was traced to fast panning.** Well-triangulated points drop to 10-30 per frame, PnP falls back on low-parallax points whose depths are biased, and the scale collapses within 2 s.
- **Local-map tracking and keyframe culling (in the `indoor` preset).** Every second frame, points of the covisible keyframes are projected into the image and matched, so each point keeps being observed for as long as it is in view. Keyframes whose points are 90 % covered by three others are dropped, so the optimisation window spans more motion.
- **fr1_room losses all happen in fast turns (40-77 deg/s)**, where too few well-triangulated points remain for PnP. Retrying PnP with all points (`pnp_weak_fallback`, on by default) cuts fr1_room from 10 maps to 6. The longer maps then show their drift; fr1_room is a loop, which is what loop closure would correct.
- **The `indoor` preset** also changes three earlier settings: pose comes from well-triangulated points down to 15 of them, low-parallax points are refined in bundle adjustment once three keyframes see them, and lost map points are searched at the same kind of corner they were described at. That last change alone doubled how often lost points are found again.
- **The default stays tuned for the night walk**, because the preset makes it slightly worse there.
- **Wider keyframe spacing (`kf_min_frames: 6`)** gives fr1_xyz one map at 4.7 cm, but hurts the night walk. Results are also sensitive to these settings, a sign the tracker is still fragile.

Reproduce: `python -m midnightslam.dataset_bench SEQUENCE [--config indoor]`.

#### Tests

`pytest tests` runs geometry unit tests and a full end-to-end run on the sample clip (about a minute). CI runs both on every push.

Planned next:

1. Keep map points alive across many keyframes (longer observation chains are what hold ORB-SLAM3's scale), and pick the keyframe spacing from the motion rather than a fixed frame count.
2. Loop closure with pose-graph optimisation, tested on a walk that returns to its start.
3. Fewer tracking losses in forward motion: low-parallax points as bearing-only constraints inside bundle adjustment (simple essential-matrix bridging was tried and measured worse).
4. IMU preintegration, which removes the scale problem outright.
5. A C++ core with analytic Jacobians.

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

Uses [COLMAP](https://colmap.github.io/) / [pycolmap](https://github.com/colmap/pycolmap), [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) (optional backend and benchmark), [OpenMVS](https://github.com/cdcseacave/openMVS), [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [open-image-models](https://github.com/ankandrew/open-image-models), [deface](https://github.com/ORB-HD/deface) and [three.js](https://threejs.org/).

## Licence

Apache License 2.0, see [LICENSE](LICENSE).
