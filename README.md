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

It writes the same files as ORB-SLAM3, so the two can be swapped in the config.

#### How good is it? (audited)

An independent adversarial review of these benchmarks found two problems with the earlier numbers.

- **Results are chaotic.** Starting the same sequence one or two frames later changes the error several-fold, so single runs can't rank settings. Every number below is therefore the median, with the range in brackets, over 5 runs starting at frames 0-4.
- **Splitting a trajectory flatters it.** Each map gets its own similarity alignment, so cutting a trajectory into pieces lowers its error on its own. Maps shorter than 2 s are therefore not scored, and coverage and map count are given next to the error.

ATE in cm against TUM ground truth, keyframes only, from `python -m midnightslam.dataset_bench SEQUENCE [--config indoor]`. ORB-SLAM3 is monocular with its stock `TUM1.yaml`, run from the same start frames; its exported maps that overlap a longer map are removed.

| Sequence | midnightSLAM default | midnightSLAM `indoor` | ORB-SLAM3 |
|---|---|---|---|
| *tuning set* | | | |
| fr1_xyz (27 s) | 8.8 [5.8-15.9], 1 map, 100 % | 5.0 [3.6-6.2], 1 map, 99 % | 1.0 [0.9-1.1], 1 map, 99 % |
| fr1_desk (20 s) | 36.5 [11.1-43.2], 2 maps, 99 % | 32.6 [9.6-43.8], 2 maps, 97 % | 1.6 [1.3-4.7], 1 map, 95 % |
| fr1_room (45 s) | 32.0 [29.7-40.6], 5 maps, 99 % | 33.0 [24.6-53.7], 4 maps, 95 % | 7.4 [2.2-32.1], 1 map, 89 % |
| *held out (never used for tuning)* | | | |
| fr1_desk2 (25 s) | 28.6 [17.0-39.5], 3 maps, 73 % | 23.8 [16.8-37.7], 4 maps, 84 % | 31.8 [3.1-40.9], 1 map, 66 % |
| fr1_plant (40 s) | 28.8 [21.0-43.8], 3 maps, 99 % | 13.5 [9.1-38.7], 3 maps, 99 % | 9.5 [3.9-27.8], 1 map, 99 % |

What this does and doesn't show:

- **ORB-SLAM3 is much better.** It is 5-20x more accurate on fr1_xyz and fr1_desk, and it keeps a single map where midnightSLAM breaks into 2-5 pieces. Because midnightSLAM is scored per piece, the real gap is larger than the per-map error suggests.
- **fr1_desk2 is hard for both.** ORB-SLAM3 also varies a lot from run to run on fr1_room, desk2 and plant.
- **The `indoor` preset helps on fr1_xyz.** It is ahead on held-out fr1_plant (median 13.5 vs 28.8 cm, but the ranges overlap). It is no different on fr1_desk and fr1_room. It was tuned on the tuning set, which is why fr1_desk2 and fr1_plant are reported separately.
- **Scale drift is the dominant failure.** On fr1_xyz, a default run's scale shrinks to 0.44 of the truth within 10 s. On one fr1_desk run, the scale collapses within 2 s once well-triangulated points run out during fast panning. That mechanism was confirmed in that run but not shown to hold across runs.
- **The night walk can't be checked against ground truth.** Against COLMAP, the default gives median 2.9 % [2.1-4.3] of path length over the scored segments, with the best segment at 1.4 % [0.9-1.7], 7 maps [6-8] and 73 s tracked. Using a 2 px instead of a 3 px triangulation gate gives 2.7 % [2.1-4.5]: no measurable difference. This comparison is also partly circular, because the tracker uses COLMAP's focal length. The single-run figures previously reported here (0.7 %, "the biggest single gain") did not survive repeated runs.

Settings that were tried and left off by default, judged only from single runs, so not conclusive either way:

- covisibility BA on its own
- a ground-height term in BA (`ground_weight`)
- gating or clipping scale corrections (`scale_height_gate`, `scale_clip`)
- essential-matrix bridging (`bridge_s`)
- wider keyframe spacing (`kf_min_frames`)

Fixes for the review's findings, measured on the tuning set over 5 start offsets (median 3 s window error averaged over fr1_xyz/desk/room; lower is better; baseline 4.38 cm, mean ATE 25.8 cm). All are left off by default:

| Change | 3 s windows | ATE | Result |
|---|---|---|---|
| Remove only the bad observation in BA (`ba_drop_obs`) | 6.46 cm | 29.1 cm | worse (fr1_desk) |
| Oriented descriptors (`oriented_desc`) | 4.59 cm | 23.1 cm | within noise |
| Multi-view triangulation (`tri_multiview`) | 5.05 cm | 25.9 cm | worse |

None of these targeted fixes moves the result beyond run-to-run noise. The limit looks structural: KLT tracks with descriptors bolted on, rather than features matched against the map every frame. `dataset_bench` also reports a 3 s window error: each 3 s window inside a map is aligned on its own, so splitting a trajectory cannot lower it.

Known weaknesses the review identified:

- **The tracking descriptors aren't invariant.** They are ORB at a fixed size without orientation, so they don't survive rotation or scale change.
- **Map points are lost too easily.** A point is deleted when any single observation is off, and it is triangulated from only two views.
- **Nothing tidies the map.** Duplicate points aren't fused, and there is no motion-only BA.
- **Culled keyframes linger.** Triangulation can still anchor on a keyframe that culling removed.

Loop closure is on the `loop-closure-wip` branch and doesn't work yet; see the notes there.

#### Tests

`pytest tests` runs geometry unit tests, map-bookkeeping regression tests and a full end-to-end run on the sample clip (about a minute). That run must track at least 80 % of the clip and agree with COLMAP to within 5 % of path length. CI runs all of them on every push.

Planned next, in this order. Each change is accepted only if it beats the run-to-run range above on the tuning set, and it is then reported on the held-out set.

1. Keep map points alive: oriented multi-scale descriptors, drop single bad observations instead of whole points, multi-view triangulation, point fusion, motion-only BA, and re-anchoring when keyframes are culled.
2. Loop closure on top of that (see the `loop-closure-wip` branch).
3. Validate the IMU path (above) on TUM-VI and on a phone recording.

## Findings from the night walk

- **Where both trackers worked, they agreed.** COLMAP and ORB-SLAM3 match to about 8 cm after alignment on the overlapping segments. That's agreement between methods, not ground-truth accuracy.
- **Both broke in the same places: the two darkest turns.** There's little texture there, and the camera mostly rotates, so the images alone can't pin down the motion.
- **Scale is approximate.** It comes from an assumed 1.4 m camera height (`camera.height_m`). The three segments independently give walking speeds of 1.07–1.10 m/s.

## Using the phone's IMU

A single camera can't measure scale, and that's the tracker's main failure (see the benchmarks above). The phone's IMU measures it directly. If an [OpenCamera Sensors](https://github.com/MobileRoboticsSkoltech/OpenCamera-Sensors) recording comes with the video (`VID_gyro.csv`, `VID_accel.csv` and `VID_timestamps.csv` next to `VID.mp4`), `midnightslam run VID.mp4` adds a `vio` step:

1. converts the recording to EuRoC layout (frames on the IMU clock);
2. runs ORB-SLAM3 monocular-inertial (`imu.binary`: `mono_inertial_euroc`, built by `third_party/build_orbslam3.sh`);
3. maps its keyframes back onto the video timeline.

The stitch step then takes scale and gravity from that metric trajectory wherever it overlaps a COLMAP sub-model, instead of assuming a 1.4 m camera height. The rotation between the two is averaged from the camera and IMU attitudes rather than fitted from positions, so it also works on a straight walk. The spread of those per-camera estimates checks the camera-to-IMU rotation (`imu.T_b_c`): a sub-model is not levelled from the IMU if they disagree by more than 5°. Without an IMU recording, the step is skipped and nothing changes.

Status: the conversion and levelling are covered by tests with synthetic data. This hasn't yet been run on a real phone recording with IMU, or on a public camera+IMU dataset with ground truth.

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
