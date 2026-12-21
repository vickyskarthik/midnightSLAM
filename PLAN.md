# midnightSLAM plan

## Goal

Two tracks, each with its own success criteria:

- **Track A: a dependable tool.** Turn a handheld phone video, with the phone's IMU when available, into a metric-scale 3D map that someone else can install and run. It is built on proven components (COLMAP, ORB-SLAM3, OpenMVS).
- **Track B: our own SLAM.** Build a monocular (later visual-inertial) tracker that is competitive with ORB-SLAM3 on public benchmarks. It is measured against Track A's ORB-SLAM3 baseline, and it plugs into the same pipeline (`tracker.backend: own`).

Track A has priority, starting with A0: making the existing night-walk video work camera-only. The IMU (A1, A2) helps future recordings, not this one. Track B is worked on when A is blocked, and B1 (rotation) is shared with A0.

## Rules for every change

1. **No claim without the benchmark.** Each number in the README or a post comes from `dataset_bench` or `tests/`: the median and range over at least 5 start frames, with coverage and map count next to the error.
2. **Tune on one set, report on another.** The tuning set is TUM fr1_xyz, fr1_desk and fr1_room. The held-out set is fr1_desk2, fr1_plant and the TUM-VI sequences we don't tune on. A change counts only if it beats the run-to-run range on the tuning set; it is then reported on the held-out set.
3. **Test the unit first.** A new behaviour gets a synthetic test that isolates it (`tests/synthetic.py`) before it gets a dataset run.
4. **Timebox, with a go/no-go.** Each milestone has a time budget. If its exit criteria aren't met within the budget, stop, write down what was learned in `benchmarks/`, and decide explicitly: retry with a different approach, re-scope, or drop.
5. **Failed experiments stay off.** Options that didn't help are off by default and documented, and get removed at the next release.

## Track A: dependable tool

| # | Milestone | Exit criteria | Budget | Status |
|---|---|---|---|---|
| A0 | **The night walk, camera only** (the project's own dataset; it has no IMU) | Both trackers break in the same two places. At 20-25 s, 36 % of pixels are near-black and sensor noise and compression create corners that don't persist. At 60-65 s, a 19 deg/s street-corner turn. Approaches, each tested first on a synthetic test that reproduces the cause: low-light preprocessing (denoise + CLAHE/gamma) and rejecting low-contrast corners in dark areas, for both ORB-SLAM3 and our tracker; then B1's rotation handling. Exit, over 5 start frames: ORB-SLAM3 or our tracker covers ≥ 95 % of the walk in ≤ 2 maps, with no loss at 20-25 s or 60-65 s; error against COLMAP no worse than today (median 2.9 % for our tracker). | 3 sessions | not started; current priority |
| A1 | Validate visual-inertial tracking on TUM-VI | ORB-SLAM3 monocular-inertial on TUM-VI room sequences (3 runs each): median ATE ≤ 5 cm and scale error < 3 %, against camera-only on the same data. The `vio` step + stitch reproduce the same scale and gravity on a TUM-VI sequence. | 1 session | blocked: needs `cdn2.vision.in.tum.de` allowed |
| A2 | First phone recording end to end | One Open Camera Sensors walk (Android, protocol in `kit/`), about 2 min, returning to its start. Exit: IMU initialises; one map covers ≥ 90 % of the walk; scale error ≤ 3 % against a measured distance (tape or a known landmark spacing); the start and end positions agree within 1 % of path length. | 1-2 sessions after the recording | waiting for a recording |
| A3 | Easy install | Docker image with ORB-SLAM3 + OpenMVS; `docker run` on the sample finishes in < 15 min on a laptop CPU. The sample clip gets IMU CSVs, so CI runs the IMU path. A config check fails early on missing paths or calibration. | 2 sessions | not started |
| A4 | Release 2.0 | IMU mode documented as the recommended mode, with A1/A2 results in the README. Rejected options removed. CHANGELOG. Tagged release. | 1 session | not started |

## Track B: our own SLAM

Baseline to beat: ORB-SLAM3 from the same start frames, scored the same way (`benchmarks/2026-12-20/results.json`).

| # | Milestone | Exit criteria | Budget | Status |
|---|---|---|---|---|
| B0 | Measurement in place | Ground-truth benchmark with offsets and held-out data; synthetic test suite; CI. | - | done |
| B1 | Survive rotation-dominant motion | The fast-pan synthetic test (currently a strict xfail) passes. TUM tuning set: median coverage ≥ 95 % in 1 map (2 on fr1_room), with no other synthetic test regressing. Approach: estimate rotation from all tracks when parallax is low, and hold keyframe insertion until there is baseline. | 3 sessions | not started |
| B2 | Map-based tracking front end | ORB features every frame, matching against the local map, motion-only BA, point fusion. Exit: median ATE within 2x of ORB-SLAM3 on the tuning set and no worse on held-out data, with 3 s window error and coverage at least as good as B1. | 5 sessions | not started |
| B3 | Loop closure | Place recognition plus a Sim3 pose graph (start from the `loop-closure-wip` branch). Exit: fr1_room in one map, ATE within 2x of ORB-SLAM3; a synthetic loop sequence closes to < 1 % drift. | 4 sessions | not started; depends on B2 |
| B4 | Visual-inertial (stretch) | IMU preintegration in our tracker. Exit: within 2x of ORB-SLAM3 monocular-inertial on TUM-VI (A1's numbers). | open | depends on A1, B2 |

**Go/no-go for Track B.** If B1 or B2 misses its exit criteria within twice its budget, stop extending this tracker. Write up the findings, and decide whether B continues as a learning project only, with no accuracy claims.

## Non-goals (for now)

- Real-time tracking or running on the phone.
- A GPU path (Gaussian splatting, learned features) until a GPU is available.
- iOS recording. The kit targets Android / Open Camera Sensors.
- Multi-session maps or relocalising across separate recordings.
- Our own dense reconstruction. OpenMVS stays.

## Next actions

1. A0: synthetic tests for dark, noisy regions; then low-light preprocessing on the night walk for both trackers.
2. B1 (rotation-dominant motion), which A0's 60-65 s break also needs.
3. A1 as soon as `cdn2.vision.in.tum.de` is allowed; A2 once a phone recording with IMU is available.
