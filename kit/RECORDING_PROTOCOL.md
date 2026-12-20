# Phone recording protocol for visual-inertial SLAM

Goal: one handheld walk that ORB-SLAM3 (mono-inertial), OpenVINS or VINS-Mono can process, with
metric scale, gravity direction and a loop closure. No gimbal is needed: the gyro measures your hand's
rotation directly, and the estimator uses it instead of trying to remove it.

## 0. One-time setup

1. Install **OpenCamera Sensors** (Android; APK from the GitHub releases of
   MobileRoboticsSkoltech/OpenCamera-Sensors). It records video plus `_gyro.csv`, `_accel.csv` and
   `_timestamps.csv` on the same clock. MARS Logger is an alternative; the converter expects the
   OpenCamera Sensors layout.
2. In the app settings:
   - Camera API: **Camera2**. Check that the preview's timestamp source shows **realtime**
     (if it doesn't, the phone can't sync frames to the IMU and VIO won't work on it).
   - **Video stabilisation: OFF.** **OIS: OFF** if the phone allows it.
   - **Audio: OFF** (audio makes MediaRecorder insert extra frames, which breaks frame/timestamp pairing).
   - Resolution **1920x1080, 30 fps**, fixed (not "auto"/HDR/night mode).
   - Enable gyro + accelerometer logging at the highest rate offered (>= 200 Hz).
3. **Calibrate once** in exactly this mode: print a checkerboard (e.g. 9x6 inner corners, 25 mm squares,
   flat on card), film it for ~60 s moving slowly so it visits the centre, all four corners and the edges at
   several tilts, then run `calibrate_camera.py board.mp4 --cols 9 --rows 6 --square 0.025 --width 540`.
   Aim for RMS < 0.5 px. Re-calibrate if you change resolution, lens or zoom.

## 1. Before each walk

- Daylight or well-lit areas if possible. At night, stay where lights are on and avoid pointing at lamps.
- **Lock exposure and focus** (tap-and-hold in the app) on a mid-brightness area. Auto-exposure jumps
  break feature tracking.
- Hold the phone **upright (portrait), back camera forward**, at chest height. Same orientation for the
  whole walk (the camera-IMU transform in the config assumes this).

## 2. Recording sequence

1. **Start recording, hold still 3 s** (lets the estimator see gravity and the gyro bias).
2. **Excite the IMU 5-10 s**: slowly wave/tilt the phone about all three axes (left-right, up-down, roll)
   and move it ~30 cm side to side, while keeping a textured scene in view. VIO needs this to initialise
   scale and gravity, and `imu_cam_check.py` needs it to verify the camera-IMU rotation.
3. **Walk at a normal, varying pace** - speed changes are fine. Avoid:
   - turning on the spot (pure rotation gives no depth): turn while walking, in an arc;
   - pointing at blank walls, the sky, or straight down at plain asphalt for more than ~1 s;
   - fast whip-pans (rolling-shutter skew + blur).
4. **Revisit a place**: finish at the starting point, facing the same way as at the start, and hold still
   3 s. This gives a loop closure and a "start = end" check of drift.
5. Stop recording. Optional: note any landmark distances you can measure (e.g. pillar spacing) for a
   scale check.

## 3. Processing

Copy `DCIM/OpenCamera/<date>/` from the phone. Check camera-IMU sync and rotation once per phone:

```bash
python3 ocs_to_euroc.py --video VID.mp4 --gyro VID_gyro.csv --accel VID_accel.csv --frames VID_timestamps.csv --out check --width 540
python3 imu_cam_check.py check --fx <fx> --fy <fy> --cx <cx> --cy <cy>
#  -> time offset (should be within a few ms) and camera->IMU rotation (~diag(1,-1,-1))
```

Then keep the three CSVs next to the video with the same name stem and run:

```bash
midnightslam run VID.mp4 --out walk2 --config my.yaml
```

`my.yaml` needs `imu.binary` and `orbslam.vocabulary` (ORB-SLAM3 paths). Add `imu.camera` from `calibrate_camera.py`, and `imu.T_b_c` if `imu_cam_check.py` finds a different camera-to-IMU rotation. The `vio` step converts the recording, runs ORB-SLAM3 monocular-inertial and hands its metric, gravity-aligned trajectory to the stitch step.

To run ORB-SLAM3 by hand instead:

```bash
python3 ocs_to_euroc.py --video VID.mp4 --gyro VID_gyro.csv --accel VID_accel.csv \
    --frames VID_timestamps.csv --out walk2 --width 540
# edit orbslam3_phone_mono_inertial.yaml with the calibration + T_b_c1, then:
./Examples/Monocular-Inertial/mono_inertial_euroc Vocabulary/ORBvoc.txt \
    orbslam3_phone_mono_inertial.yaml walk2 walk2/times.txt walk2_vio
```

## Why each step matters

| Step | Fixes |
|---|---|
| Stabilisation / OIS off | camera parameters stay constant frame to frame |
| Same-clock timestamps, audio off | images and gyro line up (a 20 ms error at 1 rad/s hand rotation = 1.1 deg of wrong orientation) |
| Checkerboard calibration | correct focal length and lens distortion |
| Still + excitation at start | gravity, gyro bias and metric scale initialise |
| Locked exposure | features survive lighting changes |
| End at the start | loop closure removes accumulated drift |
