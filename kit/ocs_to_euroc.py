#!/usr/bin/env python3
"""
Convert an OpenCamera Sensors recording (video + IMU CSVs) into a EuRoC-style folder that ORB-SLAM3
(mono_inertial_euroc), OpenVINS, VINS-Mono and Kalibr can read. Thin wrapper around midnightslam.imu.convert;
`midnightslam run VIDEO` does this automatically when the CSVs sit next to the video.

Usage:
    python3 ocs_to_euroc.py --video VID.mp4 --gyro VID_gyro.csv --accel VID_accel.csv \
        --frames VID_timestamps.csv --out night_walk2 [--width 540]

Accel is linearly interpolated onto the gyro timestamps (phones sample them separately).
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from midnightslam.imu import convert


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True); ap.add_argument('--gyro', required=True)
    ap.add_argument('--accel', required=True); ap.add_argument('--frames', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--width', type=int, default=0, help='resize frames to this width (0 = keep)')
    a = ap.parse_args()
    convert(a.video, a.gyro, a.accel, a.frames, a.out, a.width)


if __name__ == '__main__':
    main()
