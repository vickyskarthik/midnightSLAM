#!/usr/bin/env python3
"""
Convert an OpenCamera Sensors recording (video + IMU CSVs) into a EuRoC-style
folder that ORB-SLAM3 (mono_inertial_euroc), OpenVINS, VINS-Mono and Kalibr can read.

OpenCamera Sensors writes, in DCIM/OpenCamera/<date>/:
    <name>.mp4                      video
    <name>_gyro.csv                 x, y, z [rad/s],  timestamp [ns]
    <name>_accel.csv                x, y, z [m/s^2],  timestamp [ns]
    <name>_timestamps.csv           frame timestamp [ns]  (same clock as the IMU)

Output:
    out/mav0/cam0/data/<ns>.png     upright grayscale frames (optionally resized)
    out/mav0/cam0/data.csv          #timestamp [ns],filename
    out/mav0/imu0/data.csv          #timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z  (device frame)
    out/times.txt                   frame timestamps, one per line

Usage:
    python3 ocs_to_euroc.py --video VID.mp4 --gyro VID_gyro.csv --accel VID_accel.csv \
        --frames VID_timestamps.csv --out night_walk2 [--width 540]

Accel is linearly interpolated onto the gyro timestamps (phones sample them separately).
"""
import argparse, os, subprocess, sys
import numpy as np
import cv2


def read_xyz_t(path):
    rows = []
    for line in open(path):
        p = line.replace(';', ',').strip().split(',')
        try:
            v = [float(x) for x in p[:4]]
        except ValueError:
            continue                     # header or blank
        rows.append(v)
    a = np.array(rows)
    a = a[np.argsort(a[:, 3])]
    return a[:, :3], a[:, 3].astype(np.int64)


def read_ts(path):
    out = []
    for line in open(path):
        s = line.strip().split(',')[0]
        if s and s.lstrip('-').isdigit():
            out.append(int(s))
    return np.array(out, np.int64)


def probe_size(video):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                        'stream=width,height:stream_side_data=rotation', '-of', 'default=nw=1', video],
                       capture_output=True, text=True).stdout
    d = dict(l.split('=') for l in r.split() if '=' in l)
    w, h = int(d['width']), int(d['height'])
    if abs(int(float(d.get('rotation', 0)))) in (90, 270): w, h = h, w
    return w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True); ap.add_argument('--gyro', required=True)
    ap.add_argument('--accel', required=True); ap.add_argument('--frames', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--width', type=int, default=0, help='resize frames to this width (0 = keep)')
    a = ap.parse_args()

    g, tg = read_xyz_t(a.gyro); acc, ta = read_xyz_t(a.accel); tf = read_ts(a.frames)
    print(f'gyro {len(tg)} @ {1e9 / np.median(np.diff(tg)):.0f} Hz, accel {len(ta)} @ '
          f'{1e9 / np.median(np.diff(ta)):.0f} Hz, frames {len(tf)} @ {1e9 / np.median(np.diff(tf)):.1f} fps')
    # IMU: accel interpolated onto gyro stamps, trimmed to the overlap
    m = (tg >= ta[0]) & (tg <= ta[-1]); tg, g = tg[m], g[m]
    ai = np.stack([np.interp(tg, ta, acc[:, k]) for k in range(3)], 1)
    os.makedirs(os.path.join(a.out, 'mav0/imu0'), exist_ok=True)
    with open(os.path.join(a.out, 'mav0/imu0/data.csv'), 'w') as f:
        f.write('#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],'
                'a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n')
        for t, w, x in zip(tg, g, ai):
            f.write(f'{t},{w[0]:.9f},{w[1]:.9f},{w[2]:.9f},{x[0]:.9f},{x[1]:.9f},{x[2]:.9f}\n')

    # frames: decode every frame in order (ffmpeg applies the rotation tag -> upright)
    W, H = probe_size(a.video)
    if a.width: H = int(round(H * a.width / W / 2)) * 2; W = a.width
    d = os.path.join(a.out, 'mav0/cam0/data'); os.makedirs(d, exist_ok=True)
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', a.video, '-fps_mode', 'passthrough', '-an',
                          '-vf', f'scale={W}:{H}', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
                         stdout=subprocess.PIPE)
    n = 0; names = []
    while True:
        b = p.stdout.read(W * H)
        if len(b) < W * H: break
        if n < len(tf):
            fn = f'{tf[n]}.png'
            cv2.imwrite(os.path.join(d, fn), np.frombuffer(b, np.uint8).reshape(H, W))
            names.append((tf[n], fn))
        n += 1
    if n != len(tf):
        print(f'WARNING: video has {n} frames but timestamps file has {len(tf)}; '
              f'used the first {min(n, len(tf))}. Check that audio recording was off.', file=sys.stderr)
    # keep only frames inside the IMU window (VIO needs IMU before the first frame)
    names = [x for x in names if tg[0] + 5e7 < x[0] < tg[-1]]
    with open(os.path.join(a.out, 'mav0/cam0/data.csv'), 'w') as f:
        f.write('#timestamp [ns],filename\n')
        for t, fn in names: f.write(f'{t},{fn}\n')
    with open(os.path.join(a.out, 'times.txt'), 'w') as f:
        for t, _ in names: f.write(f'{t}\n')
    print(f'wrote {len(names)} frames ({W}x{H}) and {len(tg)} IMU samples to {a.out}')


if __name__ == '__main__':
    main()
