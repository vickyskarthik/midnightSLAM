"""Phone IMU recordings (OpenCamera Sensors) -> EuRoC layout for visual-inertial SLAM.

OpenCamera Sensors writes, next to <name>.mp4:
    <name>_gyro.csv        x, y, z [rad/s],  timestamp [ns]
    <name>_accel.csv       x, y, z [m/s^2],  timestamp [ns]
    <name>_timestamps.csv  frame timestamp [ns]  (same clock as the IMU; one row per video frame, in order)
"""
import glob, os, subprocess, sys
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



def find_recording(video, prefix=None):
    """The three CSVs that belong to a video: <prefix or video stem>_{gyro,accel,timestamps}.csv."""
    stem = prefix or os.path.splitext(video)[0]
    files = {k: f'{stem}_{k}.csv' for k in ('gyro', 'accel', 'timestamps')}
    missing = [f for f in files.values() if not os.path.exists(f)]
    return (files, None) if not missing else (None, missing)


def convert(video, gyro, accel, frames, out, width=0, log=print):
    """Write out/mav0/{cam0,imu0} and out/times.txt. Returns dict(n_frames, imu_hz, fps, size, frame_ns) where
    frame_ns[i] is the IMU-clock time of video frame i (for mapping VIO results back to the video)."""
    g, tg = read_xyz_t(gyro); acc, ta = read_xyz_t(accel); tf = read_ts(frames)
    imu_hz = 1e9 / np.median(np.diff(tg)); fps = 1e9 / np.median(np.diff(tf))
    log(f'gyro {len(tg)} @ {imu_hz:.0f} Hz, accel {len(ta)} @ {1e9 / np.median(np.diff(ta)):.0f} Hz, '
        f'frames {len(tf)} @ {fps:.1f} fps')
    m = (tg >= ta[0]) & (tg <= ta[-1]); tg, g = tg[m], g[m]
    ai = np.stack([np.interp(tg, ta, acc[:, k]) for k in range(3)], 1)
    os.makedirs(os.path.join(out, 'mav0/imu0'), exist_ok=True)
    with open(os.path.join(out, 'mav0/imu0/data.csv'), 'w') as f:
        f.write('#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],'
                'a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n')
        for t, w, x in zip(tg, g, ai):
            f.write(f'{t},{w[0]:.9f},{w[1]:.9f},{w[2]:.9f},{x[0]:.9f},{x[1]:.9f},{x[2]:.9f}\n')
    W, H = probe_size(video)
    if width: H = int(round(H * width / W / 2)) * 2; W = width
    d = os.path.join(out, 'mav0/cam0/data'); os.makedirs(d, exist_ok=True)
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', video, '-fps_mode', 'passthrough', '-an',
                          '-vf', f'scale={W}:{H}', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], stdout=subprocess.PIPE)
    n = 0; names = []
    while True:
        b = p.stdout.read(W * H)
        if len(b) < W * H: break
        if n < len(tf):
            fn = f'{tf[n]}.png'; cv2.imwrite(os.path.join(d, fn), np.frombuffer(b, np.uint8).reshape(H, W))
            names.append((tf[n], fn))
        n += 1
    if n != len(tf):
        log(f'WARNING: video has {n} frames but the timestamps file has {len(tf)}; used the first {min(n, len(tf))}. '
            'Check that audio recording was off.')
    names = [x for x in names if tg[0] + 5e7 < x[0] < tg[-1]]     # VIO needs IMU before the first frame
    with open(os.path.join(out, 'mav0/cam0/data.csv'), 'w') as f:
        f.write('#timestamp [ns],filename\n')
        for t, fn in names: f.write(f'{t},{fn}\n')
    with open(os.path.join(out, 'times.txt'), 'w') as f:
        for t, _ in names: f.write(f'{t}\n')
    log(f'wrote {len(names)} frames ({W}x{H}) and {len(tg)} IMU samples')
    return dict(n_frames=len(names), imu_hz=float(imu_hz), fps=float(fps), size=(W, H), frame_ns=tf[:n].tolist())
