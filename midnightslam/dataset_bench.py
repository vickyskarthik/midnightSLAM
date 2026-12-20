"""Benchmark the tracker on a public monocular sequence with ground truth.

Supported layouts:
  TUM RGB-D   folder with rgb.txt and groundtruth.txt (freiburg1/2/3 intrinsics picked from the folder name)
  EuRoC MAV   folder with mav0/cam0/data.csv, mav0/cam0/sensor.yaml and mav0/state_groundtruth_estimate0/data.csv

    python -m midnightslam.dataset_bench ~/data/rgbd_dataset_freiburg1_xyz
    python -m midnightslam.dataset_bench ~/data/MH_01_easy --compare orbslam3_traj.txt

Reports, per map, the absolute trajectory error (RMSE after a similarity alignment, as usual for monocular
methods) and how much of the sequence was tracked. --compare evaluates another trajectory in TUM format
(time x y z qx qy qz qw; time in seconds or nanoseconds) the same way.
Note: EuRoC ground truth is the body (IMU) position, a few centimetres from the camera; this is the usual practice.
"""
import argparse, glob, json, os, re, sys
import numpy as np, cv2
from . import config
from .common import log
from .tracker import track_frames, umeyama

TUM_CAMS = {  # fx fy cx cy, k1 k2 p1 p2 k3 (from the TUM RGB-D benchmark page)
    1: ([517.3, 516.5, 318.6, 255.3], [0.2624, -0.9531, -0.0054, 0.0026, 1.1633]),
    2: ([520.9, 521.0, 325.1, 249.7], [0.2312, -0.7849, -0.0033, -0.0001, 0.9172]),
    3: ([535.4, 539.2, 320.1, 247.6], [0, 0, 0, 0, 0]),
}


def read_list(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if line and not line.startswith('#'): rows.append(re.split(r'[,\s]+', line))
    return rows


def load_tum(root, intr=None):
    rows = read_list(os.path.join(root, 'rgb.txt'))
    times = np.array([float(r[0]) for r in rows]); files = [os.path.join(root, r[1]) for r in rows]
    gt = np.array([[float(v) for v in r[:4]] for r in read_list(os.path.join(root, 'groundtruth.txt'))])
    if intr is None:
        m = re.search(r'freiburg(\d)', root)
        if not m: sys.exit('cannot tell the TUM camera from the folder name; pass --intrinsics fx,fy,cx,cy')
        intr = TUM_CAMS[int(m.group(1))]
    return times, files, gt, intr


def load_euroc(root, intr=None):
    cam = os.path.join(root, 'mav0', 'cam0')
    rows = read_list(os.path.join(cam, 'data.csv'))
    times = np.array([int(r[0]) for r in rows]) * 1e-9; files = [os.path.join(cam, 'data', r[1]) for r in rows]
    g = read_list(os.path.join(root, 'mav0', 'state_groundtruth_estimate0', 'data.csv'))
    gt = np.array([[int(r[0]) * 1e-9] + [float(v) for v in r[1:4]] for r in g])
    if intr is None:
        y = open(os.path.join(cam, 'sensor.yaml')).read()
        num = lambda key: [float(v) for v in re.search(key + r':\s*\[([^\]]*)\]', y).group(1).split(',')]
        d = num('distortion_coefficients') + [0]
        intr = (num('intrinsics'), d[:5])
    return times, files, gt, intr


def gray_frames(files, K, dist, scale):
    K0 = K / scale; K0[2, 2] = 1
    for f in files:
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if g is None: raise SystemExit(f'cannot read {f}')
        if np.any(dist): g = cv2.undistort(g, K0, np.array(dist))
        if scale != 1: g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        yield g


def ate(t, P, gt, max_dt=0.02):
    """RMSE (m) after Sim3 alignment, path length (m) and number of matched poses."""
    j = np.clip(np.searchsorted(gt[:, 0], t), 1, len(gt) - 1)
    j = np.where(np.abs(gt[j - 1, 0] - t) < np.abs(gt[j, 0] - t), j - 1, j)
    ok = np.abs(gt[j, 0] - t) < max_dt
    if ok.sum() < 5: return None
    G, X = gt[j[ok], 1:4], P[ok]
    s, R, tt = umeyama(G, X); e = np.linalg.norm(G - (s * X @ R.T + tt), axis=1)
    return float(np.sqrt((e ** 2).mean())), float(np.linalg.norm(np.diff(G, axis=0), axis=1).sum()), int(ok.sum())


def report(name, trajs, gt, span, t0=0.0):
    rows = []
    for t, P in trajs:
        r = ate(t, P, gt)
        if r: rows.append(dict(t0=float(t[0] - t0), t1=float(t[-1] - t0), rmse_m=r[0], path_m=r[1], poses=r[2]))
    cov = sum(r['t1'] - r['t0'] for r in rows)
    log('bench', f'{name}: {len(rows)} map(s), tracked {cov:.1f} of {span:.1f} s ({100 * cov / span:.0f} %)')
    for r in rows:
        log('bench', f"  {r['t0']:.1f}-{r['t1']:.1f} s: ATE {100 * r['rmse_m']:.1f} cm over {r['path_m']:.1f} m, {r['poses']} poses")
    return dict(maps=rows, tracked_s=cov, span_s=span)


def load_traj(path):
    a = np.loadtxt(path, ndmin=2)
    t = a[:, 0] * (1e-9 if a[0, 0] > 1e12 else 1)
    return [(t, a[:, 1:4])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sequence'); ap.add_argument('--config')
    ap.add_argument('--intrinsics', help='fx,fy,cx,cy (overrides the built-in camera)')
    ap.add_argument('--width', type=int, default=0, help='resize images to this width (0 = keep)')
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--scale-correction', action='store_true',
                    help='rescale by ground height (only for a handheld camera at a steady height looking forward)')
    ap.add_argument('--compare', action='append', default=[], help='another trajectory (TUM format) to evaluate')
    ap.add_argument('--out', help='write results as JSON')
    a = ap.parse_args(argv)
    root = os.path.expanduser(a.sequence)
    if os.path.exists(os.path.join(root, 'rgb.txt')): loader = load_tum
    elif os.path.exists(os.path.join(root, 'mav0', 'cam0', 'data.csv')): loader = load_euroc
    else: sys.exit('not a TUM RGB-D or EuRoC sequence folder')
    intr = ([float(v) for v in a.intrinsics.split(',')], [0, 0, 0, 0, 0]) if a.intrinsics else None
    times, files, gt, (k, dist) = loader(root, intr)
    if a.max_frames: times, files = times[:a.max_frames], files[:a.max_frames]
    h0, w0 = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE).shape
    scale = a.width / w0 if a.width else 1.0
    W, H = int(round(w0 * scale)), int(round(h0 * scale))
    K = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]]) * scale; K[2, 2] = 1
    cfg = config.load(a.config)
    cfg['tracker']['scale_correction'] = a.scale_correction
    log('bench', f'{os.path.basename(root.rstrip("/"))}: {len(files)} frames {W}x{H}, {loader.__name__[5:]} layout')
    t0 = times[0]
    tr = track_frames(gray_frames(files, K, dist, scale), times - t0, K, W, H, cfg)
    trajs = []
    for mp in tr.maps:
        if len(mp.kfs) < 5: continue
        trajs.append((np.array([kf['t'] for kf in mp.kfs]) + t0, np.array([-kf['R'].T @ kf['tv'] for kf in mp.kfs])))
    span = float(times[-1] - times[0])
    res = {'midnightslam': report('midnightSLAM', trajs, gt, span, t0)}
    for c in a.compare:
        res[os.path.basename(c)] = report(os.path.basename(c), load_traj(c), gt, span, t0)
    if a.out: json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
