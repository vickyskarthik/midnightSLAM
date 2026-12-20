"""Benchmark the tracker on a public monocular sequence with ground truth.

Supported layouts:
  TUM RGB-D   folder with rgb.txt and groundtruth.txt (freiburg1/2/3 intrinsics picked from the folder name)
  EuRoC MAV   folder with mav0/cam0/data.csv, mav0/cam0/sensor.yaml and mav0/state_groundtruth_estimate0/data.csv

    python -m midnightslam.dataset_bench ~/data/rgbd_dataset_freiburg1_xyz
    python -m midnightslam.dataset_bench ~/data/MH_01_easy --compare orbslam3_traj.txt

Runs the tracker --offsets times (starting at frames 0, 1, 2, ...), because single runs are chaotic, and reports
the median and range of: absolute trajectory error (RMSE after a per-map similarity alignment, as usual for
monocular methods, time-weighted over maps), coverage, number of maps and the longest map's share. Maps shorter
than --min-map-s are not scored, so that breaking into many short maps isn't rewarded. --compare scores another
trajectory in TUM format (time x y z qx qy qz qw; seconds or nanoseconds); a quoted glob scores several maps and
drops maps mostly overlapped by a longer one (ORB-SLAM3 can export maps it later merged).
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


def score(trajs, gt, span, t0=0.0, min_map_s=2.0):
    """Score one run. Each map gets its own similarity alignment (unavoidable for monocular), so splitting a
    trajectory into pieces lowers its error on its own. To keep that from flattering a tracker that breaks
    often, maps shorter than min_map_s are not scored (their time counts as untracked), and coverage and the
    number of maps are reported next to the error: compare runs on all three."""
    rows = []
    for t, P in trajs:
        if t[-1] - t[0] < min_map_s: continue
        r = ate(t, P, gt)
        if r: rows.append(dict(t0=float(t[0] - t0), t1=float(t[-1] - t0), rmse_m=r[0], path_m=r[1], poses=r[2]))
    cov = sum(r['t1'] - r['t0'] for r in rows)
    tw = sum(r['rmse_m'] * (r['t1'] - r['t0']) for r in rows) / cov if cov else float('nan')
    longest = max((r['t1'] - r['t0'] for r in rows), default=0.0)
    win = window_errors(trajs, gt, min_map_s)
    return dict(maps=rows, n_maps=len(rows), coverage=cov / span, ate_tw_m=tw, longest_share=longest / span,
                win3_m=float(np.median(win)) if win else float('nan'))


def window_errors(trajs, gt, min_map_s=2.0, length=3.0, stride=1.0):
    """RMSE of every `length`-second window inside a map, each aligned on its own. Unlike per-map ATE, splitting a
    trajectory into more maps cannot lower it (all windows are the same length); breaks show up in coverage."""
    out = []
    for t, P in trajs:
        if t[-1] - t[0] < max(min_map_s, length): continue
        for a in np.arange(t[0], t[-1] - length + 1e-9, stride):
            w = (t >= a) & (t <= a + length)
            if w.sum() >= 5:
                r = ate(t[w], P[w], gt)
                if r: out.append(r[0])
    return out


def dedupe(trajs, overlap=0.5):
    """Drop maps whose time span is mostly covered by a longer map (ORB-SLAM3 can export maps it later merged)."""
    out = []
    for t, P in sorted(trajs, key=lambda x: -(x[0][-1] - x[0][0])):
        if any(min(t[-1], u[-1]) - max(t[0], u[0]) > overlap * (t[-1] - t[0]) for u, _ in out): continue
        out.append((t, P))
    return sorted(out, key=lambda x: x[0][0])


def report(name, trajs, gt, span, t0=0.0, min_map_s=2.0):
    r = score(trajs, gt, span, t0, min_map_s)
    log('bench', f"{name}: {r['n_maps']} map(s) of {min_map_s:g} s or more, coverage {100 * r['coverage']:.0f} %, "
                 f"longest map {100 * r['longest_share']:.0f} %, ATE {100 * r['ate_tw_m']:.1f} cm (time-weighted), "
                 f"3 s windows {100 * r['win3_m']:.1f} cm (median)")
    for m in r['maps']:
        log('bench', f"  {m['t0']:.1f}-{m['t1']:.1f} s: ATE {100 * m['rmse_m']:.1f} cm over {m['path_m']:.1f} m, {m['poses']} poses")
    return r


def summarise(name, runs):
    """Median and range over runs started at different frames (the tracker is chaotic: one frame changes a lot)."""
    f = lambda key, sc=1: [sc * r[key] for r in runs]
    med = lambda v: float(np.median(v))
    s = dict(n_runs=len(runs), ate_tw_cm=f('ate_tw_m', 100), coverage_pct=f('coverage', 100), n_maps=f('n_maps'),
             longest_pct=f('longest_share', 100), win3_cm=f('win3_m', 100))
    log('bench', f"{name} over {len(runs)} start offsets: ATE {med(s['ate_tw_cm']):.1f} cm "
                 f"[{min(s['ate_tw_cm']):.1f}-{max(s['ate_tw_cm']):.1f}], 3 s windows {med(s['win3_cm']):.1f} cm "
                 f"[{min(s['win3_cm']):.1f}-{max(s['win3_cm']):.1f}], coverage {med(s['coverage_pct']):.0f} % "
                 f"[{min(s['coverage_pct']):.0f}-{max(s['coverage_pct']):.0f}], maps {med(s['n_maps']):g} "
                 f"[{min(s['n_maps'])}-{max(s['n_maps'])}], longest map {med(s['longest_pct']):.0f} %")
    return s


def load_traj(path):
    """A trajectory file in TUM format, or a glob of several (one per map, e.g. ORB-SLAM3's _map*.txt)."""
    out = []
    for p in sorted(glob.glob(path)) or [path]:
        a = np.loadtxt(p, ndmin=2)
        if len(a) < 2: continue
        t = a[:, 0] * (1e-9 if a[0, 0] > 1e12 else 1)
        out.append((t, a[:, 1:4]))
    return dedupe(out)


def run_tracker(frames, times, K, W, H, cfg):
    tr = track_frames(iter(frames), times - times[0], K, W, H, cfg)
    return [(np.array([kf['t'] for kf in mp.kfs]) + times[0], np.array([-kf['R'].T @ kf['tv'] for kf in mp.kfs]))
            for mp in tr.maps if len(mp.kfs) >= 5]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sequence'); ap.add_argument('--config')
    ap.add_argument('--intrinsics', help='fx,fy,cx,cy (overrides the built-in camera)')
    ap.add_argument('--width', type=int, default=0, help='resize images to this width (0 = keep)')
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--offsets', type=int, default=5,
                    help='run this many times, starting at frames 0, 1, 2, ...; report the median and range (default 5)')
    ap.add_argument('--min-map-s', type=float, default=2.0, help='maps shorter than this are not scored (default 2 s)')
    ap.add_argument('--scale-correction', action='store_true',
                    help='rescale by ground height (only for a handheld camera at a steady height looking forward)')
    ap.add_argument('--compare', action='append', default=[],
                    help='another trajectory to score (TUM format; a quoted glob scores several maps, overlaps removed)')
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
    log('bench', f'{os.path.basename(root.rstrip("/"))}: {len(files)} frames {W}x{H}, {loader.__name__[5:]} layout, '
                 f'{a.offsets} start offset(s)')
    frames = list(gray_frames(files, K, dist, scale)); span = float(times[-1] - times[0])
    import copy, io, contextlib
    runs = []
    for off in range(a.offsets):
        with contextlib.redirect_stdout(io.StringIO()):
            trajs = run_tracker(frames[off:], times[off:], K, W, H, copy.deepcopy(cfg))
        runs.append(report(f'midnightSLAM, start frame {off}', trajs, gt, float(times[-1] - times[off]), times[off], a.min_map_s))
    res = {'midnightslam': dict(runs=runs, summary=summarise('midnightSLAM', runs))}
    for c in a.compare:
        res[os.path.basename(c)] = report(os.path.basename(c), load_traj(c), gt, span, times[0], a.min_map_s)
    if a.out: json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
