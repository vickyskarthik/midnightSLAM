"""Compare tracker maps with the COLMAP sub-models: coverage and Sim3-aligned trajectory error.

    python -m midnightslam.bench WORKSPACE [track|orb ...]

For every tracker map and every COLMAP sub-model that overlap in time (cameras before any detected
registration failure only), the tracker keyframe positions are interpolated at the COLMAP camera times,
aligned with a similarity transform, and the RMSE is reported in metres (COLMAP scaled by the stitched map)
and as a percentage of the overlapping path length.
"""
import glob, json, os, pickle, sys
import numpy as np
from .common import Workspace
from .stitch import load_model


def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (Xc ** 2).sum() * len(X)
    return s, R, my - s * R @ mx


def maps(ws, folder, epoch):
    out = []
    for f in sorted(glob.glob(ws.path(folder, 'kf_run.txt_map*[0-9].txt'))):
        a = np.loadtxt(f, ndmin=2)
        if len(a) >= 5: out.append(dict(name=os.path.basename(f), t=a[:, 0] / 1e9 - epoch, P=a[:, 1:4]))
    return out


def compare(ws, folder):
    meta = ws.meta(); T = ws.times(); tfs = pickle.load(open(ws.path('map', 'transforms.pkl'), 'rb'))
    rows, covered = [], sum(m['t'][-1] - m['t'][0] for m in maps(ws, folder, meta['epoch']))
    for k, tf in sorted(tfs.items()):
        md = load_model(ws.path('sfm', 'sparse', str(k)))
        keep = md['ids'] <= tf['cut_frame'] if tf.get('cut_frame') is not None else np.ones(len(md['ids']), bool)
        tc = T[md['ids'][keep]]; ref = md['cs'][keep] * tf['s']                      # metric COLMAP camera centres
        for m in maps(ws, folder, meta['epoch']):
            ov = (tc >= m['t'][0]) & (tc <= m['t'][-1])
            if ov.sum() < 8: continue
            X = np.stack([np.interp(tc[ov], m['t'], m['P'][:, q]) for q in range(3)], 1); Y = ref[ov]
            s, R, t = umeyama(X, Y); e = np.linalg.norm((s * (R @ X.T)).T + t - Y, axis=1)
            L = np.sum(np.linalg.norm(np.diff(Y, axis=0), axis=1))
            rows.append(dict(model=int(k), map=m['name'], t0=float(tc[ov][0]), t1=float(tc[ov][-1]), cams=int(ov.sum()),
                             length_m=float(L), rmse_m=float(np.sqrt((e ** 2).mean())), rmse_pct=float(100 * np.sqrt((e ** 2).mean()) / L)))
    return dict(tracked_s=float(covered), duration_s=float(T[-1]), pairs=rows)


if __name__ == '__main__':
    ws = Workspace(sys.argv[1]); res = {}
    for folder in (sys.argv[2:] or ['track', 'orb']):
        if not glob.glob(ws.path(folder, 'kf_run.txt_map*')): continue
        r = compare(ws, folder); res[folder] = r
        print(f"{folder}: tracked {r['tracked_s']:.1f} of {r['duration_s']:.1f} s")
        for p in r['pairs']:
            print(f"  sub-model {p['model']} x {p['map']}: {p['t0']:.1f}-{p['t1']:.1f} s, {p['cams']} cams, {p['length_m']:.1f} m, "
                  f"RMSE {p['rmse_m'] * 100:.1f} cm ({p['rmse_pct']:.2f} %)")
    json.dump(res, open(ws.path('map', 'benchmark.json'), 'w'), indent=1)
