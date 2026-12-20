"""Step 'vo': keyframe monocular visual odometry.

KLT tracks with forward-backward checks, an essential matrix between keyframes, metric scale from the
height of the ground plane under the camera, and a planar (yaw-only) motion model for a phone held upright.
"""
import json, os
import cv2
import numpy as np
from .common import frames, scaled_size, log

LK = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def focal_px(ws, cfg, W, H):
    """Self-calibrated focal from SfM if available, else the configured guess."""
    calib = ws.path('sfm', 'calib.json')
    if os.path.exists(calib):
        c = json.load(open(calib)); return c['focal_ratio_long'] * max(W, H)
    return cfg['camera']['focal_guess_ratio'] * max(W, H)


def run(ws, cfg, video):
    meta = ws.meta(); T = ws.times(); W, H = scaled_size(meta, cfg['dataset']['width'])
    f = focal_px(ws, cfg, W, H); cam_h = cfg['camera']['height_m']
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]); Ki = np.linalg.inv(K)
    maxf = cfg['vo']['max_features']; kf_par = cfg['vo']['keyframe_parallax_px']
    rng = np.random.default_rng(0)
    state = dict(next_id=0)

    def detect(g, have):
        mask = np.full(g.shape, 255, np.uint8)
        for x, y in have: cv2.circle(mask, (int(x), int(y)), 10, 0, -1)
        n = maxf - len(have)
        if n < 50: return np.zeros((0, 2), np.float32), np.zeros(0, int)
        c = cv2.goodFeaturesToTrack(g, n, 0.003, 10, mask=mask)
        if c is None: return np.zeros((0, 2), np.float32), np.zeros(0, int)
        c = c[:, 0].astype(np.float32); new = np.arange(state['next_id'], state['next_id'] + len(c))
        state['next_id'] += len(c); return c, new

    def plane_height(X):
        if len(X) < 15: return None
        best = None
        for _ in range(150):
            s = X[rng.choice(len(X), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
            if nn < 1e-9: continue
            n /= nn; d = -n @ s[0]; inl = np.abs(X @ n + d) < 0.03 * np.median(np.abs(X[:, 2]))
            if best is None or inl.sum() > best.sum(): best = inl
        if best is None or best.sum() < 12: return None
        Y = X[best]; c = Y.mean(0); _, _, vt = np.linalg.svd(Y - c); n = vt[2]
        if n[1] < 0: n = -n
        if n[1] < 0.75: return None
        return abs(n @ c), int(best.sum())

    kfs = []; pts = np.zeros((0, 2), np.float32); ids = np.zeros(0, int); ntrk = []; trk = {}; prev = None
    for fi, g in enumerate(frames(video, W, H, gray=True)):
        if prev is not None and len(pts):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, **LK)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev, p1, None, **LK)
            ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - pts, axis=1) < 1.0) \
                 & (p1[:, 0] >= 0) & (p1[:, 0] < W) & (p1[:, 1] >= 0) & (p1[:, 1] < H)
            pts, ids = p1[ok], ids[ok]
        if not kfs:
            pts, ids = detect(g, pts)
            kfs.append(dict(i=fi, pts=dict(zip(ids.tolist(), pts)), R=np.eye(3), tu=np.zeros(3), kind='start', h=None))
        else:
            ref = kfs[-1]['pts']; com = [k for k, d in enumerate(ids) if d in ref]
            a = np.array([ref[ids[k]] for k in com]) if com else np.zeros((0, 2)); b = pts[com]
            par = np.median(np.linalg.norm(b - a, axis=1)) if len(com) else 0
            if (par > kf_par or len(com) < 150) and fi - kfs[-1]['i'] >= 2:
                rec = dict(i=fi, R=np.eye(3), tu=np.zeros(3), kind='lost', h=None)
                if len(com) >= 25:
                    E, m = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
                    if E is not None and E.shape == (3, 3):
                        n, R, t, m2 = cv2.recoverPose(E, a, b, K, mask=m.copy()); inl = m2[:, 0] > 0
                        ra = Ki @ np.c_[a, np.ones(len(a))].T; pr = K @ (R @ ra); pr = (pr[:2] / pr[2]).T
                        tpar = np.median(np.linalg.norm(pr[inl] - b[inl], axis=1)) if inl.sum() else 0
                        rec['R'] = R
                        if n >= 20 and tpar > 3.0:
                            rec['tu'] = t[:, 0]; rec['kind'] = 'move'
                            P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))]); P2 = K @ np.hstack([R, t])
                            X = cv2.triangulatePoints(P1, P2, a[inl].T, b[inl].T); X = (X[:3] / X[3]).T
                            X2 = (R @ X.T + t).T; bi = b[inl]
                            ph = plane_height(X2[(X2[:, 2] > 0) & (bi[:, 1] > 0.55 * H) & (X2[:, 2] < 60)])
                            if ph is not None: rec['h'], rec['hn'] = ph
                        else:
                            rec['kind'] = 'rot'
                newp, newi = detect(g, pts); pts = np.vstack([pts, newp]); ids = np.r_[ids, newi]
                rec['pts'] = dict(zip(ids.tolist(), pts)); kfs.append(rec)
        ntrk.append(int(len(pts))); trk[fi] = np.round(pts, 1).tolist(); prev = g
    N = len(ntrk); T = T[:N]

    # scale from the ground plane, smoothed over neighbouring keyframes
    kt = np.array([T[k['i']] for k in kfs]); speeds = np.full(len(kfs), np.nan)
    for j, k in enumerate(kfs):
        if k['kind'] == 'move' and k['h'] is not None and k.get('hn', 0) >= 15:
            v = cam_h / k['h'] * np.linalg.norm(k['tu']) / (kt[j] - kt[j - 1])
            if 0.2 < v < 3.0: speeds[j] = v
    gmed = np.nanmedian(speeds) if np.isfinite(speeds).any() else cfg['stitch']['default_speed_mps']
    sm = np.zeros(len(kfs))
    for j in range(len(kfs)):
        w = speeds[max(0, j - 6): j + 7]; w = w[~np.isnan(w)]; sm[j] = np.median(w) if len(w) >= 2 else gmed

    # planar chaining (yaw only), implausible rotations rejected
    Rw = [np.eye(3)]; Cw = [np.zeros(3)]
    for j in range(1, len(kfs)):
        k = kfs[j]; R = k['R']; dt = kt[j] - kt[j - 1]
        a = np.arctan2(R[0, 2] - R[2, 0], R[0, 0] + R[2, 2])
        if abs(np.degrees(a)) > 30 or np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])) > 35:
            a = 0.0; k['kind'] = 'lost' if k['kind'] == 'move' else k['kind']
        Rprev = Rw[-1]; Rn = Ry(a) @ Rprev
        if k['kind'] == 'move':
            dC = -R.T @ k['tu']; dC[1] = 0; nrm = np.linalg.norm(dC)
            Cn = Cw[-1] + Rprev.T @ (dC / nrm * sm[j] * dt if nrm > 1e-6 else np.zeros(3))
        elif k['kind'] == 'lost' and len(Cw) > 1:
            dv = Cw[-1] - Cw[-2]; nv = np.linalg.norm(dv)
            Cn = Cw[-1] + (dv / nv * sm[j] * dt if nv > 1e-9 else 0)
        else:
            Cn = Cw[-1].copy()
        Rw.append(Rn); Cw.append(Cn)
    Cw = np.array(Cw); fwd = np.array([R.T @ [0, 0, 1] for R in Rw])
    ki = np.array([k['i'] for k in kfs])
    C = np.stack([np.interp(np.arange(N), ki, Cw[:, a]) for a in range(3)], 1)
    yaw = np.interp(np.arange(N), ki, np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2])))
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, [0, 2]], axis=0), axis=1))]
    json.dump(dict(t=T.tolist(), C=C.tolist(), yaw=yaw.tolist(), ntrk=ntrk, kf=ki.tolist(),
                   kfkind=[k['kind'] for k in kfs], speed=sm.tolist(), dist=dist.tolist(), focal=f, size=[W, H],
                   trk={str(k): v for k, v in trk.items()}), open(ws.path('vo', 'vo.json'), 'w'))
    kinds = [k['kind'] for k in kfs]
    log('vo', f"focal {f:.0f}px, {len(kfs)} keyframes ({kinds.count('move')} moving, {kinds.count('rot')} rotation-only, "
              f"{kinds.count('lost')} lost), path {dist[-1]:.1f} m")
