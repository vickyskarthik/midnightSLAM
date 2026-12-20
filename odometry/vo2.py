import cv2, numpy as np, subprocess, sys, json
# Keyframe monocular VO: KLT tracks, essential matrix between keyframes,
# metric scale from ground-plane height (camera assumed ~1.4 m above ground).
W, H = 540, 960
src, ts_file, out = sys.argv[1], sys.argv[2], sys.argv[3]
CAM_H = 1.4
T = np.array([float(l.split(',')[0]) for l in open(ts_file) if l.strip()])
f = float(sys.argv[4]) if len(sys.argv) > 4 else 750.0
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]); Ki = np.linalg.inv(K)
LK = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
MAXF = 900
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', src, '-fps_mode', 'passthrough', '-vf', f'scale={W}:{H}',
                      '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], stdout=subprocess.PIPE)
rng = np.random.default_rng(0)

def frames():
    while True:
        b = p.stdout.read(W * H)
        if len(b) < W * H: return
        yield np.frombuffer(b, np.uint8).reshape(H, W)

next_id = 0
def detect(g, have):
    global next_id
    mask = np.full(g.shape, 255, np.uint8)
    for x, y in have: cv2.circle(mask, (int(x), int(y)), 10, 0, -1)
    n = MAXF - len(have)
    if n < 50: return np.zeros((0, 2), np.float32), np.zeros(0, int)
    c = cv2.goodFeaturesToTrack(g, n, 0.003, 10, mask=mask)
    if c is None: return np.zeros((0, 2), np.float32), np.zeros(0, int)
    c = c[:, 0].astype(np.float32); new = np.arange(next_id, next_id + len(c)); next_id += len(c)
    return c, new

def plane_height(X):
    """RANSAC plane on 3D points (cam frame). Returns (distance, normal, ninliers) or None."""
    if len(X) < 15: return None
    best = None
    for _ in range(150):
        s = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n /= nn; d = -n @ s[0]
        r = np.abs(X @ n + d); thr = 0.03 * np.median(np.abs(X[:, 2]))
        inl = r < thr
        if best is None or inl.sum() > best[0].sum(): best = (inl, n, d)
    inl = best[0]
    if inl.sum() < 12: return None
    Y = X[inl]; c = Y.mean(0); _, _, vt = np.linalg.svd(Y - c); n = vt[2]
    if n[1] < 0: n = -n
    if n[1] < 0.75: return None         # must be roughly "down" in camera frame (phone upright)
    return abs(n @ c), n, int(inl.sum())

kfs = []   # dict(i, t, pts{id:xy}, R_rel, t_rel_unit, scale_info)
pts = np.zeros((0, 2), np.float32); ids = np.zeros(0, int)
ntrk = []; trk_draw = {}
prev = None
for fi, g in enumerate(frames()):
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
        ref = kfs[-1]['pts']
        com = [k for k, d in enumerate(ids) if d in ref]
        a = np.array([ref[ids[k]] for k in com]) if com else np.zeros((0, 2)); b = pts[com]
        par = np.median(np.linalg.norm(b - a, axis=1)) if len(com) else 0
        need = par > 30 or len(com) < 150
        if need and fi - kfs[-1]['i'] >= 2:
            rec = dict(i=fi, R=np.eye(3), tu=np.zeros(3), kind='lost', h=None)
            if len(com) >= 25:
                E, m = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
                if E is not None and E.shape == (3, 3):
                    n, R, t, m2 = cv2.recoverPose(E, a, b, K, mask=m.copy())
                    inl = m2[:, 0] > 0
                    # rotation-compensated parallax: is there real translation?
                    ra = (Ki @ np.c_[a, np.ones(len(a))].T); pr = K @ (R @ ra); pr = (pr[:2] / pr[2]).T
                    tpar = np.median(np.linalg.norm(pr[inl] - b[inl], axis=1)) if inl.sum() else 0
                    rec['R'] = R
                    if n >= 20 and tpar > 3.0:
                        rec['tu'] = t[:, 0]; rec['kind'] = 'move'
                        # triangulate inliers with unit baseline, cam2 frame
                        P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))]); P2 = K @ np.hstack([R, t])
                        X = cv2.triangulatePoints(P1, P2, a[inl].T, b[inl].T); X = (X[:3] / X[3]).T
                        X2 = (R @ X.T + t).T
                        bi = b[inl]
                        sel = (X2[:, 2] > 0) & (bi[:, 1] > 0.55 * H) & (X2[:, 2] < 60)
                        ph = plane_height(X2[sel])
                        if ph is not None: rec['h'] = ph[0]; rec['n'] = ph[1].tolist(); rec['hn'] = ph[2]
                    else:
                        rec['kind'] = 'rot'
            # reset the reference to the current tracks, replenish
            newp, newi = detect(g, pts)
            pts = np.vstack([pts, newp]); ids = np.r_[ids, newi]
            rec['pts'] = dict(zip(ids.tolist(), pts))
            kfs.append(rec)
    ntrk.append(int(len(pts)))
    if fi % 3 == 0 or True:
        trk_draw[fi] = np.round(pts, 1).tolist()
    prev = g

# ---- scale: metric speed from ground plane, filled by running median ----
kt = np.array([T[k['i']] for k in kfs])
speeds = np.full(len(kfs), np.nan)
for j, k in enumerate(kfs):
    if k['kind'] == 'move' and k['h'] is not None and k['hn'] >= 15:
        s = CAM_H / k['h']; dt = kt[j] - kt[j - 1]
        v = s * np.linalg.norm(k['tu']) / dt
        if 0.2 < v < 3.0: speeds[j] = v
valid = ~np.isnan(speeds)
print('keyframes', len(kfs), 'move', sum(k['kind'] == 'move' for k in kfs), 'rot', sum(k['kind'] == 'rot' for k in kfs),
      'lost', sum(k['kind'] == 'lost' for k in kfs), 'scale obs', int(valid.sum()),
      'speed pct', np.round(np.nanpercentile(speeds, [10, 50, 90]), 2))
# smooth: median over a +-6 keyframe window of valid observations, global median fallback
gmed = np.nanmedian(speeds); sm = np.zeros(len(kfs))
for j in range(len(kfs)):
    w = speeds[max(0, j - 6): j + 7]; w = w[~np.isnan(w)]
    sm[j] = np.median(w) if len(w) >= 2 else gmed
# chain poses with a planar-motion model (phone held upright: ground normal ~ camera +y in
# almost every keyframe), so only the yaw part of each relative rotation is used.
def Ry(a): c, s_ = np.cos(a), np.sin(a); return np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
Rw = [np.eye(3)]; Cw = [np.zeros(3)]; rej = 0
for j in range(1, len(kfs)):
    k = kfs[j]; R = k['R']; dt = kt[j] - kt[j - 1]
    a = np.arctan2(R[0, 2] - R[2, 0], R[0, 0] + R[2, 2])
    full = np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))
    if abs(np.degrees(a)) > 30 or full > 35: a = 0.0; rej += 1; k['kind'] = 'lost' if k['kind'] == 'move' else k['kind']
    Rp = Ry(a); Rprev = Rw[-1]; Rn = Rp @ Rprev
    if k['kind'] == 'move':
        tu = k['tu'].copy(); dC = -R.T @ tu; dC[1] = 0; nrm = np.linalg.norm(dC)
        dC = dC / nrm * sm[j] * dt if nrm > 1e-6 else np.zeros(3)
        Cn = Cw[-1] + Rprev.T @ dC
    elif k['kind'] == 'lost' and len(Cw) > 1:
        dv = Cw[-1] - Cw[-2]; nv = np.linalg.norm(dv)
        Cn = Cw[-1] + (dv / nv * sm[j] * dt if nv > 1e-9 else 0)
    else:
        Cn = Cw[-1].copy()
    Rw.append(Rn); Cw.append(Cn)
Rw = np.array(Rw); Cw = np.array(Cw)
nw = np.array([0, 1.0, 0]); G = np.eye(3)
print('rejected rotations', rej)
print('ground normal world', np.round(nw, 3))
Cg = (G @ Cw.T).T
fwd = np.array([G @ (Rw[j].T @ [0, 0, 1]) for j in range(len(kfs))])
# per-frame interpolation of position & heading
N = len(T)
ki = np.array([k['i'] for k in kfs])
Cf = np.stack([np.interp(np.arange(N), ki, Cg[:, a]) for a in range(3)], 1)
yaw_k = np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2]))
yaw = np.interp(np.arange(N), ki, yaw_k)
kind = ['track'] * N
for k in kfs: kind[k['i']] = k['kind']
dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Cf[:, [0, 2]], axis=0), axis=1))]
print('path length m', round(dist[-1], 1), 'end pos', np.round(Cf[-1], 1))
json.dump(dict(t=T.tolist(), C=Cf.tolist(), yaw=yaw.tolist(), kind=kind, ntrk=ntrk,
               kf=ki.tolist(), kfkind=[k['kind'] for k in kfs], speed=sm.tolist(), dist=dist.tolist(),
               trk={str(k): v for k, v in trk_draw.items()}), open(out, 'w'))
# TUM trajectory (keyframes, gravity aligned, metric-ish)
from scipy.spatial.transform import Rotation as Rot
with open(out.replace('.json', '_tum.txt'), 'w') as fh:
    for j, k in enumerate(kfs):
        q = Rot.from_matrix(G @ Rw[j].T).as_quat()
        fh.write(f'{1797692925 + kt[j]:.6f} {Cg[j,0]:.4f} {Cg[j,1]:.4f} {Cg[j,2]:.4f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n')
