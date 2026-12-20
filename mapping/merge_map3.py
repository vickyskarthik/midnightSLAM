import pycolmap, numpy as np, json, sys
import os; ROOT = os.environ.get('NW_ROOT', 'workspace')   # data/workspace root, see README
# SfM sub-models (levelled, scaled by 1.4 m camera height) chained in time order;
# VO bridges the gaps between sub-models. World: x right, y down, z forward at start, metres.
vo = json.load(open(sys.argv[1])); outp = sys.argv[2]
Cvo = np.array(vo['C']); yvo = np.array(vo['yaw']); T = np.array(vo['t']); N = len(T)
CAM_H = 1.4
rng = np.random.default_rng(1)
def Ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def heading(R): f = R[:, 2]; return np.arctan2(f[0], f[2])

models = []
for k in range(3):
    r = pycolmap.Reconstruction(f'{ROOT}/map/sparse/{k}')
    imname = {im.image_id: int(im.name[:5]) for im in r.images.values()}
    ids, cs, Rs = [], [], []
    for im in r.images.values():
        Tm = im.cam_from_world(); R = Tm.rotation.matrix(); t = Tm.translation
        ids.append(imname[im.image_id]); cs.append(-R.T @ t); Rs.append(R.T)
    o = np.argsort(ids); ids = np.array(ids)[o]; cs = np.array(cs)[o]; Rs = np.array(Rs)[o]
    pts, cols, first, med = [], [], [], []
    for p in r.points3D.values():
        if p.error >= 2.0 or p.track.length() < 3: continue
        obs = sorted(imname[e.image_id] for e in p.track.elements)
        pts.append(p.xyz); cols.append(p.color); first.append(obs[min(1, len(obs) - 1)]); med.append(np.median(obs))
    pts = np.array(pts); cols = np.array(cols); first = np.array(first); med = np.array(med)
    if k == 1:
        # COLMAP lost registration after CUT: keep its cameras/points before it, splice ORB-SLAM3 after it
        from scipy.spatial.transform import Rotation as Rot, Slerp
        CUT = int(open(ROOT + '/dense1b/cut.txt').read())
        kc = ids <= CUT; okp = med <= CUT
        a = np.loadtxt(ROOT + '/orbrun/kf_nw2.txt_map2.txt'); to = a[:, 0] / 1e9 if a[0, 0] > 1e12 else a[:, 0]
        to = to - 1797692925; Po = a[:, 1:4]; Ro = Rot.from_quat(a[:, 4:8])
        tcol = T[ids]; ov = kc & (tcol >= to[0]) & (tcol <= to[-1])
        Pi = np.stack([np.interp(tcol[ov], to, Po[:, q]) for q in range(3)], 1); Ri = Slerp(to, Ro)(tcol[ov]).as_matrix()
        M = sum(Rs[ov][q] @ Ri[q].T for q in range(ov.sum())); U, _, Vt = np.linalg.svd(M)
        Ra = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        X = (Ra @ Pi.T).T; Y = cs[ov]; mx, my = X.mean(0), Y.mean(0)
        so = np.sum((X - mx) * (Y - my)) / np.sum((X - mx) ** 2); to_ = my - so * mx
        resid = np.median(np.linalg.norm(so * X + to_ - Y, axis=1)); step0 = np.median(np.linalg.norm(np.diff(Y, axis=0), axis=1))
        print(f'  ORB splice: overlap {ov.sum()} cams, residual {resid / step0:.2f} steps')
        after = to > T[CUT]; fo = np.searchsorted(T, to[after] - 1e-4)
        co = (so * (Ra @ Po[after].T)).T + to_; Rso = np.array([Ra @ R_ for R_ in Ro[after].as_matrix()])
        pp = np.loadtxt(ROOT + '/orbrun/kf_nw2.txt_map2_points.txt'); pt = pp[:, 0] - 1797692925 if pp[0, 0] > 1e6 else pp[:, 0]
        pa = (pt > T[CUT]) & (pp[:, 4] >= 3)
        po = (so * (Ra @ pp[pa, 1:4].T)).T + to_
        ids = np.r_[ids[kc], fo]; cs = np.vstack([cs[kc], co]); Rs = np.concatenate([Rs[kc], Rso])
        pts = np.vstack([pts[okp], po]); cols = np.vstack([cols[okp], np.full((pa.sum(), 3), 150, np.uint8)])
        first = np.r_[first[okp], np.searchsorted(T, pt[pa])]
        o = np.argsort(ids); ids, cs, Rs = ids[o], cs[o], Rs[o]
        print(f'  model 1 now: {len(ids)} cams ({(~kc).sum()} COLMAP cams dropped, {after.sum()} ORB keyframes added), {len(pts)} pts')
    def rot_to_y(n):
        v = np.cross(n, [0, 1, 0]); c = n @ [0, 1, 0]
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + vx + vx @ vx / (1 + c)
    # ground = plane with many points that the camera stays at a near-constant height above
    best = None
    camdown = np.mean([R[:, 1] for R in Rs], 0); camdown /= np.linalg.norm(camdown)
    for _ in range(4000):
        s3 = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s3[1] - s3[0], s3[2] - s3[0]); nn = np.linalg.norm(n)
        if nn < 1e-12: continue
        n /= nn
        if n @ camdown < 0: n = -n
        if n @ camdown < 0.5: continue          # within 60 deg of the cameras' average down
        d = -n @ s3[0]; dc = -(cs @ n + d)       # camera height above plane (positive = above)
        if (dc <= 0).any(): continue
        mh = np.median(dc)
        if np.std(dc) / mh > 0.3: continue
        inl = np.abs(pts @ n + d) < 0.03 * mh
        sc = inl.sum() * np.exp(-np.std(dc) / mh / 0.08)
        if best is None or sc > best[3]: best = (inl, n, d, sc)
    if best is not None:
        gp = pts[best[0]]; c0 = gp.mean(0); _, _, vt = np.linalg.svd(gp - c0); n = vt[2]
        if n @ best[1] < 0: n = -n
        d = -n @ c0; dc = -(cs @ n + d); h = np.median(dc); s = CAM_H / h; ng = len(gp); how = 'ground plane'
    else:
        # degenerate (straight path, no ground texture): vertical = camera down orthogonal to travel dir
        _, _, vt = np.linalg.svd(cs - cs.mean(0)); trav = vt[0]
        n = camdown - (camdown @ trav) * trav; n /= np.linalg.norm(n)
        s = None; ng = 0; how = 'speed prior'
    L = rot_to_y(n)
    P = (L @ pts.T).T; Cc = (L @ cs.T).T
    if s is not None: P *= s; Cc *= s
    Rl = np.array([L @ R for R in Rs])
    print(f'model {k}: frames {ids[0]}-{ids[-1]}, {len(ids)} imgs, {len(P)} pts, scale via {how}')
    models.append(dict(k=k, ids=ids, C=Cc, R=Rl, P=P, col=cols, first=first, s=s, ng=ng, L=L))
models.sort(key=lambda m: m['ids'][0])
def speed(m):
    C_ = m['C']; L_ = np.sum(np.linalg.norm(np.diff(C_[:, [0, 2]], axis=0), axis=1))
    return L_ / (T[m['ids'][-1]] - T[m['ids'][0]])
known = [speed(m) for m in models if m['s'] is not None]
for m in models: 
    if m['s'] is None:
        f = np.median(known) / speed(m); m['C'] = m['C'] * f; m['P'] = m['P'] * f; m['s'] = f
for m in models: print(f"  model frames {m['ids'][0]}-{m['ids'][-1]}: walking speed {speed(m):.2f} m/s")

def place(m, yaw_off, anchor_model_pos, anchor_world_pos):
    R2 = Ry(yaw_off)
    return lambda X: (R2 @ (X - anchor_model_pos).T).T + anchor_world_pos

traj_kf = {}   # frame -> (world C, heading)
TFS = {}
outP, outCol, outFirst, outSeg = [], [], [], []
prev_last = None
for j, m in enumerate(models):
    if j == 0:
        # anchor: first camera at origin, heading 0 (like the VO start)
        yaw_off = -heading(m['R'][0]); anchor_m = m['C'][0]; anchor_w = np.array([0, 0, 0.0])
        anchor_m = m['C'][0].copy(); anchor_m[1] = m['C'][0][1]
    else:
        fp, Cp, hp = prev_last                      # last frame of previous model, world pos, heading
        f0 = m['ids'][0]
        dyaw = yvo[f0] - yvo[fp]                     # VO heading change over the gap
        h0 = hp + dyaw
        yaw_off = h0 - heading(m['R'][0])
        # VO displacement over the gap, expressed relative to VO heading at fp, re-applied in world heading
        dv = Cvo[f0] - Cvo[fp]
        dv_local = Ry(-yvo[fp]) @ dv
        dw = Ry(hp) @ dv_local
        anchor_m = m['C'][0]; anchor_w = Cp + dw
        print(f'  gap {fp}->{f0} ({T[f0]-T[fp]:.1f}s): VO step {np.linalg.norm(dv):.2f} m, turn {np.degrees(dyaw):.0f} deg')
    tf = place(m, yaw_off, anchor_m, anchor_w)
    TFS[m['k']] = dict(L=m['L'], s=m['s'], R2=Ry(yaw_off), am=np.array(anchor_m), aw=np.array(anchor_w), ysh=float(tf(m['C'])[:, 1].mean()))
    Cw = tf(m['C']); Pw = tf(m['P'])
    Cw[:, 1] = 0; Pw[:, 1] -= (tf(m['C'])[:, 1].mean())  # camera height plane y=0, ground y=+1.4
    hd = [heading(Ry(yaw_off) @ R) for R in m['R']]
    for fi, c, hh in zip(m['ids'], Cw, hd): traj_kf[int(fi)] = (c, hh)
    prev_last = (int(m['ids'][-1]), Cw[-1], hd[-1])
    # crop points far from this model's cameras
    dmin = np.min(np.linalg.norm(Pw[:, None, [0, 2]] - Cw[None, :, [0, 2]], axis=2), axis=1)
    ok = (dmin < 20) & (Pw[:, 1] > -12) & (Pw[:, 1] < 2.6)
    outP.append(Pw[ok]); outCol.append(m['col'][ok]); outFirst.append(m['first'][ok]); outSeg.append(np.full(ok.sum(), j))

# per-frame trajectory: SfM keyframes interpolated; outside/between models use VO increments
kfi = np.array(sorted(traj_kf)); Ck = np.array([traj_kf[i][0] for i in kfi]); Hk = np.unwrap([traj_kf[i][1] for i in kfi])
C = np.zeros((N, 3)); Hd = np.zeros(N)
for a in range(3): C[:, a] = np.interp(np.arange(N), kfi, Ck[:, a])
Hd[:] = np.interp(np.arange(N), kfi, Hk)
# frames after last SfM keyframe / before first: VO increments
last = kfi[-1]
for i in range(last + 1, N):
    dv_local = Ry(-yvo[i - 1]) @ (Cvo[i] - Cvo[i - 1]); C[i] = C[i - 1] + Ry(Hd[i - 1]) @ dv_local
    Hd[i] = Hd[i - 1] + (yvo[i] - yvo[i - 1])
# within gaps (between models) replace linear interp with VO-shaped path, corrected to hit the anchor
for j in range(1, len(models)):
    a, b = int(models[j - 1]['ids'][-1]), int(models[j]['ids'][0])
    seg = [C[a].copy()]
    for i in range(a + 1, b + 1):
        dv_local = Ry(-yvo[i - 1]) @ (Cvo[i] - Cvo[i - 1]); seg.append(seg[-1] + Ry(Hd[a] + yvo[i - 1] - yvo[a]) @ dv_local)
    seg = np.array(seg); err = C[b] - seg[-1]
    w = np.linspace(0, 1, len(seg))[:, None]; C[a:b + 1] = seg + w * err
P = np.vstack(outP); Col = np.vstack(outCol); First = np.concatenate(outFirst); Seg = np.concatenate(outSeg)
dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, [0, 2]], axis=0), axis=1))]
np.savez(outp, P=P, col=Col, first=First, seg=Seg, C=C, yaw=Hd, kf=kfi)
import pickle; pickle.dump(TFS, open(outp.replace('.npz', '_tf.pkl'), 'wb'))
print('points', len(P), 'path', round(dist[-1], 1), 'm', 'end', np.round(C[-1], 1))
# write PLY (y up for viewers: flip y and z so it is right-handed: x right, y up, z backward->forward kept)
with open(outp.replace('.npz', '.ply'), 'w') as fh:
    fh.write(f'ply\nformat ascii 1.0\nelement vertex {len(P) + len(kfi)}\nproperty float x\nproperty float y\nproperty float z\n'
             'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    for (x, y, z), (r_, g_, b_) in zip(P, Col): fh.write(f'{x:.3f} {-y:.3f} {z:.3f} {r_} {g_} {b_}\n')
    for i in kfi: fh.write(f'{C[i,0]:.3f} {-C[i,1]:.3f} {C[i,2]:.3f} 255 60 60\n')
