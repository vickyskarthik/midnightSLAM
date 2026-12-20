"""Step 'stitch': one metric, gravity-aligned map from the SfM sub-models.

For every COLMAP sub-model:
  1. failure check: find where it lost registration (camera path jumps or freezes while VO keeps moving)
     and cut it there; splice ORB-SLAM3 keyframes and map points after the cut when a map covers it;
  2. level it on the ground plane that the camera stays at a constant height above, and scale it so that
     height equals camera.height_m (sub-models without a usable plane get the others' walking speed);
  3. chain the sub-models in time order, bridging the gaps between them with VO.
World frame: x right, y down, z forward at the start; cameras at y = 0, ground at y = +height_m.
"""
import glob, json, os, pickle
import numpy as np
from .common import log


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def heading(R):
    f = R[:, 2]; return np.arctan2(f[0], f[2])


def rot_to_y(n):
    v = np.cross(n, [0, 1, 0]); c = n @ [0, 1, 0]
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def frame_of(name):
    return int(os.path.splitext(os.path.basename(name))[0])


def load_model(path):
    import pycolmap
    r = pycolmap.Reconstruction(path)
    imname = {im.image_id: frame_of(im.name) for im in r.images.values()}
    ids, cs, Rs = [], [], []
    for im in r.images.values():
        Tm = im.cam_from_world(); R = Tm.rotation.matrix()
        ids.append(imname[im.image_id]); cs.append(-R.T @ Tm.translation); Rs.append(R.T)
    o = np.argsort(ids)
    pts, cols, first, med = [], [], [], []
    for p in r.points3D.values():
        if p.error >= 2.0 or p.track.length() < 3: continue
        obs = sorted(imname[e.image_id] for e in p.track.elements)
        pts.append(p.xyz); cols.append(p.color); first.append(obs[min(1, len(obs) - 1)]); med.append(np.median(obs))
    return dict(ids=np.array(ids)[o], cs=np.array(cs)[o], Rs=np.array(Rs)[o], pts=np.array(pts), cols=np.array(cols, np.uint8),
                first=np.array(first), med=np.array(med))


def find_failure(m, T, vo_dist, tol=1.6, win_s=2.0):
    """Index of the last trustworthy camera, or None.

    Compares the model's camera speed with VO's speed profile, both normalised by their medians, and
    flags the first of: a jump (>6x), a freeze (<0.2x for >= 2 s while VO moves), or a sustained
    mismatch (2 s running median of the ratio outside 1/tol..tol), which is how drift before a
    registration failure shows up.
    """
    ids = m['ids']; cs = m['cs']
    if len(ids) < 10: return None
    t = T[ids]; dt = np.diff(t)
    sm = np.linalg.norm(np.diff(cs, axis=0), axis=1) / np.maximum(dt, 1e-3)
    sv = np.diff(vo_dist[ids]) / np.maximum(dt, 1e-3)
    rm, rv = sm / (np.median(sm) + 1e-12), sv / (np.median(sv) + 1e-12)
    moving = rv > 0.4
    lr = np.log(np.maximum(rm, 1e-3) / np.maximum(rv, 1e-3))
    for i in range(len(sm)):
        if rm[i] > 6 and rv[i] < 3:
            return i
        if moving[i] and rm[i] < 0.2:
            j = i
            while j < len(sm) and (rm[j] < 0.2 or not moving[j]): j += 1
            if t[min(j, len(ids) - 1)] - t[i] >= 2.0: return max(i - 1, 0)
        w = (t[:-1] >= t[i]) & (t[:-1] < t[i] + win_s) & moving
        if w.sum() >= 4 and abs(np.median(lr[w])) > np.log(tol) and t[i] - t[0] > 2.0:
            return max(i - 1, 0)
    return None


def orb_maps(ws, epoch, folder='orb'):
    out = []
    for f in sorted(glob.glob(ws.path(folder, 'kf_run.txt_map*[0-9].txt'))):
        a = np.loadtxt(f, ndmin=2)
        if len(a) < 8: continue
        t = a[:, 0] / 1e9                          # EuRoC keyframe files are in nanoseconds
        pf = f[:-4] + '_points.txt'                 # map points: reference keyframe time in seconds
        pts = np.loadtxt(pf, ndmin=2) if os.path.exists(pf) else np.zeros((0, 5))
        out.append(dict(t=t - epoch, P=a[:, 1:4], q=a[:, 4:8], pts=pts))
    return out


def orb_agrees(m, cut, T, orbs, tol_steps=1.5):
    """True if an ORB-SLAM3 map, aligned on the cameras before `cut`, still matches the model after it.
    Then VO, not the model, is what drifted, and the model is kept. None if no ORB map covers it."""
    from scipy.spatial.transform import Rotation as Rot
    ids, cs = m['ids'], m['cs']; t = T[ids]; tc = t[cut]
    for o in orbs:
        if not (o['t'][0] <= tc - 4 and o['t'][-1] >= t[-1] - 0.5): continue
        bef = (t >= tc - 8) & (t <= tc) & (t >= o['t'][0]); aft = (t > tc) & (t <= o['t'][-1])
        if bef.sum() < 6 or aft.sum() < 3: continue
        X = np.stack([np.interp(t, o['t'], o['P'][:, q]) for q in range(3)], 1)
        A, B = X[bef], cs[bef]; ma, mb = A.mean(0), B.mean(0)
        U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ D @ Vt; sc = np.trace(np.diag(S) @ D) / ((A - ma) ** 2).sum(); tt = mb - sc * R @ ma
        step = np.median(np.linalg.norm(np.diff(cs, axis=0), axis=1)) + 1e-12
        err = np.linalg.norm((sc * (R @ X[aft].T)).T + tt - cs[aft], axis=1)
        return bool(np.median(err) / step < tol_steps)
    return None


def splice_orb(m, cut, T, orbs, epoch, t_stop):
    """Replace the model's cameras after `cut` with ORB-SLAM3 keyframes, aligned on the overlap."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    ids, cs, Rs = m['ids'], m['cs'], m['Rs']; tcut = T[ids[cut]]
    for o in orbs:
        if not (o['t'][0] < tcut - 2 and o['t'][-1] > tcut + 2): continue
        tc = T[ids[:cut + 1]]; ov = (tc >= o['t'][0]) & (tc <= o['t'][-1]) & (tc > tcut - 10)
        if ov.sum() < 6: continue
        Ro = Rot.from_quat(o['q'])
        Pi = np.stack([np.interp(tc[ov], o['t'], o['P'][:, q]) for q in range(3)], 1); Ri = Slerp(o['t'], Ro)(tc[ov]).as_matrix()
        M = sum(Rs[:cut + 1][ov][q] @ Ri[q].T for q in range(ov.sum())); U, _, Vt = np.linalg.svd(M)
        Ra = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        X = (Ra @ Pi.T).T; Y = cs[:cut + 1][ov]; mx, my = X.mean(0), Y.mean(0)
        so = np.sum((X - mx) * (Y - my)) / np.sum((X - mx) ** 2); to = my - so * mx
        step = np.median(np.linalg.norm(np.diff(Y, axis=0), axis=1)) + 1e-12
        resid = np.median(np.linalg.norm(so * X + to - Y, axis=1)) / step
        if resid > 1.0: continue
        aft = (o['t'] > tcut) & (o['t'] < t_stop)
        fo = np.searchsorted(T, o['t'][aft] - 1e-4)
        co = (so * (Ra @ o['P'][aft].T)).T + to; Rso = np.array([Ra @ R for R in Ro[aft].as_matrix()])
        pp = o['pts']; pt = pp[:, 0] - epoch if len(pp) else np.zeros(0)
        pa = (pt > tcut) & (pt < t_stop) & (pp[:, 4] >= 3) if len(pp) else np.zeros(0, bool)
        po = (so * (Ra @ pp[pa, 1:4].T)).T + to if pa.any() else np.zeros((0, 3))
        return dict(ids=fo, cs=co, Rs=Rso, pts=po, first=np.searchsorted(T, pt[pa]) if pa.any() else np.zeros(0, int),
                    resid=resid, n=int(aft.sum()))
    return None


def level_and_scale(m, cam_h, rng):
    pts, cs, Rs = m['pts'], m['cs'], m['Rs']
    camdown = np.mean([R[:, 1] for R in Rs], 0); camdown /= np.linalg.norm(camdown)
    best = None
    for _ in range(4000):
        if len(pts) < 3: break
        s3 = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s3[1] - s3[0], s3[2] - s3[0]); nn = np.linalg.norm(n)
        if nn < 1e-12: continue
        n /= nn
        if n @ camdown < 0: n = -n
        if n @ camdown < 0.5: continue
        d = -n @ s3[0]; dc = -(cs @ n + d)
        if (dc <= 0).any(): continue
        mh = np.median(dc)
        if np.std(dc) / mh > 0.3: continue
        inl = np.abs(pts @ n + d) < 0.03 * mh; sc = inl.sum() * np.exp(-np.std(dc) / mh / 0.08)
        if best is None or sc > best[3]: best = (inl, n, d, sc)
    if best is not None and best[0].sum() >= 30:
        gp = pts[best[0]]; c0 = gp.mean(0); _, _, vt = np.linalg.svd(gp - c0); n = vt[2]
        if n @ best[1] < 0: n = -n
        s = cam_h / np.median(-(cs @ n - n @ c0)); how = 'ground plane'
    else:
        _, _, vt = np.linalg.svd(cs - cs.mean(0)); trav = vt[0]
        n = camdown - (camdown @ trav) * trav; n /= np.linalg.norm(n); s = None; how = 'speed prior'
    L = rot_to_y(n)
    m.update(L=L, P=(L @ pts.T).T, C=(L @ cs.T).T, R=np.array([L @ R for R in Rs]), s=s, how=how)
    if s is not None: m['P'] *= s; m['C'] *= s


def imu_level_and_scale(m, T, vios, down, R_bc=None, min_cams=10, max_rel=0.05, max_spread_deg=5.0):
    """Scale and level a sub-model from a visual-inertial trajectory (metric, gravity-aligned).

    Rotation: each overlapping camera gives R(world <- model) = R_wb(t) R_bc R_mc^T, from the VIO body attitude,
    the camera->IMU rotation and COLMAP's camera rotation; their average works even for a straight walk, where
    positions alone leave the roll about the path undetermined. Their spread checks R_bc. Scale: least squares on
    the camera centres with that rotation fixed. Returns a description, or None if no VIO map overlaps enough or
    the fit is poor."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    R_bc = np.eye(3) if R_bc is None else np.asarray(R_bc, float)[:3, :3]
    tc = T[m['ids']]; best = None
    for v in vios:
        ov = np.nonzero((tc >= v['t'][0]) & (tc <= v['t'][-1]))[0]
        if len(ov) < min_cams: continue
        Y = np.stack([np.interp(tc[ov], v['t'], v['P'][:, q]) for q in range(3)], 1); X = m['cs'][ov]
        if 'q' in v and len(v['q']):
            Rwb = Slerp(v['t'], Rot.from_quat(v['q']))(tc[ov]).as_matrix()
            Rwm = Rot.from_matrix(np.array([Rwb[i] @ R_bc @ m['Rs'][j].T for i, j in enumerate(ov)]))
            R = Rwm.mean().as_matrix()
            spread = float(np.degrees(np.median((Rwm * Rot.from_matrix(R).inv()).magnitude())))
            if spread > max_spread_deg: continue
        else:                                                     # positions only (no attitude available)
            mx_, my_ = X.mean(0), Y.mean(0); U, S, Vt = np.linalg.svd((Y - my_).T @ (X - mx_)); D = np.eye(3)
            if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
            R = U @ D @ Vt; spread = float('nan')
        mx, my = X.mean(0), Y.mean(0); Xr = (X - mx) @ R.T
        sc = float((Xr * (Y - my)).sum() / max((Xr ** 2).sum(), 1e-12))
        if sc <= 0: continue
        e = np.linalg.norm(Y - my - sc * Xr, axis=1); L_ = np.linalg.norm(np.diff(Y, axis=0), axis=1).sum()
        rel = np.sqrt((e ** 2).mean()) / max(L_, 1e-6)
        if rel <= max_rel and (best is None or len(ov) > best[0]): best = (len(ov), sc, R, rel, spread)
    if best is None: return None
    n, sc, R, rel, spread = best
    nd = R.T @ np.asarray(down, float); nd /= np.linalg.norm(nd)     # gravity in the sub-model's frame
    L = rot_to_y(nd); pts, cs, Rs = m['pts'], m['cs'], m['Rs']
    m.update(L=L, P=(L @ pts.T).T * sc, C=(L @ cs.T).T * sc, R=np.array([L @ R_ for R_ in Rs]), s=sc,
             how=f'IMU ({n} cameras, fit {100 * rel:.1f} % of path, attitude spread {spread:.1f} deg)')
    return m['how']


def run(ws, cfg, video):
    meta = ws.meta(); vo = json.load(open(ws.path('vo', 'vo.json')))
    Cvo = np.array(vo['C']); yvo = np.array(vo['yaw']); T = np.array(vo['t']); N = len(T); vdist = np.array(vo['dist'])
    cam_h = cfg['camera']['height_m']; rng = np.random.default_rng(1)
    keep = json.load(open(ws.path('sfm', 'calib.json')))['models']
    raw = [dict(k=k, **load_model(ws.path('sfm', 'sparse', str(k)))) for k in keep]
    raw.sort(key=lambda m: m['ids'][0])
    backend = cfg['tracker']['backend']
    orbs = orb_maps(ws, meta['epoch'], 'track' if backend == 'own' else 'orb') if backend != 'none' else []
    tname = 'the tracker' if backend == 'own' else 'ORB-SLAM3'
    vios = orb_maps(ws, meta['epoch'], 'vio') if os.path.isdir(ws.path('vio')) else []
    if vios: log('stitch', f'{len(vios)} visual-inertial map(s): scale and gravity from the IMU where they overlap')
    report = []
    for j, m in enumerate(raw):
        m['cut_frame'] = None
        if cfg['stitch']['failure_check']:
            cut = find_failure(m, T, vdist)
            if cut is not None and cut < len(m['ids']) - 1 and orb_agrees(m, cut, T, orbs):
                log('stitch', f'sub-model {m["k"]}: speed mismatch with VO at {T[m["ids"][cut]]:.1f} s, but {tname} agrees '
                              'with the sub-model there, so VO drifted; sub-model kept'); cut = None
            if cut is not None and cut < len(m['ids']) - 1:
                cf = int(m['ids'][cut]); m['cut_frame'] = cf
                t_stop = T[raw[j + 1]['ids'][0]] if j + 1 < len(raw) else T[-1] + 1
                sp = splice_orb(m, cut, T, orbs, meta['epoch'], t_stop)
                kp = m['med'] <= cf
                m.update(ids=m['ids'][:cut + 1], cs=m['cs'][:cut + 1], Rs=m['Rs'][:cut + 1], pts=m['pts'][kp],
                         cols=m['cols'][kp], first=m['first'][kp])
                msg = f'sub-model {m["k"]}: registration lost after {T[cf]:.1f} s, cut there'
                if sp is not None:
                    o = np.argsort(np.r_[m['ids'], sp['ids']])
                    m['ids'] = np.r_[m['ids'], sp['ids']][o]; m['cs'] = np.vstack([m['cs'], sp['cs']])[o]
                    m['Rs'] = np.concatenate([m['Rs'], sp['Rs']])[o]
                    m['pts'] = np.vstack([m['pts'], sp['pts']]); m['first'] = np.r_[m['first'], sp['first']]
                    m['cols'] = np.vstack([m['cols'], np.full((len(sp['pts']), 3), 150, np.uint8)])
                    msg += f'; spliced {sp["n"]} keyframes from {tname} (fit {sp["resid"]:.2f} steps)'
                else:
                    msg += '; the rest is bridged with VO'
                log('stitch', msg); report.append(dict(model=m['k'], cut_time=float(T[cf]), orb_splice=sp is not None))
        if not (vios and imu_level_and_scale(m, T, vios, cfg['stitch'].get('gravity_down', [0, 0, -1]), cfg['imu']['T_b_c'])):
            level_and_scale(m, cam_h, rng)

    def speed(m):
        return np.sum(np.linalg.norm(np.diff(m['C'][:, [0, 2]], axis=0), axis=1)) / (T[m['ids'][-1]] - T[m['ids'][0]])
    known = [speed(m) for m in raw if m['s'] is not None]
    for m in raw:
        if m['s'] is None:
            target = np.median(known) if known else cfg['stitch']['default_speed_mps']
            f = target / speed(m); m['C'] *= f; m['P'] *= f; m['s'] = f
    for m in raw:
        log('stitch', f"sub-model {m['k']}: {T[m['ids'][0]]:.1f}-{T[m['ids'][-1]]:.1f} s, {len(m['ids'])} cameras, "
                      f"{len(m['P'])} points, scale from {m['how']}, walking speed {speed(m):.2f} m/s")

    traj, TFS, outP, outC, outF, outS = {}, {}, [], [], [], []; prev = None
    for j, m in enumerate(raw):
        if j == 0:
            yaw_off = -heading(m['R'][0]); am = m['C'][0].copy(); aw = np.zeros(3)
        else:
            fp, Cp, hp = prev; f0 = int(m['ids'][0])
            yaw_off = hp + (yvo[f0] - yvo[fp]) - heading(m['R'][0])
            am = m['C'][0]; aw = Cp + Ry(hp) @ (Ry(-yvo[fp]) @ (Cvo[f0] - Cvo[fp]))
        R2 = Ry(yaw_off); tf = lambda X: (R2 @ (X - am).T).T + aw
        ysh = float(tf(m['C'])[:, 1].mean())
        TFS[m['k']] = dict(L=m['L'], s=m['s'], R2=R2, am=np.array(am), aw=np.array(aw), ysh=ysh, cut_frame=m['cut_frame'],
                           ids=m['ids'])
        Cw = tf(m['C']); Pw = tf(m['P']); Cw[:, 1] = 0; Pw[:, 1] -= ysh
        hd = [heading(R2 @ R) for R in m['R']]
        for fi, c, h in zip(m['ids'], Cw, hd): traj[int(fi)] = (c, h)
        prev = (int(m['ids'][-1]), Cw[-1], hd[-1])
        dmin = np.min(np.linalg.norm(Pw[:, None, [0, 2]] - Cw[None, ::2, [0, 2]], axis=2), axis=1) if len(Pw) else np.zeros(0)
        ok = (dmin < 20) & (Pw[:, 1] > -12) & (Pw[:, 1] < cam_h + 1.2)
        outP.append(Pw[ok]); outC.append(m['cols'][ok]); outF.append(m['first'][ok]); outS.append(np.full(ok.sum(), m['k']))

    kfi = np.array(sorted(traj)); Ck = np.array([traj[i][0] for i in kfi]); Hk = np.unwrap([traj[i][1] for i in kfi])
    C = np.stack([np.interp(np.arange(N), kfi, Ck[:, a]) for a in range(3)], 1); Hd = np.interp(np.arange(N), kfi, Hk)
    for i in range(kfi[-1] + 1, N):                          # after the last camera: VO increments
        C[i] = C[i - 1] + Ry(Hd[i - 1]) @ (Ry(-yvo[i - 1]) @ (Cvo[i] - Cvo[i - 1])); Hd[i] = Hd[i - 1] + yvo[i] - yvo[i - 1]
    for i in range(kfi[0] - 1, -1, -1):                      # before the first camera: VO increments backwards
        C[i] = C[i + 1] - Ry(Hd[i + 1]) @ (Ry(-yvo[i + 1]) @ (Cvo[i + 1] - Cvo[i])); Hd[i] = Hd[i + 1] - (yvo[i + 1] - yvo[i])
    breaks = [(int(raw[j - 1]['ids'][-1]), int(raw[j]['ids'][0])) for j in range(1, len(raw))]
    for a, b in breaks:                                      # gaps: VO-shaped path, corrected to meet the anchor
        seg = [C[a].copy()]
        for i in range(a + 1, b + 1):
            seg.append(seg[-1] + Ry(Hd[a] + yvo[i - 1] - yvo[a]) @ (Ry(-yvo[i - 1]) @ (Cvo[i] - Cvo[i - 1])))
        seg = np.array(seg); C[a:b + 1] = seg + np.linspace(0, 1, len(seg))[:, None] * (C[b] - seg[-1])
    P = np.vstack(outP); Col = np.vstack(outC); First = np.concatenate(outF); Seg = np.concatenate(outS)
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, [0, 2]], axis=0), axis=1))]
    np.savez(ws.path('map', 'map.npz'), P=P, col=Col, first=First, seg=Seg, C=C, yaw=Hd, kf=kfi, t=T)
    pickle.dump(TFS, open(ws.path('map', 'transforms.pkl'), 'wb'))
    json.dump(dict(path_m=float(dist[-1]), sparse_points=int(len(P)), submodels=[int(m['k']) for m in raw],
                   gaps=[[float(T[a]), float(T[b])] for a, b in breaks], failures=report),
              open(ws.path('map', 'summary.json'), 'w'), indent=1)
    with open(ws.path('map', 'sparse_map.ply'), 'w') as fh:
        fh.write(f'ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n'
                 'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for (x, y, z), (r, g, b) in zip(P, Col): fh.write(f'{x:.3f} {cam_h - y:.3f} {z:.3f} {r} {g} {b}\n')
    with open(ws.path('map', 'trajectory_tum.txt'), 'w') as fh:
        from scipy.spatial.transform import Rotation as Rot
        for i in range(N):
            q = Rot.from_matrix(Ry(Hd[i])).as_quat()
            fh.write(f'{meta["epoch"] + T[i]:.6f} {C[i, 0]:.4f} {C[i, 1]:.4f} {C[i, 2]:.4f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n')
    log('stitch', f'path {dist[-1]:.1f} m, {len(P)} sparse points, {len(breaks)} gap(s) bridged with VO')
