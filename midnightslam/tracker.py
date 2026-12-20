"""Step 'track': midnightSLAM's own monocular keyframe tracker (replaces ORB-SLAM3).

  initialisation  essential matrix between the first frame and one with enough parallax, triangulation
  tracking        KLT tracks (forward-backward checked) matched to 3D map points, PnP RANSAC + LM refinement
  keyframes       when map coverage or parallax drops; new points triangulated against the keyframe where
                  each track started (angle, depth and reprojection checks)
  local mapping   sliding-window bundle adjustment (Huber loss, sparse Jacobian) over the last N keyframes,
                  oldest two fixed for gauge; points with large errors are culled
  tracking loss   the current map is closed and a new one is initialised (like ORB-SLAM3's Atlas)

Output matches the ORB-SLAM3 files midnightSLAM reads: per map, keyframe poses (EuRoC: t[ns] tx ty tz qx qy qz qw,
camera-to-world) and map points (reference time [s], x y z, observations).
"""
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot
from .common import frames, scaled_size, log

LK = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def rodrigues(r):
    """Vectorised rotation vectors (n,3) -> matrices (n,3,3)."""
    th = np.linalg.norm(r, axis=1)[:, None, None]; k = r / np.maximum(th[:, :, 0], 1e-12)
    K = np.zeros((len(r), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    return np.eye(3)[None] + np.sin(th) * K + (1 - np.cos(th)) * K @ K


class Map:
    def __init__(self):
        self.kfs = []            # dict(fi, t, R, tv, obs={tid: uv})
        self.pts = {}            # tid -> xyz
        self.first = {}          # tid -> index of keyframe where the track started
        self.desc = {}           # tid -> ORB descriptor from its latest keyframe observation
        self.weak = set()        # low-parallax points: used for tracking, kept out of bundle adjustment
        self.pobs = {}           # tid -> keyframes observing it (covisibility)
        self.h_ref = None        # camera height above the ground, in map units (scale anchor)


class Tracker:
    def __init__(self, K, W, H, cfg):
        self.K = K; self.Ki = np.linalg.inv(K); self.W, self.H = W, H; c = cfg['tracker']
        self.window = c['window']; self.maxf = c['max_features']; self.min_inl = c['min_pnp_inliers']; self.min_angle = c.get('min_parallax_deg', 0.5); self.strong_angle = c.get('strong_parallax_deg', 1.0); self.init_parallax = c.get('init_parallax_px', 40)
        self.covis = c.get('covisibility', True); self.strong_pnp = c.get('strong_pnp_min', 40); self.snap = c.get('subpixel_snap', True); self.ground_w = c.get('ground_weight', 1.0); self.rng = np.random.default_rng(0); self.n_fixed = c.get('fixed_keyframes', 10)
        self.maps = []; self.m = None; self.next_id = 0
        self.pts = np.zeros((0, 2), np.float32); self.ids = np.zeros(0, int); self.prev = None
        self.ref = None          # (fi, t, {tid: uv}) reference frame while initialising
        self.R = np.eye(3); self.tv = np.zeros(3); self.since_kf = 0; self.n_at_kf = 0
        self.orb = cv2.ORB_create(2500, fastThreshold=8)
        self.lost = None; self.reloc_db = None; self.n_reloc = 0; self.reloc_s = cfg['tracker'].get('relocalise_s', 2.0); self.reloc_min = cfg["tracker"].get("relocalise_min_inliers", 30)
        self.reloc_speed = cfg['tracker'].get('relocalise_max_speed', 3.0); self.reloc_turn = cfg['tracker'].get('relocalise_max_turn_dps', 90.0)
        self.lm_every = cfg['tracker'].get('local_map_every', 0); self.n_lm = 0; self.n_cull = 0
        self.bridge_s = cfg['tracker'].get('bridge_s', 1.0); self.n_bridge = 0; self.last_ok_t = -1e9
        self.cfg_t = cfg['tracker']; self.reloc_log = []; self.tri_px = cfg['tracker'].get('triangulation_px', 2.0)

    # ---------------------------------------------------------------- features
    def detect(self, g):
        mask = np.full(g.shape, 255, np.uint8)
        for x, y in self.pts: cv2.circle(mask, (int(x), int(y)), 10, 0, -1)
        n = self.maxf - len(self.pts)
        if n < 50: return
        c = cv2.goodFeaturesToTrack(g, n, 0.003, 10, mask=mask)
        if c is None: return
        c = c[:, 0].astype(np.float32); new = np.arange(self.next_id, self.next_id + len(c)); self.next_id += len(c)
        self.pts = np.vstack([self.pts, c]); self.ids = np.r_[self.ids, new]

    def track(self, g):
        if self.prev is None or not len(self.pts): return
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, self.pts, None, **LK)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(g, self.prev, p1, None, **LK)
        ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - self.pts, axis=1) < 1.0) \
             & (p1[:, 0] >= 0) & (p1[:, 0] < self.W) & (p1[:, 1] >= 0) & (p1[:, 1] < self.H)
        self.pts, self.ids = p1[ok], self.ids[ok]

    def proj(self, R, tv, X):
        Y = X @ R.T + tv; return (Y[:, :2] / Y[:, 2:3]) @ self.K[:2, :2].T + self.K[:2, 2], Y[:, 2]

    # ---------------------------------------------------------------- initialisation
    def try_init(self, fi, t):
        rfi, rt, robs = self.ref
        com = [k for k, d in enumerate(self.ids) if d in robs]
        if len(com) < 80:
            self.ref = (fi, t, dict(zip(self.ids.tolist(), self.pts))); return False
        a = np.array([robs[self.ids[k]] for k in com]); b = self.pts[com]
        if np.median(np.linalg.norm(b - a, axis=1)) < self.init_parallax: return False
        E, m = cv2.findEssentialMat(a, b, self.K, cv2.RANSAC, 0.999, 1.0)
        if E is None or E.shape != (3, 3): return False
        n, R, tvec, m2 = cv2.recoverPose(E, a, b, self.K, mask=m.copy()); inl = m2[:, 0] > 0
        if n < 50: return False
        X, good = self.triangulate(np.eye(3), np.zeros(3), R, tvec[:, 0], a[inl], b[inl])
        if good.sum() < 50: return False
        mp = Map(); tids = self.ids[com][inl][good]
        mp.kfs.append(dict(fi=rfi, t=rt, R=np.eye(3), tv=np.zeros(3), obs=dict(robs)))
        mp.kfs.append(dict(fi=fi, t=t, R=R, tv=tvec[:, 0].copy(), obs=dict(zip(self.ids.tolist(), self.pts))))
        for tid, x in zip(tids, X[good]): mp.pts[int(tid)] = x; mp.first[int(tid)] = 0
        for tid in robs:
            mp.first.setdefault(int(tid), 0)
        for tid in self.ids: mp.first.setdefault(int(tid), 1)
        self.m = mp; self.maps.append(mp); self.R, self.tv = R, tvec[:, 0].copy()
        self.describe(self.prev_g, self.ids, self.pts); self.index_obs(0); self.index_obs(1)
        self.since_kf = 0; self.n_at_kf = len(mp.pts)
        return True

    def triangulate(self, R1, t1, R2, t2, a, b, min_angle=1.0):
        P1 = self.K @ np.hstack([R1, t1[:, None]]); P2 = self.K @ np.hstack([R2, t2[:, None]])
        X = cv2.triangulatePoints(P1, P2, a.T.astype(np.float64), b.T.astype(np.float64)); X = (X[:3] / X[3]).T
        u1, z1 = self.proj(R1, t1, X); u2, z2 = self.proj(R2, t2, X)
        c1, c2 = -R1.T @ t1, -R2.T @ t2; r1, r2 = X - c1, X - c2
        ang = np.degrees(np.arccos(np.clip(np.sum(r1 * r2, 1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1) + 1e-12), -1, 1)))
        good = (z1 > 0) & (z2 > 0) & (np.linalg.norm(u1 - a, axis=1) < self.tri_px) & (np.linalg.norm(u2 - b, axis=1) < self.tri_px) & (ang > min_angle)
        self.last_angle = ang
        return X, good

    # ---------------------------------------------------------------- tracking
    def pnp(self):
        sel = [k for k, d in enumerate(self.ids) if d in self.m.pts]
        strong = [k for k in sel if self.ids[k] not in self.m.weak]
        if len(strong) >= self.strong_pnp and len(strong) < len(sel) and self.cfg_t.get('pnp_weak_fallback', True):
            if self.pnp_sel(strong): return True                # low-parallax depths are biased: avoid them when possible,
            return self.pnp_sel(sel)                            # but they still pin down rotation in fast turns
        if len(strong) >= self.strong_pnp: sel = strong
        return self.pnp_sel(sel)

    def pnp_sel(self, sel):
        self.why = 'few-corr'
        if len(sel) < self.min_inl: return False
        obj = np.array([self.m.pts[self.ids[k]] for k in sel]); img = self.pts[sel].astype(np.float64)
        rv = cv2.Rodrigues(self.R)[0]
        ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, self.K, None, rv.copy(), self.tv.reshape(3, 1).copy(), True,
                                             200, 2.5, 0.999, flags=cv2.SOLVEPNP_ITERATIVE)
        self.why = f'ransac {0 if inl is None else len(inl)}/{len(sel)}'
        if not ok or inl is None or len(inl) < self.min_inl: return False
        inl = inl[:, 0]
        rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], self.K, None, rv, tv)
        Rn = cv2.Rodrigues(rv)[0]; tn = tv[:, 0]
        # reject implausible jumps relative to the map's typical keyframe spacing
        cs = [-k['R'].T @ k['tv'] for k in self.m.kfs[-4:]]
        step = np.median(np.linalg.norm(np.diff(cs, axis=0), axis=1)) if len(cs) > 2 else None
        self.why = 'jump'
        if step and np.linalg.norm((-Rn.T @ tn) - cs[-1]) > 6 * step + 1e-9: return False
        out = np.ones(len(sel), bool); out[inl] = False
        keep = np.ones(len(self.ids), bool); keep[np.array(sel)[out]] = False
        self.pts, self.ids = self.pts[keep], self.ids[keep]
        self.R, self.tv = Rn, tn; self.n_track = len(inl)
        return True

    def need_kf(self):
        self.since_kf += 1
        if self.since_kf < self.cfg_t.get('kf_min_frames', 3): return False
        last = self.m.kfs[-1]['obs']; com = [k for k, d in enumerate(self.ids) if d in last]
        par = np.median(np.linalg.norm(self.pts[com] - np.array([last[self.ids[k]] for k in com]), axis=1)) if com else 99
        c = self.cfg_t
        return (self.n_track < c.get('kf_track_ratio', 0.75) * self.n_at_kf or self.n_track < c.get('kf_min_tracked', 120)
                or par > c.get('kf_parallax_px', 25) or self.since_kf > c.get('kf_max_frames', 20))

    def add_kf(self, fi, t, g):
        mp = self.m; k = len(mp.kfs)
        if self.snap and len(self.pts):                 # undo KLT drift: re-centre tracks on their corners
            p0 = self.pts.reshape(-1, 1, 2).copy()
            p1 = cv2.cornerSubPix(g, p0, (4, 4), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 20, 0.03))[:, 0]
            ok = np.linalg.norm(p1 - self.pts, axis=1) < 2.0
            self.pts[ok] = p1[ok]
        self.search_map(g)
        mp.kfs.append(dict(fi=fi, t=t, R=self.R.copy(), tv=self.tv.copy(), obs=dict(zip(self.ids.tolist(), self.pts))))
        if self.cfg_t.get('place_recognition', False): mp.kfs[-1]['img'] = g      # kept for place recognition
        groups = {}
        for tid in self.ids:
            tid = int(tid)
            if tid in mp.pts and tid not in mp.weak: continue
            f = mp.first.get(tid)
            if f is None or f == k: continue
            groups.setdefault(f, []).append(tid)
        for f, tids in groups.items():
            kf0 = mp.kfs[f]; tids = [d for d in tids if d in kf0['obs']]
            if not tids: continue
            a = np.array([kf0['obs'][d] for d in tids]); b = np.array([mp.kfs[k]['obs'][d] for d in tids])
            X, good = self.triangulate(kf0['R'], kf0['tv'], self.R, self.tv, a, b, self.min_angle)
            for d, x, gd, an in zip(tids, X, good, self.last_angle):
                if not gd: continue
                mp.pts[d] = x
                if an < self.strong_angle: mp.weak.add(d)
                else: mp.weak.discard(d)
        n0 = len(self.ids); self.detect(g)
        for tid in self.ids[n0:]: mp.first[int(tid)] = k
        mp.kfs[k]['obs'].update(zip(self.ids[n0:].tolist(), self.pts[n0:]))
        self.describe(g, self.ids, self.pts)
        self.index_obs(k)
        if self.ground_w > 0: self.fit_ground(k)
        self.local_ba()
        if self.cfg_t.get('kf_cull', 0): self.cull_keyframes(k)
        self.since_kf = 0; self.n_at_kf = sum(1 for d in self.ids if d in mp.pts)

    # ---------------------------------------------------------------- descriptors and map-point search
    def detect_describe(self, g):
        """Corners described exactly like map points (same detector, fixed size, no orientation), so descriptors
        compare: map points are described at Shi-Tomasi corners, so search there too (plus ORB's FAST corners)."""
        kps = []
        if self.cfg_t.get('search_shi_tomasi', True):
            c = cv2.goodFeaturesToTrack(g, 3000, 0.001, 5)
            if c is not None: kps = [cv2.KeyPoint(float(x), float(y), 31) for x, y in c[:, 0]]
        if self.cfg_t.get('search_fast', True): kps = list(kps) + list(self.orb.detect(g, None))
        if not kps: return np.zeros((0, 2), np.float32), None
        kps2, des = self.orb.compute(g, [cv2.KeyPoint(k.pt[0], k.pt[1], 31) for k in kps])
        if des is None: return np.zeros((0, 2), np.float32), None
        return np.array([k.pt for k in kps2], np.float32), des

    def describe(self, g, tids, uv):
        kps = [cv2.KeyPoint(float(x), float(y), 31) for x, y in uv]
        kps2, des = self.orb.compute(g, kps)
        if des is None: return
        pos = {(round(k.pt[0], 2), round(k.pt[1], 2)): d for k, d in zip(kps2, des)}
        for tid, (x, y) in zip(tids, uv):
            d = pos.get((round(float(x), 2), round(float(y), 2)))
            if d is not None: self.m.desc[int(tid)] = d

    def search_map(self, g, radius=12, max_dist=55, only=None):
        """Re-attach map points that lost their KLT track: project them, match ORB descriptors nearby.
        only: restrict the search to these point ids (e.g. the local map)."""
        mp = self.m; tracked = set(self.ids.tolist())
        pool = mp.pts if only is None else only
        cand = [d for d in pool if d in mp.pts and d not in tracked and d in mp.desc]
        if not cand: return 0
        X = np.array([mp.pts[d] for d in cand]); uv, z = self.proj(self.R, self.tv, X)
        vis = (z > 0.05) & (uv[:, 0] > 4) & (uv[:, 0] < self.W - 4) & (uv[:, 1] > 4) & (uv[:, 1] < self.H - 4)
        if not vis.any(): return 0
        kp, des = self.detect_describe(g)
        if des is None or not len(kp): return 0
        from scipy.spatial import cKDTree
        tree = cKDTree(kp); used = set(); new_p, new_i = [], []
        occupied = cKDTree(self.pts) if len(self.pts) else None
        for j in np.where(vis)[0]:
            near = tree.query_ball_point(uv[j], radius)
            if not near: continue
            d0 = mp.desc[cand[j]]
            ham = [cv2.norm(d0, des[n], cv2.NORM_HAMMING) for n in near]
            o = np.argsort(ham)
            if ham[o[0]] > max_dist or near[o[0]] in used: continue
            if len(o) > 1 and ham[o[0]] > 0.8 * ham[o[1]]: continue
            if occupied is not None and occupied.query(kp[near[o[0]]])[0] < 3: continue
            used.add(near[o[0]]); new_p.append(kp[near[o[0]]]); new_i.append(cand[j])
        if new_p:
            self.pts = np.vstack([self.pts, np.array(new_p, np.float32)]); self.ids = np.r_[self.ids, np.array(new_i, int)]
        return len(new_p)

    # ---------------------------------------------------------------- ground height (scale anchor)
    def fit_ground(self, k):
        """Plane under the camera from map points seen in the lower image; stores its normal (camera frame),
        the camera height above it and the inlier points. Sets the map's reference height from early keyframes."""
        mp = self.m; kf = mp.kfs[k]; R, tv = kf['R'], kf['tv']
        tids = [d for d, uv in kf['obs'].items() if uv[1] > 0.55 * self.H and d in mp.pts and d not in mp.weak]
        if len(tids) < 25: return
        Y = np.array([mp.pts[d] for d in tids]) @ R.T + tv; ok = (Y[:, 2] > 0) & (Y[:, 1] > 0); Y = Y[ok]; tids = np.array(tids)[ok]
        if len(Y) < 25: return
        best = None
        for _ in range(120):
            a = Y[self.rng.choice(len(Y), 3, replace=False)]; n = np.cross(a[1] - a[0], a[2] - a[0]); nn = np.linalg.norm(n)
            if nn < 1e-12: continue
            n /= nn; n = n if n[1] > 0 else -n
            if n[1] < 0.8: continue
            h = n @ a[0]; inl = np.abs(Y @ n - h) < 0.04 * abs(h)
            if h > 0 and (best is None or inl.sum() > best[0].sum()): best = (inl, n, h)
        if best is None or best[0].sum() < 20: return
        G = Y[best[0]]; c = G.mean(0); _, _, vt = np.linalg.svd(G - c); n = vt[2] * np.sign(vt[2][1])
        kf['gnd'] = (n, float(n @ c), tids[best[0]].tolist())
        hs = [mp.kfs[j]['gnd'][1] for j in range(len(mp.kfs)) if 'gnd' in mp.kfs[j]]
        if mp.h_ref is None and len(hs) >= 5: mp.h_ref = float(np.median(hs))

    # ---------------------------------------------------------------- bundle adjustment
    def covisible(self, k, n_local, n_fixed, min_shared=15):
        """Keyframes sharing points with keyframe k (ORB-SLAM3 style local map).
        Returns (local, fixed): the most covisible keyframes to optimise, and others that see the same points,
        kept fixed so the window stays anchored to the rest of the map."""
        mp = self.m; cnt = {}
        for d in mp.kfs[k]['obs']:
            if d in mp.pts and d not in mp.weak:
                for j in mp.pobs.get(d, ()):
                    if j != k: cnt[j] = cnt.get(j, 0) + 1
        local = [k] + [j for j, c in sorted(cnt.items(), key=lambda x: -x[1]) if c >= min_shared][:n_local - 1]
        lset = set(local); pts = {d for j in local for d in mp.kfs[j]['obs'] if d in mp.pts and d not in mp.weak}
        fc = {}
        for d in pts:
            for j in mp.pobs.get(d, ()):
                if j not in lset: fc[j] = fc.get(j, 0) + 1
        fixed = [j for j, _ in sorted(fc.items(), key=lambda x: -x[1])][:n_fixed]
        return sorted(local), sorted(fixed)

    def bundle_adjust(self, local, fixed, iters=15, verbose=False):
        mp = self.m
        if not fixed:                                   # gauge: keep the two oldest local keyframes fixed
            if len(local) < 3: return
            fixed, local = local[:2], local[2:]
        kfl = list(local) + list(fixed); nf = len(local); kidx = {k: i for i, k in enumerate(kfl)}
        wk = self.cfg_t.get('ba_weak_min_obs', 0)          # optionally refine low-parallax points too, once seen often enough
        pids = sorted({d for k in local for d in mp.kfs[k]['obs'] if d in mp.pts and
                       (d not in mp.weak or (wk and len(mp.pobs.get(d, ())) >= wk))})
        pidx = {d: i for i, d in enumerate(pids)}
        ok_, op_, uv_ = [], [], []
        for k in kfl:
            for d, uv in mp.kfs[k]['obs'].items():
                if d in pidx: ok_.append(kidx[k]); op_.append(pidx[d]); uv_.append(uv)
        if len(ok_) < 30: return
        ok_ = np.array(ok_); op_ = np.array(op_); uv_ = np.array(uv_, np.float64)
        gk, gp, gn = [], [], []                             # ground rows: keyframe, point, normal
        if self.ground_w > 0 and mp.h_ref:
            for k in kfl:
                if 'gnd' in mp.kfs[k]:
                    n, _, tids = mp.kfs[k]['gnd']
                    for d in tids:
                        if d in pidx: gk.append(kidx[k]); gp.append(pidx[d]); gn.append(n)
        gk = np.array(gk, int); gp = np.array(gp, int); gn = np.array(gn).reshape(-1, 3); href = mp.h_ref or 1.0
        gscale = self.ground_w / (0.02 * href)            # a 2 % height error weighs like 1 px of reprojection
        Rall = np.array([mp.kfs[k]['R'] for k in kfl]); tall = np.array([mp.kfs[k]['tv'] for k in kfl])
        x0 = np.r_[np.concatenate([np.r_[cv2.Rodrigues(mp.kfs[k]['R'])[0][:, 0], mp.kfs[k]['tv']] for k in local]),
                   np.array([mp.pts[d] for d in pids]).ravel()]
        fx = self.K[0, 0]; fy = self.K[1, 1]; cx = self.K[0, 2]; cy = self.K[1, 2]

        def residual(x):
            pose = x[:6 * nf].reshape(nf, 6); X = x[6 * nf:].reshape(-1, 3)
            R = Rall.copy(); tt = tall.copy(); R[:nf] = rodrigues(pose[:, :3]); tt[:nf] = pose[:, 3:]
            Y = np.einsum('nij,nj->ni', R[ok_], X[op_]) + tt[ok_]
            z = np.maximum(Y[:, 2], 1e-6)
            r = np.c_[fx * Y[:, 0] / z + cx - uv_[:, 0], fy * Y[:, 1] / z + cy - uv_[:, 1]].ravel()
            if len(gk):
                G = np.einsum('nij,nj->ni', R[gk], X[gp]) + tt[gk]
                r = np.r_[r, gscale * (np.sum(G * gn, 1) - href)]
            return r

        A = lil_matrix((2 * len(ok_) + len(gk), len(x0)), dtype=int); rows = np.arange(len(ok_)); fr = ok_ < nf
        for r in (0, 1):
            for c in range(6): A[2 * rows[fr] + r, 6 * ok_[fr] + c] = 1
            for c in range(3): A[2 * rows + r, 6 * nf + 3 * op_ + c] = 1
        if len(gk):
            g_rows = 2 * len(ok_) + np.arange(len(gk)); gf = gk < nf
            for c in range(6): A[g_rows[gf], 6 * gk[gf] + c] = 1
            for c in range(3): A[g_rows, 6 * nf + 3 * gp + c] = 1
        res = least_squares(residual, x0, jac_sparsity=A, loss='huber', f_scale=1.5, method='trf', x_scale='jac',
                            max_nfev=iters, xtol=1e-6, ftol=1e-6)
        if verbose:
            r0 = np.linalg.norm(residual(x0)[:2 * len(ok_)].reshape(-1, 2), axis=1); r1 = np.linalg.norm(res.fun[:2 * len(ok_)].reshape(-1, 2), axis=1)
            log('track', f'  BA {len(ok_)} obs: median reprojection {np.median(r0):.2f} -> {np.median(r1):.2f} px')
        x = res.x; pose = x[:6 * nf].reshape(nf, 6); X = x[6 * nf:].reshape(-1, 3)
        for j, k in enumerate(local):
            mp.kfs[k]['R'] = cv2.Rodrigues(pose[j, :3])[0]; mp.kfs[k]['tv'] = pose[j, 3:].copy()
        err = np.linalg.norm(residual(x)[:2 * len(ok_)].reshape(-1, 2), axis=1); bad = set(op_[err > 3.0].tolist())
        for d, i in pidx.items():
            if i in bad: mp.pts.pop(d, None)
            else: mp.pts[d] = X[i]

    def local_ba(self, full=False, iters=15):
        mp = self.m; n = len(mp.kfs)
        if full:
            self.bundle_adjust(list(range(1, n)), [0], iters, verbose=True); return
        if self.covis:
            local, fixed = self.covisible(n - 1, self.window, self.n_fixed)
        else:
            local, fixed = list(range(max(0, n - self.window), n)), []
        self.bundle_adjust(local, fixed, iters)
        last = mp.kfs[-1]; self.R, self.tv = last['R'].copy(), last['tv'].copy()

    def index_obs(self, k):
        for d in self.m.kfs[k]['obs']: self.m.pobs.setdefault(d, []).append(k)

    # ---------------------------------------------------------------- keyframe culling
    def cull_keyframes(self, k):
        """Drop keyframes that add nothing: when nearly all of a keyframe's points are seen by at least three
        other keyframes, it only shortens the baseline inside the optimisation window (ORB-SLAM style)."""
        mp = self.m; share = self.cfg_t.get('kf_cull', 0.9)
        local, _ = self.covisible(k, self.window, 0)
        for j in local:
            if j <= 0 or j >= k - 1 or mp.kfs[j].get('culled'): continue
            pts = [d for d in mp.kfs[j]['obs'] if d in mp.pts and d not in mp.weak]
            if len(pts) < 20: continue
            red = sum(1 for d in pts if sum(1 for q in mp.pobs.get(d, ()) if q != j) >= 3)
            if red >= share * len(pts):
                mp.kfs[j]['culled'] = True; self.n_cull += 1
                for d in mp.kfs[j]['obs']:
                    if d in mp.pobs and j in mp.pobs[d]: mp.pobs[d].remove(j)

    # ---------------------------------------------------------------- local-map tracking
    def track_local_map(self, g):
        """Every few frames: project the points of the keyframes that share most with the latest one and match
        them by descriptor, so each map point keeps being observed for as long as it stays in view; then
        refine the pose with the larger set."""
        mp = self.m; k = len(mp.kfs) - 1
        local, fixed = self.covisible(k, self.cfg_t.get('local_map_kfs', 15), 0)
        ids = {d for j in list(local) + list(fixed) for d in mp.kfs[j]['obs'] if d in mp.pts and d not in mp.weak}
        R0, t0, p0, i0 = self.R.copy(), self.tv.copy(), self.pts.copy(), self.ids.copy()
        n = self.search_map(g, only=ids, radius=self.cfg_t.get('local_map_radius', 8))
        self.n_lm += n
        if n >= 10 and not self.pnp():                       # keep the previous solution if refinement fails
            self.R, self.tv, self.pts, self.ids = R0, t0, p0, i0

    # ---------------------------------------------------------------- bridging thin-map stretches
    def bridge(self, g):
        """PnP failed for lack of map points (common when walking straight ahead: far points have too little
        parallax to triangulate). Estimate the motion since the last keyframe from all tracked corners with an
        essential matrix, take the scale from map points seen in both views (or from the recent speed), and add a
        keyframe so the map refills. Allowed for at most bridge_s seconds after the last PnP success."""
        if self.bridge_s <= 0 or self.t_now - self.last_ok_t > self.bridge_s: return False
        mp = self.m; kf = mp.kfs[-1]; obs = kf['obs']
        com = [k for k, d in enumerate(self.ids) if int(d) in obs]
        if len(com) < 40: return False
        a = np.array([obs[int(self.ids[k])] for k in com], np.float64); b = self.pts[com].astype(np.float64)
        if np.median(np.linalg.norm(a - b, axis=1)) < 3.0: return False      # too little motion to tell
        E, m = cv2.findEssentialMat(a, b, self.K, cv2.RANSAC, 0.999, 1.0)
        if E is None or E.shape != (3, 3): return False
        n, Rr, tr_, m2 = cv2.recoverPose(E, a, b, self.K, mask=m)
        if n < self.cfg_t.get('bridge_min_inliers', 30): return False
        tr_ = tr_[:, 0]; inl = m2[:, 0] > 0
        # scale: depths of known map points in the keyframe vs. their depths with a unit baseline
        P1 = self.K @ np.hstack([np.eye(3), np.zeros((3, 1))]); P2 = self.K @ np.hstack([Rr, tr_[:, None]])
        ids = np.array([int(self.ids[k]) for k in com])
        known = inl & np.array([d in mp.pts and d not in mp.weak for d in ids])
        sc = None
        if known.sum() >= 8:
            X = cv2.triangulatePoints(P1, P2, a[known].T, b[known].T); zu = X[2] / X[3]
            zk = np.array([(kf['R'] @ mp.pts[d] + kf['tv'])[2] for d in ids[known]])
            r = zk / zu; r = r[(zu > 0) & (zk > 0)]
            if len(r) >= 8: sc = float(np.median(r))
        if sc is None:
            if not self.cfg_t.get('bridge_speed_scale', True): return False
            st = self.motion_state(mp, self.t_now)
            if st['v'] <= 0: return False
            sc = st['v'] * (self.t_now - kf['t'])
        R = Rr @ kf['R']; tv = Rr @ kf['tv'] + sc * tr_
        self.R, self.tv = R, tv; self.n_bridge += 1
        if self.since_kf >= 2: self.add_kf(self.fi_now, self.t_now, g)
        return True

    # ---------------------------------------------------------------- relocalisation
    def motion_state(self, mp, t):
        """Last pose and recent speed (map units per second) of a map, used to check a relocalisation."""
        kf = mp.kfs[-1]; C = np.array([-k['R'].T @ k['tv'] for k in mp.kfs[-8:]]); ts = np.array([k['t'] for k in mp.kfs[-8:]])
        v = np.linalg.norm(C[-1] - C[0]) / max(ts[-1] - ts[0], 1e-3) if len(C) > 1 else 0.0
        return dict(C=C[-1], R=kf['R'], t=kf['t'], v=v)

    def reloc_plausible(self, R, tv, t):
        """A relocalised pose must be reachable from the last good one: within a few times the recent speed
        over the gap, and turned by no more than a hand can turn the phone in that time."""
        st = getattr(self, 'lost_state', None)
        if st is None or st['v'] <= 0: return True
        dt = max(t - st['t'], 0.1); C = -R.T @ tv
        dist = np.linalg.norm(C - st['C']); lim = st['v'] * (self.reloc_speed * dt + 0.5)
        ang = np.degrees(np.arccos(np.clip((np.trace(R @ st['R'].T) - 1) / 2, -1, 1)))
        ok = dist <= lim and ang <= 30 + self.reloc_turn * dt
        self.reloc_log.append((round(t, 2), round(dist / max(st['v'] * dt, 1e-6), 2), round(ang, 1), ok))
        return ok

    def relocalise(self, g):
        """Find the lost map again: match ORB features of this frame against its map points' descriptors,
        then PnP RANSAC. On success tracking continues in the same map."""
        mp, _ = self.lost
        if self.reloc_db is None:
            ids = [d for d in mp.pts if d in mp.desc]
            if len(ids) < 50: return False
            self.reloc_db = (np.array(ids), np.array([mp.desc[d] for d in ids]))
        ids, D = self.reloc_db
        kp, des = self.detect_describe(g)
        if des is None or len(kp) < 50: return False
        good = []
        for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des, D, k=2):
            if len(m) == 2 and m[0].distance < 60 and m[0].distance < 0.8 * m[1].distance: good.append(m[0])
        if len(good) < 30: return False
        obj = np.array([mp.pts[ids[m.trainIdx]] for m in good]); img = kp[[m.queryIdx for m in good]].astype(np.float64)
        ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, self.K, None, iterationsCount=300, reprojectionError=3.0, confidence=0.999,
                                             flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < self.reloc_min: return False
        inl = inl[:, 0]; rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], self.K, None, rv, tv)
        R = cv2.Rodrigues(rv)[0]
        if not self.reloc_plausible(R, tv[:, 0], self.t_now): return False
        self.R, self.tv = R, tv[:, 0]
        tids = np.array([ids[good[i].trainIdx] for i in inl]); uv = img[inl].astype(np.float32)
        _, first = np.unique(tids, return_index=True)
        self.pts, self.ids = uv[first], tids[first]
        self.m = mp; self.lost = None; self.reloc_db = None; self.ref = None
        self.n_track = len(self.ids); self.n_at_kf = self.n_track; self.since_kf = 99; self.n_reloc += 1
        self.detect(g)
        for tid in self.ids[len(first):]: mp.first.setdefault(int(tid), len(mp.kfs))
        return True

    # ---------------------------------------------------------------- main step
    def step(self, fi, t, g):
        self.t_now = t; self.fi_now = fi
        self.track(g); self.prev_g = g
        if self.m is None and self.lost is not None:
            if t > self.lost[1]: self.lost = None; self.reloc_db = None
            elif fi % 2 == 0 and self.relocalise(g):
                self.prev = g; return
        if self.m is None:
            if self.ref is None:
                self.detect(g); self.ref = (fi, t, dict(zip(self.ids.tolist(), self.pts)))
            elif self.try_init(fi, t):
                pass
            elif len(self.pts) < 300:
                self.detect(g)
        else:
            ok = self.pnp() or (self.search_map(g) and self.pnp())
            if ok: self.last_ok_t = t
            if ok and self.lm_every and fi % self.lm_every == 0:
                self.track_local_map(g)
            if not ok and self.bridge(g):
                pass
            elif not ok:
                if self.reloc_s > 0:
                    self.lost = (self.m, t + self.reloc_s); self.reloc_db = None
                    self.lost_state = self.motion_state(self.m, t)
                self.m = None; self.pts = np.zeros((0, 2), np.float32); self.ids = np.zeros(0, int)
                self.detect(g); self.ref = (fi, t, dict(zip(self.ids.tolist(), self.pts)))
            elif self.need_kf():
                self.add_kf(fi, t, g)
        self.prev = g


def compact(mp):
    """Remove culled keyframes for good and renumber the rest."""
    keep = [i for i, kf in enumerate(mp.kfs) if not kf.get('culled')]
    if len(keep) == len(mp.kfs): return
    new = {o: n for n, o in enumerate(keep)}; nxt = np.searchsorted(keep, np.arange(len(mp.kfs)))
    mp.kfs = [mp.kfs[i] for i in keep]
    mp.first = {d: int(min(nxt[f], len(keep) - 1)) for d, f in mp.first.items()}
    mp.pobs = {}
    for k, kf in enumerate(mp.kfs):
        for d in kf['obs']: mp.pobs.setdefault(d, []).append(k)


def umeyama(A, B):
    """Similarity (s, R, t) with A ~ s R B + t."""
    ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(a.T @ b / len(A)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / max((b ** 2).sum() / len(A), 1e-12)
    return s, R, ma - s * R @ mb


def _pts_of(mp, kfs):
    ids = sorted({d for k in kfs for d in mp.kfs[k]['obs'] if d in mp.pts and d in mp.desc and d not in mp.weak})
    return np.array(ids, int), (np.array([mp.desc[d] for d in ids]) if ids else None)


def sim3_match(A, kfa, B, kfb, min_inliers=20, same_ids=True, rng=None):
    """Similarity taking map B's frame into map A's, from points seen by keyframes kfa (of A) and kfb (of B):
    shared track ids and ORB descriptor matches, then RANSAC on the 3D points.
    Returns (scale, R, t, {B id: A id} for inliers) or None."""
    rng = rng or np.random.default_rng(0)
    ia, da = _pts_of(A, kfa); ib, db = _pts_of(B, kfb)
    if da is None or db is None: return None
    pairs = []
    if same_ids:                                                         # tracks that lived through a loss
        pos_a = {int(d): j for j, d in enumerate(ia)}
        pairs = [(i, pos_a[int(d)]) for i, d in enumerate(ib) if int(d) in pos_a]
    used = {i for i, _ in pairs}
    pairs += [(m[0].queryIdx, m[0].trainIdx) for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(db, da, k=2)
              if len(m) == 2 and m[0].queryIdx not in used and ia[m[0].trainIdx] != ib[m[0].queryIdx]
              and m[0].distance < 50 and m[0].distance < 0.75 * m[1].distance]
    if len(pairs) < min_inliers: return None
    XB = np.array([B.pts[ib[i]] for i, _ in pairs]); XA = np.array([A.pts[ia[j]] for _, j in pairs])
    ka = list(kfa)[len(list(kfa)) // 2]
    CA = -A.kfs[ka]['R'].T @ A.kfs[ka]['tv']; tau = 0.03 * np.median(np.linalg.norm(XA - CA, axis=1))
    best = None
    for _ in range(400):
        sel = rng.choice(len(pairs), 3, replace=False)
        sc, R, t = umeyama(XA[sel], XB[sel])
        if not np.isfinite(sc) or sc <= 0: continue
        inl = np.linalg.norm(XA - (sc * XB @ R.T + t), axis=1) < tau
        if best is None or inl.sum() > best.sum(): best = inl
    if best is None or best.sum() < min_inliers or best.mean() < 0.3: return None
    sc, R, t = umeyama(XA[best], XB[best])
    inl = np.linalg.norm(XA - (sc * XB @ R.T + t), axis=1) < tau
    if inl.sum() < min_inliers: return None
    return sc, R, t, {int(ib[pairs[i][0]]): int(ia[pairs[i][1]]) for i in np.nonzero(inl)[0]}


def apply_merge(A, B, sc, R, t, ren):
    """Move map B into A's frame (X_A = sc R X_B + t), append its keyframes and fuse the matched points."""
    off = len(A.kfs); ren = dict(ren)
    shared = {int(d) for d in B.pts if int(d) in A.pts} - set(ren)       # same id but not confirmed: keep B's copy apart
    nid = max(max(A.pts, default=0), max(B.pts, default=0)) + 10**7
    for j, d in enumerate(sorted(shared)): ren[d] = nid + j
    for k in B.kfs:
        Rn = k['R'] @ R.T; k['tv'] = sc * k['tv'] - Rn @ t; k['R'] = Rn
        k['obs'] = {ren.get(d, d): uv for d, uv in k['obs'].items()}
        A.kfs.append(k)
    fused = {d for d, a in ren.items() if a in A.pts}
    for d, x in B.pts.items():
        if d in fused: continue
        nd = ren.get(d, d); A.pts[nd] = sc * R @ x + t
        if d in B.weak: A.weak.add(nd)
    for d, f in B.first.items():
        if d not in fused: A.first[ren.get(d, d)] = f + off
    for d, ds in B.desc.items():
        A.desc[ren.get(d, d)] = ds
    A.pobs = {}
    for k, kf in enumerate(A.kfs):
        for d in kf['obs']: A.pobs.setdefault(d, []).append(k)
    return len(fused)


def merge_maps(A, B, n_kf=15, min_inliers=20, max_gap_s=5.0):
    """Join map B onto the end of map A when they see the same scene around the gap between them, and the joined
    path is continuous. Returns a short description of the merge, or None."""
    gap = B.kfs[0]['t'] - A.kfs[-1]['t']
    if gap > max_gap_s: return None
    r = sim3_match(A, range(max(0, len(A.kfs) - n_kf), len(A.kfs)), B, range(min(n_kf, len(B.kfs))), min_inliers)
    if r is None: return None
    sc, R, t, ren = r
    # continuity: B's first camera, moved into A, must be where A could have reached during the gap
    C = np.array([-k['R'].T @ k['tv'] for k in A.kfs[-8:]]); ts = np.array([k['t'] for k in A.kfs[-8:]])
    v = np.linalg.norm(C[-1] - C[0]) / max(ts[-1] - ts[0], 1e-3)
    CA = C[-1]; CB0 = sc * R @ (-B.kfs[0]['R'].T @ B.kfs[0]['tv']) + t
    if np.linalg.norm(CB0 - CA) > v * (3.0 * gap + 1.0): return None
    apply_merge(A, B, sc, R, t, ren)
    return f"{len(ren)} shared points, gap {gap:.1f} s, scale x{sc:.2f}"


def reproj_check(K, A, B, kb, sc, R, t, ren):
    """Median reprojection error (px) of fused points in B's keyframe kb after moving B into A, and their count."""
    kf = B.kfs[kb]; Rn = kf['R'] @ R.T; tn = sc * kf['tv'] - Rn @ t
    e = []
    for db_, da_ in ren.items():
        if db_ in kf['obs']:
            x = Rn @ A.pts[da_] + tn
            if x[2] <= 0: e.append(1e9); continue
            u = K @ x; e.append(np.linalg.norm(u[:2] / u[2] - kf['obs'][db_]))
    return (float(np.median(e)) if e else 1e9), len(e)


def oriented_desc(img, uv, orb):
    """ORB descriptors at given pixel positions, with orientation from the intensity centroid (as ORB does),
    so they can be matched against rotation-invariant ORB features from another view.
    Returns (indices into uv that got a descriptor, descriptors)."""
    H, W = img.shape; r = 15; kps = []
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; disk = xx ** 2 + yy ** 2 <= r * r
    for i, (x, y) in enumerate(uv):
        x, y = int(round(x)), int(round(y))
        if x < r + 16 or y < r + 16 or x >= W - r - 16 or y >= H - r - 16: continue
        p = img[y - r:y + r + 1, x - r:x + r + 1].astype(np.float32) * disk
        ang = np.degrees(np.arctan2((p * yy).sum(), (p * xx).sum())) % 360
        k = cv2.KeyPoint(float(uv[i][0]), float(uv[i][1]), 31, float(ang)); k.class_id = i; kps.append(k)
    if not kps: return [], None
    kps, des = orb.compute(img, kps)
    return ([k.class_id for k in kps], des) if des is not None else ([], None)


def _feat(mp, k, orb):
    """Rotation- and scale-invariant ORB features of a keyframe image (cached on the keyframe)."""
    kf = mp.kfs[k]
    if 'pr' not in kf:
        kp, des = orb.detectAndCompute(kf['img'], None) if 'img' in kf else ([], None)
        kf['pr'] = (np.array([q.pt for q in kp]) if len(kp) else np.zeros((0, 2)), des)
    return kf['pr']


def verify_place(K, A, ka, B, kb, orb, min_inliers=30):
    """Is B's keyframe kb looking at the place seen by A's keyframe ka? Match the two images with invariant ORB,
    lift A's matches to its map points, solve PnP for kb in A's frame, then pair the inliers with B's own points
    at the same pixels and fit the similarity between the two maps' frames.
    Returns (scale, R, t, {B id: A id}, PnP inliers) or None."""
    ub, db_ = _feat(B, kb, orb)
    if db_ is None or len(db_) < min_inliers: return None
    from scipy.spatial import cKDTree
    ao = [(d, u) for d, u in A.kfs[ka]['obs'].items() if d in A.pts]
    bo = [(d, u) for d, u in B.kfs[kb]['obs'].items() if d in B.pts and d not in B.weak]
    if len(ao) < min_inliers or len(bo) < 10 or 'img' not in A.kfs[ka]: return None
    pa_ids, da = oriented_desc(A.kfs[ka]['img'], [u for _, u in ao], orb)
    if da is None or len(da) < min_inliers: return None
    tb = cKDTree(np.array([u for _, u in bo]))
    obj, img, pa = [], [], []
    for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(db_, da, k=2):
        if len(m) < 2 or m[0].distance > 64 or m[0].distance > 0.8 * m[1].distance: continue
        d = ao[pa_ids[m[0].trainIdx]][0]
        obj.append(A.pts[d]); img.append(ub[m[0].queryIdx]); pa.append(d)
    if len(obj) < min_inliers: return None
    obj, img = np.array(obj), np.array(img, np.float64)
    ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K, None, iterationsCount=500, reprojectionError=4.0,
                                         confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < min_inliers: return None
    inl = inl[:, 0]
    XA, XB, ren = [], [], {}
    for i in inl:
        dd, j = tb.query(img[i])
        if dd < 3.0 and bo[j][0] not in ren:
            ren[bo[j][0]] = pa[i]; XA.append(obj[i]); XB.append(B.pts[bo[j][0]])
    if len(ren) < 12: return None
    XA, XB = np.array(XA), np.array(XB)
    rng = np.random.default_rng(0); best = None
    tau = 0.05 * np.median(np.linalg.norm(XA - XA.mean(0), axis=1))
    for _ in range(300):
        sel = rng.choice(len(XA), 3, replace=False); sc, R, t = umeyama(XA[sel], XB[sel])
        if not np.isfinite(sc) or sc <= 0: continue
        good = np.linalg.norm(XA - (sc * XB @ R.T + t), axis=1) < tau
        if best is None or good.sum() > best.sum(): best = good
    if best is None or best.sum() < 10: return None
    sc, R, t = umeyama(XA[best], XB[best])
    keys = list(ren); ren = {keys[i]: ren[keys[i]] for i in np.nonzero(best)[0]}
    return sc, R, t, ren, len(inl)


def place_merge(maps, K, min_gap_s=8.0, min_matches=40, min_inliers=30, stride=2, log_fn=None):
    """Place recognition across maps: for each later map, look for a keyframe whose image matches a keyframe of
    an earlier map (invariant ORB votes), verify it geometrically (PnP into the earlier map, then a similarity
    from points at the same pixels, then reprojection), and merge the later map into the earlier one.
    Returns the remaining maps."""
    bf = cv2.BFMatcher(cv2.NORM_HAMMING); orb = cv2.ORB_create(1000)
    out = []
    for B in maps:
        merged = False
        if out:
            cands = []
            for kb in range(0, len(B.kfs), stride):
                _, db_ = _feat(B, kb, orb)
                if db_ is None: continue
                for ai, A in enumerate(out):
                    for ka in range(0, len(A.kfs), stride):
                        if A.kfs[ka]['t'] > B.kfs[kb]['t'] - min_gap_s: continue
                        _, da = _feat(A, ka, orb)
                        if da is None: continue
                        n = sum(1 for m in bf.knnMatch(db_, da, k=2)
                                if len(m) == 2 and m[0].distance < 64 and m[0].distance < 0.75 * m[1].distance)
                        if n >= min_matches: cands.append((n, ai, ka, kb))
            for n, ai, ka, kb in sorted(cands, reverse=True)[:12]:
                A = out[ai]
                r = verify_place(K, A, ka, B, kb, orb, min_inliers)
                if r is None: continue
                sc, R, t, ren, npnp = r
                med, cnt = reproj_check(K, A, B, kb, sc, R, t, ren)
                if med > 4.0: continue
                apply_merge(A, B, sc, R, t, ren)
                if log_fn: log_fn(f"place recognition: map at {B.kfs[0]['t']:.1f} s sees the place of {A.kfs[ka]['t']:.1f} s "
                                  f"({npnp} PnP inliers, {len(ren)} fused points, reprojection {med:.1f} px, scale x{sc:.2f}); merged")
                merged = True; break
        if not merged: out.append(B)
    for mp in out:
        for kf in mp.kfs: kf.pop('img', None); kf.pop('pr', None)
    return out


def scale_correct(tr, mp, smooth=7):
    """Undo monocular scale drift: rescale trajectory increments (and points, relative to the keyframe where they
    were first seen) so that the camera height above the fitted ground stays at its median value."""
    tr.m = mp
    for k in range(len(mp.kfs)):
        if 'gnd' not in mp.kfs[k]: tr.fit_ground(k)
    ks = [k for k in range(len(mp.kfs)) if 'gnd' in mp.kfs[k]]
    if len(ks) < max(8, len(mp.kfs) // 5): return None
    h = np.array([mp.kfs[k]['gnd'][1] for k in ks])
    gate = tr.cfg_t.get('scale_height_gate', 0) or np.inf; med = np.median(h)
    keep = (h > med / gate) & (h < gate * med)                          # optionally drop outlying ground fits
    if keep.sum() < max(8, len(mp.kfs) // 5): return None
    ks = [k for k, o in zip(ks, keep) if o]; h = h[keep]
    hs = np.array([np.median(h[max(0, i - smooth // 2): i + smooth // 2 + 1]) for i in range(len(h))])
    s = np.clip(np.interp(np.arange(len(mp.kfs)), ks, np.median(hs) / hs), 1 / (tr.cfg_t.get('scale_clip', 0) or np.inf), tr.cfg_t.get('scale_clip', 0) or np.inf)
    C = np.array([-k['R'].T @ k['tv'] for k in mp.kfs]); Cn = C.copy()
    for k in range(1, len(C)): Cn[k] = Cn[k - 1] + 0.5 * (s[k] + s[k - 1]) * (C[k] - C[k - 1])
    for k, kf in enumerate(mp.kfs): kf['tv'] = -kf['R'] @ Cn[k]
    for d, x in list(mp.pts.items()):
        f = mp.first.get(d, 0); mp.pts[d] = Cn[f] + s[f] * (x - C[f])
    return float(s.max() / s.min())


def track_frames(gray_frames, times, K, W, H, cfg):
    """Track a sequence of grayscale frames and run the offline steps (map merging, global BA, scale correction).
    Returns the Tracker; its .maps hold the result."""
    tr = Tracker(K, W, H, cfg)
    for fi, g in enumerate(gray_frames):
        tr.step(fi, times[fi], g)
    for mp in tr.maps: compact(mp)
    if cfg['tracker'].get('merge_maps', True):        # offline: join maps that see the same scene across a gap
        maps = [mp for mp in tr.maps if len(mp.kfs) >= 5]; out = maps[:1]
        for mp in maps[1:]:
            r = merge_maps(out[-1], mp)
            if r: log('track', f"merged map at {mp.kfs[0]['t']:.1f} s into the previous one: {r}")
            else: out.append(mp)
        tr.maps = out
    if cfg['tracker'].get('place_recognition', False):
        tr.maps = place_merge(tr.maps, K, log_fn=lambda m: log('track', m))
    if cfg['tracker'].get('global_ba', True):         # offline: one full bundle adjustment per map
        import time
        for mp in tr.maps:
            if len(mp.kfs) < 5: continue
            t0 = time.time(); tr.m = mp; tr.local_ba(full=True, iters=cfg['tracker'].get('global_ba_iters', 30))
            log('track', f"global BA: {len(mp.kfs)} keyframes, {len(mp.pts)} points, {time.time() - t0:.0f} s")
    if cfg['tracker'].get('scale_correction', True):
        for mp in tr.maps:
            if len(mp.kfs) >= 5:
                r = scale_correct(tr, mp)
                if r: log('track', f"scale correction from ground height: {mp.kfs[0]['t']:.1f}-{mp.kfs[-1]['t']:.1f} s, range x{r:.2f}")
    return tr


def run(ws, cfg, video):
    meta = ws.meta(); T = ws.times(); W, H = scaled_size(meta, cfg['dataset']['width'])
    f = json.load(open(ws.path('sfm', 'calib.json')))['focal_ratio_long'] * max(W, H)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    tr = track_frames(frames(video, W, H, gray=True), T, K, W, H, cfg)
    d = ws.path('track', mkdir=True); kept = 0; ep = meta['epoch']
    for old in __import__('glob').glob(ws.path('track', 'kf_run*')): __import__('os').remove(old)
    for mp in tr.maps:
        if len(mp.kfs) < 5: continue
        with open(ws.path('track', f'kf_run.txt_map{kept}.txt'), 'w') as fh:
            for k in mp.kfs:
                c = -k['R'].T @ k['tv']; q = Rot.from_matrix(k['R'].T).as_quat()
                fh.write(f"{int(round((ep + k['t']) * 1e9))} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
        nobs = {}
        for k in mp.kfs:
            for d_ in k['obs']: nobs[d_] = nobs.get(d_, 0) + 1
        with open(ws.path('track', f'kf_run.txt_map{kept}_points.txt'), 'w') as fh:
            for d_, x in mp.pts.items():
                ft = mp.kfs[mp.first.get(d_, 0)]['t']
                fh.write(f'{ep + ft:.6f} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {nobs.get(d_, 0)}\n')
        log('track', f"map {kept}: {mp.kfs[0]['t']:.1f}-{mp.kfs[-1]['t']:.1f} s, {len(mp.kfs)} keyframes, {len(mp.pts)} points")
        kept += 1
    cov = sum(mp.kfs[-1]['t'] - mp.kfs[0]['t'] for mp in tr.maps if len(mp.kfs) >= 5)
    log('track', f'{kept} map(s), tracked {cov:.1f} of {T[-1]:.1f} s, {tr.n_bridge} bridged frame(s), {tr.n_reloc} relocalisation(s), {sum(1 for r in tr.reloc_log if not r[3])} rejected')
    with open(ws.path('track', 'reloc_log.txt'), 'w') as fh:
        for r in tr.reloc_log: fh.write('%.2f dist/expected=%.2f turn=%.1f %s\n' % r)
