"""Step 'render': 1080p demo video.

Camera view | trajectory and sparse map (top-down) | live 3D chase view with a camera model showing the
live frame, followed by an orbit around the finished map.
"""
import glob, json, os, subprocess
import cv2
import numpy as np
from .common import frames, log


def run(ws, cfg, video):
    vo = json.load(open(ws.path('vo', 'vo.json'))); trk = vo['trk']; ntrk = vo['ntrk']
    FOC = vo['focal']; WD, HD = vo['size']
    m = np.load(ws.path('map', 'map.npz')); C = m['C']; YAW = m['yaw']; P = m['P']; PF = m['first']; T = m['t']
    N = len(T); dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, [0, 2]], axis=0), axis=1))]
    cam_h = cfg['camera']['height_m']; rc = cfg['render']
    dense_files = sorted(glob.glob(ws.path('dense', 'dense_*.npz')))
    src = ws.path('privacy', 'anonymised.mp4') if os.path.exists(ws.path('privacy', 'anonymised.mp4')) else video
    if src == video: log('render', 'privacy step not run: the input video is shown as it is')
    outp = ws.path('render', 'demo.mp4')
    OW, OH, TOP = 1920, 1080, 120; CW, MW, RW = 540, 690, 690; PH = OH - TOP
    BG = (22, 19, 17); TXT = (236, 236, 236); SUB = (165, 165, 165); ACC = (60, 200, 255); PATH = (255, 170, 60)
    F = cv2.FONT_HERSHEY_SIMPLEX
    cm = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0]
    def hcol(h): return (110, 110, 110) if h < 0.3 else tuple(int(c) for c in cm[int(np.clip((h - 0.3) / 8, 0, 1) * 220 + 20)])

    # ---------------- points
    hag = cam_h - P[:, 1]; ok = (hag > -0.6) & (hag < 14); P, PF, hag = P[ok].astype(np.float32), PF[ok], hag[ok]
    SCOL = np.array([hcol(h) for h in hag], np.uint8)
    DPs, DCs, DFs = [], [], []
    for f in dense_files:
        d = np.load(f); DPs.append(d['P']); DFs.append(d['first'])
        DCs.append(np.clip(255 * (d['col'][:, ::-1].astype(np.float32) / 255) ** 0.7 * 1.2, 0, 255).astype(np.uint8))   # RGB->BGR, lift shadows
    DP = np.vstack(DPs) if DPs else np.zeros((0, 3), np.float32); DC = np.vstack(DCs) if DCs else np.zeros((0, 3), np.uint8)
    DF = np.concatenate(DFs) if DFs else np.zeros(0, int)
    rng = np.random.default_rng(0)
    LIVE_DENSE = rc['live_dense_points']
    sl = rng.choice(len(DP), min(len(DP), LIVE_DENSE), replace=False)
    AP = np.vstack([P, DP[sl]]); AC = np.vstack([SCOL, DC[sl]]); AF = np.r_[PF, DF[sl]]
    o = np.argsort(AF, kind='stable'); AP, AC, AF = AP[o], AC[o], AF[o]
    TOTAL_POINTS = len(P) + len(DP)
    log('render', f'{len(P):,} sparse + {len(DP):,} dense points ({len(AP):,} in the live view)')

    # ---------------- chase heading = smoothed walking direction (falls back to camera heading when slow)
    wd = np.zeros(N)
    for i in range(N):
        a, b = max(0, i - 15), min(N - 1, i + 15); dv = C[b] - C[a]
        wd[i] = np.arctan2(dv[0], dv[2]) if np.hypot(dv[0], dv[2]) > 0.4 else np.nan
    idx = np.where(~np.isnan(wd))[0]; wd = np.interp(np.arange(N), idx, np.unwrap(wd[idx]))
    CH = np.convolve(np.pad(wd, 40, mode='edge'), np.ones(81) / 81, 'valid')

    # ---------------- top-down static layer
    xs = np.r_[C[:, 0], np.percentile(P[:, 0], [1, 99])]; zs = np.r_[C[:, 2], np.percentile(P[:, 2], [1, 99])]
    cx, cz = (xs.min() + xs.max()) / 2, (zs.min() + zs.max()) / 2
    span = max(xs.max() - xs.min(), zs.max() - zs.min()) + 6
    S = min(MW - 40, PH - 120) / span; mtop = 70; mh = PH - 120
    def m2p(x, z): return (int(round(CW + MW / 2 + (x - cx) * S)), int(round(TOP + mtop + mh / 2 - (z - cz) * S)))
    base = np.zeros((OH, OW, 3), np.uint8); base[:] = BG
    for gx in np.arange(np.floor((cx - span / 2) / 5) * 5, cx + span / 2 + 5, 5):
        u = m2p(gx, 0)[0]
        if CW < u < CW + MW: cv2.line(base, (u, TOP + mtop), (u, TOP + mtop + mh), (44, 39, 35), 1, cv2.LINE_AA)
    for gz in np.arange(np.floor((cz - span / 2) / 5) * 5, cz + span / 2 + 5, 5):
        vv = m2p(0, gz)[1]
        if TOP + mtop <= vv <= TOP + mtop + mh: cv2.line(base, (CW, vv), (CW + MW, vv), (44, 39, 35), 1, cv2.LINE_AA)
    full = np.array([m2p(x, z) for x, z in zip(C[:, 0], C[:, 2])], np.int32)
    cv2.polylines(base, [full.reshape(-1, 1, 2)], False, (78, 72, 68), 1, cv2.LINE_AA)
    u0, v0 = m2p(C[0, 0], C[0, 2]); cv2.circle(base, (u0, v0), 7, (120, 220, 120), 2, cv2.LINE_AA)
    cv2.rectangle(base, (0, 0), (OW, TOP), (14, 12, 11), -1)
    cv2.putText(base, rc['title'], (28, 56), F, 1.2, TXT, 2, cv2.LINE_AA)
    cv2.putText(base, rc['subtitle'],
                (28, 94), F, 0.6, SUB, 1, cv2.LINE_AA)
    for x0, t in [(CW, 'Trajectory + map (top-down)'), (CW + MW, '3D map (live)')]:
        cv2.putText(base, t, (x0 + 18, TOP + 40), F, 0.75, TXT, 2, cv2.LINE_AA)
    cv2.line(base, (CW, TOP), (CW, OH), (0, 0, 0), 2); cv2.line(base, (CW + MW, TOP), (CW + MW, OH), (0, 0, 0), 2)
    u_, v_ = CW + 22, OH - 26
    cv2.line(base, (u_, v_), (u_ + int(10 * S), v_), TXT, 2, cv2.LINE_AA)
    cv2.putText(base, '10 m', (u_ + int(10 * S) + 8, v_ + 5), F, 0.5, TXT, 1, cv2.LINE_AA)
    for k, (lab, h) in enumerate([('ground', 0), ('1 m', 1), ('3 m', 3), ('6 m+', 7)]):
        xx = CW + 230 + k * 105; cv2.circle(base, (xx, v_), 6, hcol(h), -1, cv2.LINE_AA)
        cv2.putText(base, lab, (xx + 11, v_ + 5), F, 0.48, SUB, 1, cv2.LINE_AA)
    SPX = ((P[:, 0] - cx) * S + CW + MW / 2).astype(int); SPY = (TOP + mtop + mh / 2 - (P[:, 2] - cz) * S).astype(int)
    SPOK = (SPX > CW + 1) & (SPX < CW + MW - 2) & (SPY > TOP + 50) & (SPY < OH - 50)

    # ---------------- 3D helpers
    def look_at(eye, target):
        z = target - eye; z /= np.linalg.norm(z)
        x = np.cross([0, 1.0, 0], z); x /= np.linalg.norm(x)      # world y is down -> image x right, y down
        y = np.cross(z, x); return np.stack([x, y, z])
    def project(R, eye, X, f, ox, oy):
        Y = (X - eye) @ R.T; z = Y[:, 2]; ok = z > 0.3; zz = np.where(ok, z, 1)
        return f * Y[:, 0] / zz + ox, f * Y[:, 1] / zz + oy, z, ok
    def splat(img, R, eye, X, cols, f, ox, oy, box, far=90.0, big=10.0):
        x0, y0, x1, y1 = box
        u, v, z, ok = project(R, eye, X, f, ox, oy)
        ok &= (u >= x0 + 1) & (u < x1 - 2) & (v >= y0 + 1) & (v < y1 - 2) & (z < far)
        if not ok.any(): return
        zo = z[ok]; order = np.argsort(-zo); U = u[ok][order].astype(int); V = v[ok][order].astype(int); zo = zo[order]
        fog = np.clip(1.15 - zo / far, 0.35, 1.0)[:, None]
        Cc = (cols[ok][order].astype(np.float32) * fog).astype(np.uint8)
        img[V, U] = Cc; img[V, U + 1] = Cc; img[V + 1, U] = Cc
        nr = zo < big; img[V[nr] + 1, U[nr] + 1] = Cc[nr]; img[V[nr] - 1, U[nr]] = Cc[nr]; img[V[nr], U[nr] - 1] = Cc[nr]

    def draw_camera(img, R, eye, f, ox, oy, i, tex, box):
        a = YAW[i]; fw = np.array([np.sin(a), 0, np.cos(a)]); rg = np.array([np.cos(a), 0, -np.sin(a)]); dn = np.array([0, 1.0, 0])
        c = C[i].astype(float); dpt = 2.0; hw, hh = dpt * WD / 2 / FOC, dpt * HD / 2 / FOC
        corners = np.array([c + dpt * fw + sx * hw * rg + sy * hh * dn for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
        body = np.array([c - (0.02 + dd) * fw + sx * 0.11 * rg + sy * 0.2 * dn for dd in (0, 0.1) for sx in (-1, 1) for sy in (-1, 1)])
        ground = np.array([[c[0] + 0.9 * np.cos(t), cam_h, c[2] + 0.9 * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 48)])
        allp = np.vstack([c[None], corners, body, ground, [[c[0], cam_h, c[2]]]])
        u, v, z, ok = project(R, eye, allp, f, ox, oy)
        if not ok[:13].all(): return
        q = np.c_[u, v]; A = q[0]; Q = q[1:5]; B = q[5:13]; G = q[13:61]; gp = q[61]
        ov = img.copy()
        # ground halo + drop line
        cv2.polylines(img, [G.astype(np.int32).reshape(-1, 1, 2)], True, ACC, 2, cv2.LINE_AA)
        cv2.line(img, tuple(A.astype(int)), tuple(gp.astype(int)), (120, 120, 120), 1, cv2.LINE_AA)
        # translucent view cone
        for k in range(4):
            cv2.fillConvexPoly(ov, np.array([A, Q[k], Q[(k + 1) % 4]], np.int32), ACC, cv2.LINE_AA)
        img[:] = cv2.addWeighted(img, 0.78, ov, 0.22, 0)
        hull = cv2.convexHull(B.astype(np.int32)); cv2.fillConvexPoly(img, hull, (52, 50, 48), cv2.LINE_AA)
        cv2.polylines(img, [hull], True, ACC, 2, cv2.LINE_AA)
        # live image on the image plane
        x0, y0 = np.floor(Q.min(0)).astype(int); x1, y1 = np.ceil(Q.max(0)).astype(int)
        bx0, by0, bx1, by1 = box; x0, y0 = max(x0, bx0), max(y0, by0); x1, y1 = min(x1, bx1 - 1), min(y1, by1 - 1)
        if x1 - x0 > 4 and y1 - y0 > 4:
            h_, w_ = tex.shape[:2]
            Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [w_, 0], [w_, h_], [0, h_]]), np.float32(Q - [x0, y0]))
            warped = cv2.warpPerspective(tex, Hm, (x1 - x0, y1 - y0))
            mask = cv2.warpPerspective(np.full((h_, w_), 255, np.uint8), Hm, (x1 - x0, y1 - y0)) > 128
            roi = img[y0:y1, x0:x1]; roi[mask] = warped[mask]
        cv2.polylines(img, [Q.astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 255), 2, cv2.LINE_AA)
        for k in range(4): cv2.line(img, tuple(A.astype(int)), tuple(Q[k].astype(int)), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(img, tuple(A.astype(int)), 4, ACC, -1, cv2.LINE_AA)

    RX0 = CW + MW; RBOX = (RX0, TOP + 85, OW, OH); RF = 560.0; ROX = RX0 + RW / 2; ROY = TOP + 60 + (PH - 60) * 0.40
    def chase(i):
        a = CH[i]; fh = np.array([np.sin(a), 0, np.cos(a)]); c = C[i]
        eye = c - 5.5 * fh + np.array([0, -2.4, 0]); return look_at(eye, c + 10 * fh + np.array([0, 0.3, 0])), eye

    def path_line(img, R, eye, f, ox, oy, upto, box, step=2):
        pp = C[:upto + 1:step].copy(); pp[:, 1] = cam_h - 0.02          # draw the path on the ground
        if len(pp) < 2: return
        u, v, z, ok = project(R, eye, pp, f, ox, oy)
        ok &= (u > box[0] + 2) & (u < box[2] - 2) & (v > box[1] + 2) & (v < box[3] - 2)
        segs = []; cur = []
        for k in range(len(pp)):
            if ok[k]: cur.append((u[k], v[k]))
            elif len(cur) > 1: segs.append(cur); cur = []
            else: cur = []
        if len(cur) > 1: segs.append(cur)
        for sgm in segs:
            a = np.array(sgm, np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [a], False, (110, 70, 25), 6, cv2.LINE_AA); cv2.polylines(img, [a], False, PATH, 2, cv2.LINE_AA)

    # ---------------- outro: orbit of the full map
    def outro_frames(enc, last_frame):
        OP = np.vstack([P, DP]); OCOL = np.vstack([(SCOL.astype(np.float32) * 0.85).astype(np.uint8), DC])
        lo = np.minimum(C.min(0), np.percentile(OP, 5, axis=0)); hi = np.maximum(C.max(0), np.percentile(OP, 95, axis=0))
        ctr = np.array([(lo[0] + hi[0]) / 2, 0.8, (lo[2] + hi[2]) / 2])
        ext = max(12.0, np.hypot(np.ptp(np.r_[C[:, 0], np.percentile(OP[:, 0], [5, 95])]), np.ptp(np.r_[C[:, 2], np.percentile(OP[:, 2], [5, 95])])))
        rad, elev, fo = ext * 1.0, np.radians(40), 1000.0
        a0 = CH[-1] + np.pi                     # start from behind the final position
        n_fade, n_orbit, n_hold = 18, 420, 60
        title = np.zeros((OH, OW, 3), np.uint8)
        def frame(phi):
            img = np.zeros((OH, OW, 3), np.uint8); img[:] = (16, 14, 13)
            eye = ctr + np.array([rad * np.sin(phi) * np.cos(elev), -rad * np.sin(elev), rad * np.cos(phi) * np.cos(elev)])
            R = look_at(eye, ctr)
            splat(img, R, eye, OP, OCOL, fo, OW / 2, OH / 2 + 50, (0, TOP, OW, OH), far=rad * 2.6, big=rad * 1.6)
            path_line(img, R, eye, fo, OW / 2, OH / 2 + 50, N - 1, (0, TOP, OW, OH), step=3)
            for p_, col_ in [(C[0], (120, 220, 120)), (C[-1], (90, 90, 255))]:
                u, v, z, ok = project(R, eye, p_[None].astype(float), fo, OW / 2, OH / 2 + 50)
                if ok[0]: cv2.circle(img, (int(u[0]), int(v[0])), 9, col_, 3, cv2.LINE_AA)
            cv2.rectangle(img, (0, 0), (OW, TOP), (14, 12, 11), -1)
            cv2.putText(img, 'Final 3D map', (28, 56), F, 1.2, TXT, 2, cv2.LINE_AA)
            cv2.putText(img, f'{TOTAL_POINTS:,} points  |  {dist[-1]:.0f} m walked in {T[-1]:.0f} s  |  start (green), end (red)',
                        (28, 94), F, 0.6, SUB, 1, cv2.LINE_AA)
            return img
        first = frame(a0)
        for k in range(n_fade):
            enc.stdin.write(cv2.addWeighted(last_frame, 1 - k / n_fade, first, k / n_fade, 0).tobytes())
        for k in range(n_orbit):
            phi = a0 + 2 * np.pi * (0.5 - 0.5 * np.cos(np.pi * k / n_orbit))   # ease in/out, one full turn
            enc.stdin.write(frame(phi).tobytes())
        hold = frame(a0 + 2 * np.pi)
        for k in range(n_hold): enc.stdin.write(hold.tobytes())

    # ---------------- main loop
    sc = min(CW / WD, PH / HD); w2, h2 = int(WD * sc) // 2 * 2, int(HD * sc) // 2 * 2; ox_, oy_ = (CW - w2) // 2, (PH - h2) // 2
    gen = frames(src, w2, h2)
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{OW}x{OH}', '-r', '30', '-i', '-',
                            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', outp],
                           stdin=subprocess.PIPE)
    fi = -1; t = 0.0; last = None; curf = None
    while True:
        while fi + 1 < N and T[fi + 1] <= t + 1e-6:
            curf = next(gen, None); fi += 1
            if curf is None: break
        if curf is None or t > T[-1] + 0.05: break
        cam = np.zeros((PH, CW, 3), np.uint8); cam[oy_:oy_ + h2, ox_:ox_ + w2] = curf
        tex = cv2.resize(curf, (max(8, WD // 4), max(8, HD // 4)), interpolation=cv2.INTER_AREA)
        for x, y in trk[str(fi)][::2]: cv2.circle(cam, (int(x * w2 / WD) + ox_, int(y * h2 / HD) + oy_), 2, (80, 255, 120), -1, cv2.LINE_AA)
        ov = cam[:64].copy(); cv2.rectangle(ov, (0, 0), (CW, 64), (0, 0, 0), -1); cam[:64] = cv2.addWeighted(cam[:64], 0.45, ov, 0.55, 0)
        cv2.putText(cam, 'Camera view', (14, 28), F, 0.65, TXT, 2, cv2.LINE_AA)
        cv2.putText(cam, f'tracked points: {ntrk[fi]}', (14, 52), F, 0.5, (80, 255, 120), 1, cv2.LINE_AA)
        fr = base.copy(); fr[TOP:, :CW] = cam
        sm = (PF <= fi) & SPOK
        if sm.any():
            for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]: fr[SPY[sm] + dy, SPX[sm] + dx] = SCOL[sm]
        pth = full[:fi + 1]
        if len(pth) > 1: cv2.polylines(fr, [pth.reshape(-1, 1, 2)], False, PATH, 3, cv2.LINE_AA)
        a = YAW[fi]; u, vv = m2p(C[fi, 0], C[fi, 2]); hf = np.arctan(WD / 2 / FOC)
        p1 = m2p(C[fi, 0] + 4 * np.sin(a - hf), C[fi, 2] + 4 * np.cos(a - hf)); p2 = m2p(C[fi, 0] + 4 * np.sin(a + hf), C[fi, 2] + 4 * np.cos(a + hf))
        ov = fr.copy(); cv2.fillConvexPoly(ov, np.array([(u, vv), p1, p2], np.int32), ACC, cv2.LINE_AA); fr = cv2.addWeighted(fr, 0.65, ov, 0.35, 0)
        cv2.circle(fr, (u, vv), 7, ACC, -1, cv2.LINE_AA); cv2.circle(fr, (u, vv), 7, (255, 255, 255), 1, cv2.LINE_AA)
        # 3D live panel
        R, eye = chase(fi); newn = int(np.searchsorted(AF, fi, side='right'))
        splat(fr, R, eye, AP[:newn], AC[:newn], RF, ROX, ROY, RBOX)
        path_line(fr, R, eye, RF, ROX, ROY, fi, RBOX)
        draw_camera(fr, R, eye, RF, ROX, ROY, fi, tex, RBOX)
        fr[TOP:TOP + 85, RX0 + 2:] = base[TOP:TOP + 85, RX0 + 2:]
        cv2.putText(fr, f'{newn:,} map points', (RX0 + 18, TOP + 68 + 4), F, 0.55, SUB, 1, cv2.LINE_AA)
        spd = (dist[min(N - 1, fi + 15)] - dist[max(0, fi - 15)]) / (T[min(N - 1, fi + 15)] - T[max(0, fi - 15)] + 1e-9)
        for k, (lab, val) in enumerate([('time', f'{T[fi]:5.1f} s'), ('distance', f'{dist[fi]:5.1f} m'), ('speed', f'{spd:4.2f} m/s')]):
            xx = OW - 520 + k * 175
            cv2.putText(fr, lab, (xx, 46), F, 0.55, SUB, 1, cv2.LINE_AA); cv2.putText(fr, val, (xx, 84), F, 0.95, TXT, 2, cv2.LINE_AA)
        enc.stdin.write(fr.tobytes()); last = fr; t += 1 / 30
    if last is None: last = base.copy()
    if rc['outro']: outro_frames(enc, last)
    enc.stdin.close(); enc.wait(); log('render', f'{outp} ({t:.1f} s live' + (' + outro)' if rc['outro'] else ')'))
