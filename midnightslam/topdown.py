"""Step 'topdown': top-down map image (points coloured by height above ground, camera path)."""
import cv2
import numpy as np
from .common import log


def run(ws, cfg, video):
    d = np.load(ws.path('map', 'map.npz')); T = d['t']; out = ws.path('map', 'topdown.png')
    cam_h = cfg['camera']['height_m']
    P, C = d['P'], d['C']
    hag = cam_h - P[:, 1]                       # height above ground (y is down, ground at y=+1.4)
    keep = (hag > -0.6) & (hag < 14)
    P, hag = P[keep], hag[keep]
    xs = np.r_[P[:, 0], C[:, 0]]; zs = np.r_[P[:, 2], C[:, 2]]
    x0, x1 = np.percentile(xs, [0.5, 99.5]); z0, z1 = np.percentile(zs, [0.5, 99.5])
    pad = 4; x0 -= pad; x1 += pad; z0 -= pad; z1 += pad
    S = 22.0                                  # px per metre
    Wd, Hd = int((x1 - x0) * S), int((z1 - z0) * S)
    HDR = 120; FTR = 90
    img = np.full((Hd + HDR + FTR, Wd, 3), (22, 18, 16), np.uint8)
    def px(x, z): return (int((x - x0) * S), int(HDR + (z1 - z) * S))
    for gx in np.arange(np.ceil(x0 / 5) * 5, x1, 5):
        cv2.line(img, px(gx, z0), px(gx, z1), (44, 38, 34), 1, cv2.LINE_AA)
    for gz in np.arange(np.ceil(z0 / 5) * 5, z1, 5):
        cv2.line(img, px(x0, gz), px(x1, gz), (44, 38, 34), 1, cv2.LINE_AA)
    cmap = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0]
    order = np.argsort(hag)
    for i in order:
        h = hag[i]; u, v = px(P[i, 0], P[i, 2])
        if h < 0.3: col, r = (110, 110, 110), 2
        else:
            col = tuple(int(c) for c in cmap[int(np.clip((h - 0.3) / 8.0, 0, 1) * 220 + 20)]); r = 2
        cv2.circle(img, (u, v), r, col, -1, cv2.LINE_AA)
    pts = np.array([px(x, z) for x, z in zip(C[:, 0], C[:, 2])], np.int32)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (255, 255, 255), 5, cv2.LINE_AA)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (60, 90, 255), 3, cv2.LINE_AA)
    F = cv2.FONT_HERSHEY_SIMPLEX
    tstep = max(1, int(round(T[-1] / 9)))
    for s in range(tstep, int(T[-1]), tstep):
        i = np.searchsorted(T, s); u, v = pts[i]
        cv2.circle(img, (u, v), 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(img, f'{s} s', (u + 8, v - 6), F, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    u, v = pts[0]; cv2.circle(img, (u, v), 10, (120, 220, 120), 3, cv2.LINE_AA)
    cv2.putText(img, 'START', (u + 14, v + 20), F, 0.6, (120, 220, 120), 2, cv2.LINE_AA)
    u, v = pts[-1]; cv2.circle(img, (u, v), 10, (90, 90, 255), 3, cv2.LINE_AA)
    cv2.putText(img, 'END', (u + 14, v + 6), F, 0.6, (90, 90, 255), 2, cv2.LINE_AA)
    cv2.putText(img, 'Environment map (top-down)', (24, 48), F, 1.1, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(img, f'{len(P)} sparse map points | path {np.sum(np.linalg.norm(np.diff(C[:, [0, 2]], axis=0), axis=1)):.0f} m',
                (24, 84), F, 0.55, (170, 170, 170), 1, cv2.LINE_AA)
    y = HDR + Hd + 40
    cv2.line(img, (24, y), (24 + int(10 * S), y), (240, 240, 240), 3)
    cv2.putText(img, '10 m', (34 + int(10 * S), y + 6), F, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(img, 'grid 5 m', (24, y + 34), F, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
    lx = 24 + int(10 * S) + 120
    cv2.circle(img, (lx, y), 5, (110, 110, 110), -1, cv2.LINE_AA); cv2.putText(img, 'ground', (lx + 12, y + 6), F, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    lx += 100
    for k, h in enumerate([0.5, 2, 4, 8]):
        col = tuple(int(c) for c in cmap[int(np.clip((h - 0.3) / 8.0, 0, 1) * 220 + 20)])
        cv2.circle(img, (lx + k * 90, y), 6, col, -1, cv2.LINE_AA)
        cv2.putText(img, f'{h:g} m', (lx + k * 90 + 12, y + 6), F, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(img, 'height above ground', (lx, y + 34), F, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.polylines(img, [np.array([[lx + 400, y], [lx + 440, y]], np.int32).reshape(-1, 1, 2)], False, (60, 90, 255), 3, cv2.LINE_AA)
    cv2.putText(img, 'camera path', (lx + 448, y + 6), F, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.imwrite(out, img)
    log('topdown', out)
