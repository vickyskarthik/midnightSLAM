"""Tiny renderer for tracker tests: textured panels at known 3D positions, seen by a camera on a known path.

Every frame is rendered exactly (perspective warp of each panel's texture, far to near), so a tracker run can be
scored against the true camera centres without any dataset noise or calibration error.
"""
import numpy as np
import cv2

K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]); W, H = 640, 480


def make_scene(n=60, seed=0, x=(-6, 6), y=(-2.5, 2.5), z=(4, 14), size=(0.8, 2.0)):
    """Panels facing the camera (normal along -z): list of (4 corner points, texture)."""
    rng = np.random.default_rng(seed); panels = []
    for _ in range(n):
        c = np.array([rng.uniform(*x), rng.uniform(*y), rng.uniform(*z)]); s = rng.uniform(*size) / 2
        a = rng.uniform(-0.6, 0.6)                                   # some yaw, so panels are not all parallel
        u = np.array([np.cos(a), 0, np.sin(a)]) * s; v = np.array([0, 1, 0]) * s
        corners = np.array([c - u - v, c + u - v, c + u + v, c - u + v])
        tex = rng.integers(0, 256, (64, 64), np.uint8)
        tex = cv2.resize(cv2.GaussianBlur(tex, (0, 0), 1.2), (256, 256), interpolation=cv2.INTER_CUBIC)
        panels.append((corners, cv2.normalize(tex, None, 20, 235, cv2.NORM_MINMAX)))
    return panels


def look(R_wc):
    """World->camera rotation from a camera->world rotation."""
    return R_wc.T


def yaw(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def render(panels, R, t, bg=110):
    """Image of the scene for world->camera pose (R, t)."""
    img = np.full((H, W), bg, np.uint8)
    C = -R.T @ t
    order = sorted(range(len(panels)), key=lambda i: -np.linalg.norm(panels[i][0].mean(0) - C))
    src = np.float32([[0, 0], [255, 0], [255, 255], [0, 255]])
    for i in order:
        X, tex = panels[i]; Xc = X @ R.T + t
        if (Xc[:, 2] < 0.3).any(): continue
        uv = (Xc @ K.T)[:, :2] / Xc[:, 2:3]
        if (uv[:, 0].max() < 0) or (uv[:, 0].min() > W) or (uv[:, 1].max() < 0) or (uv[:, 1].min() > H): continue
        Hm = cv2.getPerspectiveTransform(src, np.float32(uv))
        warped = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full((256, 256), 255, np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST)
        img[mask > 0] = warped[mask > 0]
    return img


def sequence(path, n=150, fps=30.0, seed=0, **scene):
    """Frames, times and ground truth (t, x, y, z of the camera centre) for a camera path.
    path(s) -> (C, R_wc) for s in [0, 1]."""
    panels = make_scene(seed=seed, **scene); frames, gt = [], []
    for i in range(n):
        C, Rwc = path(i / (n - 1)); R = Rwc.T; t = -R @ C
        frames.append(render(panels, R, t)); gt.append([i / fps, *C])
    return frames, np.arange(n) / fps, np.array(gt)
