"""Tracker behaviour on rendered sequences with exactly known motion (see synthetic.py).

Each test isolates one condition. Error is ATE after a similarity alignment, as % of path length."""
import io, contextlib
import numpy as np, cv2, pytest
import synthetic as S
from midnightslam import config, dataset_bench as db

N = 150


def track(path, degrade=None, preset=None):
    frames, t, gt = S.sequence(path, n=N)
    if degrade: frames = [degrade(x) for x in frames]
    cfg = config.load(preset); cfg['tracker']['scale_correction'] = False
    with contextlib.redirect_stdout(io.StringIO()):
        trajs = db.run_tracker(frames, t, S.K, S.W, S.H, cfg)
    r = db.score(trajs, gt, t[-1], 0.0, 1.0)
    L = np.linalg.norm(np.diff(gt[:, 1:], axis=0), axis=1).sum()
    return r['n_maps'], r['coverage'], r['ate_tw_m'] / L


SIDEWAYS = lambda s: (np.array([3 * s - 1.5, 0, 0]), np.eye(3))
FORWARD = lambda s: (np.array([0, 0, 4 * s]), np.eye(3))
WALK = lambda s: (np.array([0.05 * np.sin(40 * s), 0.03 * np.sin(57 * s), 4 * s]), S.yaw(0.06 * np.sin(33 * s)))


@pytest.mark.parametrize('name,path', [('sideways', SIDEWAYS), ('forward', FORWARD), ('handheld walk', WALK)])
def test_translation(name, path):
    maps, cov, err = track(path)
    assert maps == 1 and cov > 0.95 and err < 0.01, (name, maps, cov, err)


@pytest.mark.parametrize('name,degrade', [
    ('noise', lambda x: np.clip(x + np.random.default_rng(1).normal(0, 8, x.shape), 0, 255).astype(np.uint8)),
    ('motion blur 15 px', lambda x: cv2.filter2D(x, -1, np.r_[np.zeros((7, 15)), np.full((1, 15), 1 / 15), np.zeros((7, 15))].astype(np.float32))),
    ('low light', lambda x: np.clip(x * 0.3 + np.random.default_rng(2).normal(0, 4, x.shape), 0, 255).astype(np.uint8)),
])
def test_image_degradations(name, degrade):
    maps, cov, err = track(WALK, degrade)
    assert maps == 1 and cov > 0.95 and err < 0.01, (name, maps, cov, err)


def test_slow_pan_with_translation():
    maps, cov, err = track(lambda s: (np.array([0.6 * s, 0, 0]), S.yaw(np.radians(10 * N / 30) * (s - 0.5))))
    assert maps == 1 and cov > 0.95 and err < 0.03, (maps, cov, err)


@pytest.mark.xfail(strict=True, reason='known weakness: rotation-dominant motion starves the map '
                                       '(no baseline to triangulate new points); the main cause of TUM fr1_desk/room failures')
def test_fast_pan_little_translation():
    maps, cov, err = track(lambda s: (np.array([0.6 * s, 0, 0]), S.yaw(np.radians(40 * N / 30) * (s - 0.5))))
    assert maps == 1 and cov > 0.95 and err < 0.03, (maps, cov, err)
