import numpy as np
from scipy.spatial.transform import Rotation as Rot

from midnightslam.tracker import umeyama
from midnightslam.dataset_bench import ate


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(1)
    B = rng.normal(size=(50, 3))
    R = Rot.from_euler('xyz', [10, -40, 25], degrees=True).as_matrix()
    A = 2.5 * B @ R.T + np.array([1.0, -2.0, 0.5])
    s, R2, t = umeyama(A, B)
    assert abs(s - 2.5) < 1e-9 and np.allclose(R2, R) and np.allclose(A, s * B @ R2.T + t)


def test_ate_ignores_scale_and_frame():
    t = np.linspace(0, 10, 101)
    P = np.c_[np.cos(t), np.sin(t), 0.1 * t]
    gt = np.c_[t, 3 * P @ Rot.from_euler('z', 70, degrees=True).as_matrix().T + 5]
    rmse, path, n = ate(t, P, gt)
    assert rmse < 1e-9 and n == 101 and path > 0
