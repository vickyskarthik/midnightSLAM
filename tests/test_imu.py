import os, subprocess
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from midnightslam import imu
from midnightslam.stitch import imu_level_and_scale

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_imu_levelling_recovers_scale_and_gravity():
    rng = np.random.default_rng(0)
    # ground-truth world: gravity along -z, camera walks 10 m along x at 1.4 m height, points around it
    t = np.linspace(0, 10, 60); Cw = np.c_[t, np.zeros_like(t), np.full_like(t, 1.4)]
    Pw = np.c_[rng.uniform(0, 10, 300), rng.uniform(-3, 3, 300), rng.uniform(0, 3, 300)]
    # an arbitrary sub-model frame: X_model = (R0 X_world + t0) / 3.7
    R0 = Rot.from_euler('xyz', [40, -25, 70], degrees=True).as_matrix(); t0 = np.array([2.0, -1.0, 5.0])
    to_m = lambda X: (X @ R0.T + t0) / 3.7
    m = dict(ids=np.arange(60), cs=to_m(Cw), pts=to_m(Pw), Rs=np.array([np.eye(3)] * 60))
    # VIO: metric, gravity -z; body attitude R_wb = R_wc R_bc^T with R_wc = R_wm R_mc (R_mc = I here), R_wm = R0^T
    R_bc = np.diag([1.0, -1.0, -1.0]); q = Rot.from_matrix(np.array([R0.T @ R_bc.T] * 60)).as_quat()
    vio = [dict(t=t, P=Cw, q=q)]
    how = imu_level_and_scale(m, t, vio, [0, 0, -1], R_bc)
    assert how is not None and abs(m['s'] - 3.7) < 1e-6
    # after levelling, the stitch convention is gravity along +y: heights of points are a shifted copy of world z
    h = -m['P'][:, 1]; z = Pw[:, 2]
    assert np.allclose(h - h.mean(), z - z.mean(), atol=1e-6)


def test_imu_levelling_rejects_poor_fit():
    t = np.linspace(0, 10, 60); C = np.c_[t, np.zeros_like(t), np.zeros_like(t)]
    bent = np.c_[t, np.sin(t) * 3, np.zeros_like(t)]          # a different path shape
    m = dict(ids=np.arange(60), cs=C, pts=C.copy(), Rs=np.array([np.eye(3)] * 60))
    assert imu_level_and_scale(m, t, [dict(t=t, P=bent)], [0, 0, -1]) is None


def test_imu_levelling_rejects_wrong_extrinsics():
    t = np.linspace(0, 10, 60); C = np.c_[t, np.zeros_like(t), np.zeros_like(t)]
    Rs = np.array([Rot.from_euler('z', 30 * np.sin(k), degrees=True).as_matrix() for k in t])  # camera turns (needed to see R_bc)
    m = dict(ids=np.arange(60), cs=C, pts=C.copy(), Rs=Rs)
    q = Rot.from_matrix(Rs).as_quat()                                         # consistent with R_bc = I
    assert imu_level_and_scale(m, t, [dict(t=t, P=C, q=q)], [0, 0, -1], np.eye(3)) is not None
    wrong = Rot.from_euler('x', 90, degrees=True).as_matrix()                 # but a wrong camera->IMU rotation
    assert imu_level_and_scale(m, t, [dict(t=t, P=C, q=q)], [0, 0, -1], wrong) is None


def test_convert_open_camera_sensors(tmp_path):
    vid = tmp_path / 'clip.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', os.path.join(ROOT, 'sample', 'parking_14s.mp4'), '-t', '1',
                    '-an', str(vid)], check=True)
    n = int(subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
                            'stream=nb_read_frames', '-of', 'csv=p=0', str(vid)], capture_output=True, text=True).stdout)
    t0 = 10**12; tf = t0 + 10**8 + np.arange(n) * 33_333_333
    tg = np.arange(t0, tf[-1] + 10**8, 5_000_000); ta = tg + 1_000_000
    np.savetxt(tmp_path / 'clip_gyro.csv', np.c_[np.zeros((len(tg), 3)), tg], fmt=['%.6f'] * 3 + ['%d'], delimiter=',')
    np.savetxt(tmp_path / 'clip_accel.csv', np.c_[np.tile([0, 9.81, 0], (len(ta), 1)), ta], fmt=['%.6f'] * 3 + ['%d'], delimiter=',')
    np.savetxt(tmp_path / 'clip_timestamps.csv', tf, fmt='%d')
    files, missing = imu.find_recording(str(vid))
    assert files and not missing
    info = imu.convert(str(vid), files['gyro'], files['accel'], files['timestamps'], str(tmp_path / 'eu'), 270, log=lambda m: None)
    assert info['size'][0] == 270 and abs(info['imu_hz'] - 200) < 1 and len(info['frame_ns']) == n
    rows = [l for l in open(tmp_path / 'eu/mav0/cam0/data.csv') if not l.startswith('#')]
    assert len(rows) == info['n_frames'] > 0.8 * n
    assert len(os.listdir(tmp_path / 'eu/mav0/cam0/data')) >= len(rows)
