"""Step 'vio': visual-inertial tracking with ORB-SLAM3 when the video comes with a phone IMU recording.

The IMU gives metric scale and the gravity direction, so the stitch step can scale and level the map from it
instead of assuming a camera height. Runs only if:
  - imu.recording points at an OpenCamera Sensors recording (or <video stem>_{gyro,accel,timestamps}.csv
    sit next to the video), or imu.euroc points at a ready EuRoC folder with mav0/cam0 and mav0/imu0, and
  - imu.binary (ORB-SLAM3 Examples/Monocular-Inertial/mono_inertial_euroc, built with the save-all-maps patch)
    and orbslam.vocabulary are set.

Output in vio/: kf_run.txt_mapN.txt keyframe trajectories (body/IMU poses, metres, gravity along -z of the
VIO world), with timestamps converted to the video timeline so the stitch step can use them like ORB-SLAM3's.
"""
import glob, json, os, subprocess
import numpy as np
from .common import scaled_size, log
from . import imu

SETTINGS = """%YAML:1.0
File.version: "1.0"
Camera.type: "PinHole"
Camera1.fx: {fx:.4f}
Camera1.fy: {fy:.4f}
Camera1.cx: {cx:.4f}
Camera1.cy: {cy:.4f}
Camera1.k1: {k1:.6f}
Camera1.k2: {k2:.6f}
Camera1.p1: 0.0
Camera1.p2: 0.0
Camera.width: {w}
Camera.height: {h}
Camera.fps: {fps:.0f}
Camera.RGB: 0
IMU.T_b_c1: !!opencv-matrix
  rows: 4
  cols: 4
  dt: f
  data: [{tbc}]
IMU.InsertKFsWhenLost: 0
IMU.NoiseGyro: {ng:.3e}
IMU.NoiseAcc: {na:.3e}
IMU.GyroWalk: {gw:.3e}
IMU.AccWalk: {aw:.3e}
IMU.Frequency: {hz:.1f}
ORBextractor.nFeatures: {nf}
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 15
ORBextractor.minThFAST: 5
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
"""


def configured(cfg, video):
    c = cfg.get('imu') or {}
    if c.get('euroc'): return True
    files, _ = imu.find_recording(video, c.get('recording'))
    return files is not None


def available(cfg):
    c = cfg.get('imu') or {}; voc = cfg['orbslam'].get('vocabulary')
    return bool(c.get('binary') and voc and os.path.exists(c['binary']) and os.path.exists(voc))


def write_settings(path, cfg, W, H, fps, hz, focal_ratio):
    c = cfg['imu']; cam = c.get('camera') or {}
    f = focal_ratio * max(W, H)
    vals = dict(fx=cam.get('fx', f), fy=cam.get('fy', f), cx=cam.get('cx', W / 2), cy=cam.get('cy', H / 2),
                k1=cam.get('k1', 0.0), k2=cam.get('k2', 0.0), w=W, h=H, fps=fps, hz=hz,
                tbc=', '.join(f'{v:.6f}' for v in np.array(c['T_b_c'], float).ravel()),
                ng=c['noise_gyro'], na=c['noise_acc'], gw=c['gyro_walk'], aw=c['acc_walk'], nf=c.get('features', 1500))
    open(path, 'w').write(SETTINGS.format(**vals))


def run(ws, cfg, video):
    if not configured(cfg, video):
        log('vio', 'skipped (no IMU recording next to the video; see kit/RECORDING_PROTOCOL.md)'); return
    if not available(cfg):
        log('vio', 'IMU recording found, but imu.binary / orbslam.vocabulary are not set: skipped'); return
    c = cfg['imu']; meta = ws.meta(); W, H = scaled_size(meta, cfg['dataset']['width'])
    d = ws.path('vio', mkdir=True)
    for old in glob.glob(os.path.join(d, 'kf_run*')): os.remove(old)
    if c.get('euroc'):
        root = os.path.expanduser(c['euroc']); info = None
        hz = c.get('rate_hz') or 200.0; fps = meta['fps']
    else:
        files, _ = imu.find_recording(video, c.get('recording'))
        root = ws.path('vio', 'euroc')
        frames_src = ws.path('privacy', 'anonymised.mp4') if os.path.exists(ws.path('privacy', 'anonymised.mp4')) else video
        info = imu.convert(frames_src, files['gyro'], files['accel'], files['timestamps'], root, W,
                           log=lambda m: log('vio', m))
        hz, fps = info['imu_hz'], info['fps']; W, H = info['size']
        json.dump(dict(frame_ns=info['frame_ns']), open(ws.path('vio', 'frames.json'), 'w'))
    times = os.path.join(root, 'times.txt')
    if not os.path.exists(times):                                        # EuRoC folder without times.txt
        ts = [l.split(',')[0] for l in open(os.path.join(root, 'mav0/cam0/data.csv')) if not l.startswith('#')]
        open(ws.path('vio', 'times.txt'), 'w').write('\n'.join(ts) + '\n'); times = ws.path('vio', 'times.txt')
    focal = json.load(open(ws.path('sfm', 'calib.json')))['focal_ratio_long'] if os.path.exists(ws.path('sfm', 'calib.json')) \
        else cfg['camera']['focal_guess_ratio']
    yml = ws.path('vio', 'settings.yaml'); write_settings(yml, cfg, W, H, fps, hz, focal)
    log('vio', f'ORB-SLAM3 monocular-inertial on {root}')
    with open(ws.path('vio', 'orbslam.log'), 'w') as lg:
        subprocess.run([c['binary'], cfg['orbslam']['vocabulary'], yml, root, times, 'run'],
                       cwd=d, stdout=lg, stderr=subprocess.STDOUT, timeout=7200)
    maps = sorted(glob.glob(os.path.join(d, 'kf_run.txt_map*[0-9].txt')))
    if info is not None: to_video_time(ws, maps, np.array(info['frame_ns'], np.int64))
    n = [len(np.loadtxt(m, ndmin=2)) for m in maps]
    log('vio', f'{len(maps)} map(s) saved, {sum(n)} keyframes' + ('' if maps else ' - did IMU initialisation fail? see vio/orbslam.log'))


def to_video_time(ws, maps, frame_ns):
    """Rewrite keyframe timestamps from the IMU clock to the video timeline (frame i of the video <-> frame_ns[i])."""
    T = ws.times(); ep = ws.meta()['epoch']; n = min(len(T), len(frame_ns))
    for m in maps:
        a = np.loadtxt(m, ndmin=2)
        if not len(a): continue
        i = np.clip(np.searchsorted(frame_ns[:n], a[:, 0].astype(np.int64)), 0, n - 1)
        j = np.clip(i - 1, 0, n - 1); i = np.where(np.abs(frame_ns[j] - a[:, 0]) < np.abs(frame_ns[i] - a[:, 0]), j, i)
        a[:, 0] = np.round((ep + T[i]) * 1e9)
        np.savetxt(m, a, fmt=['%d'] + ['%.9f'] * (a.shape[1] - 1))
