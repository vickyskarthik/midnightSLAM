"""Step 'orbslam': optional ORB-SLAM3 monocular run on the exported dataset (cross-check and gap filling).

Needs an ORB-SLAM3 build with the save-all-maps patch (third_party/build_orbslam3.sh), which writes every
Atlas map's keyframes and map points.
"""
import glob, json, os, subprocess
from .common import scaled_size, log

YAML = """%YAML:1.0
File.version: "1.0"
Camera.type: "PinHole"
Camera1.fx: {f:.3f}
Camera1.fy: {f:.3f}
Camera1.cx: {cx:.3f}
Camera1.cy: {cy:.3f}
Camera1.k1: 0.0
Camera1.k2: 0.0
Camera1.p1: 0.0
Camera1.p2: 0.0
Camera.width: {w}
Camera.height: {h}
Camera.fps: {fps:.0f}
Camera.RGB: 0
ORBextractor.nFeatures: 1500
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


def available(cfg):
    c = cfg['orbslam']
    ok = bool(c.get('binary') and c.get('vocabulary') and os.path.exists(c['binary']) and os.path.exists(c['vocabulary']))
    return ok if c.get('enabled', 'auto') == 'auto' else bool(c['enabled']) and ok


def run(ws, cfg, video):
    if not available(cfg):
        log('orbslam', 'skipped (set orbslam.binary and orbslam.vocabulary to enable)'); return
    meta = ws.meta(); W, H = scaled_size(meta, cfg['dataset']['width'])
    f = json.load(open(ws.path('sfm', 'calib.json')))['focal_ratio_long'] * max(W, H)
    d = ws.path('orb', mkdir=True)
    for old in glob.glob(os.path.join(d, 'kf_run*')): os.remove(old)
    yml = ws.path('orb', 'settings.yaml')
    open(yml, 'w').write(YAML.format(f=f, cx=W / 2, cy=H / 2, w=W, h=H, fps=meta['fps']))
    with open(ws.path('orb', 'orbslam.log'), 'w') as lg:
        subprocess.run([cfg['orbslam']['binary'], cfg['orbslam']['vocabulary'], yml, ws.path('dataset'),
                        ws.path('dataset', 'times.txt'), 'run'], cwd=d, stdout=lg, stderr=subprocess.STDOUT, timeout=3600)
    maps = sorted(glob.glob(os.path.join(d, 'kf_run.txt_map*[0-9].txt')))
    log('orbslam', f'{len(maps)} map(s) saved' + ('' if maps else ' - is the save-all-maps patch applied?'))
