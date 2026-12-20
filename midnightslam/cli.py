"""midnightslam command line.

    midnightslam run VIDEO --out WORKSPACE [--config my.yaml] [--steps vo,sfm] [--from stitch] [--force]
    midnightslam steps
    midnightslam config > my.yaml
"""
import argparse, importlib, os, shutil, sys, time

os.environ.setdefault('GLOG_minloglevel', '2')      # keep COLMAP's own logging quiet
from . import __version__, config
from .common import Workspace

# step name, module, file that marks it done, what it does
STEPS = [
    ('ingest', 'ingest', 'input/meta.json', 'probe the video: timestamps, size, recording time'),
    ('privacy', 'privacy', 'privacy/anonymised.mp4', 'blur faces, people and number plates (optional)'),
    ('export', 'export', 'dataset/times.txt', 'EuRoC / TUM dataset of upright grayscale frames'),
    ('vo', 'vo', 'vo/vo.json', 'visual odometry with a guessed focal length'),
    ('sfm', 'sfm', 'sfm/calib.json', 'structure from motion on the keyframes, self-calibration'),
    ('vo2', 'vo', 'vo/.calibrated', 'visual odometry again with the calibrated focal length'),
    ('track', 'track', 'track/.done', 'keyframe tracker (own, or ORB-SLAM3): cross-check and gap filling'),
    ('vio', 'vio', 'vio/.done', 'visual-inertial tracking when a phone IMU recording comes with the video (optional)'),
    ('stitch', 'stitch', 'map/map.npz', 'failure check, levelling, scale, stitching into one map'),
    ('topdown', 'topdown', 'map/topdown.png', 'top-down map image'),
    ('dense', 'dense', 'dense/.done', 'dense reconstruction per sub-model (optional)'),
    ('render', 'render', 'render/demo.mp4', 'three-panel demo video with a final orbit'),
    ('viewer', 'viewer', 'viewer/index.html', 'three.js web viewer of the map'),
]
NAMES = [s[0] for s in STEPS]


def main(argv=None):
    ap = argparse.ArgumentParser(prog='midnightslam', description='3D mapping from a handheld phone video.')
    ap.add_argument('--version', action='version', version=__version__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='run the pipeline on a video')
    r.add_argument('video'); r.add_argument('--out', required=True, help='workspace folder for all outputs')
    r.add_argument('--config', help='YAML file overriding default.yaml')
    r.add_argument('--steps', help=f'comma-separated subset of: {",".join(NAMES)}')
    r.add_argument('--from', dest='start', choices=NAMES, help='start at this step')
    r.add_argument('--force', action='store_true', help='rerun steps that already have output')
    sub.add_parser('steps', help='list the pipeline steps')
    sub.add_parser('config', help='print the default configuration')
    a = ap.parse_args(argv)

    if a.cmd == 'steps':
        for n, _, _, d in STEPS: print(f'{n:9s} {d}')
        return
    if a.cmd == 'config':
        sys.stdout.write(open(config.DEFAULT).read()); return

    if not os.path.exists(a.video): sys.exit(f'video not found: {a.video}')
    for tool in ('ffmpeg', 'ffprobe'):
        if not shutil.which(tool): sys.exit(f'{tool} is required')
    cfg = config.load(a.config); ws = Workspace(a.out); video = os.path.abspath(a.video)
    todo = NAMES if not a.steps else [s.strip() for s in a.steps.split(',')]
    bad = [s for s in todo if s not in NAMES]
    if bad: sys.exit(f'unknown step(s): {bad}')
    if a.start: todo = [s for s in todo if NAMES.index(s) >= NAMES.index(a.start)]
    t_all = time.time()
    for name, mod, marker, desc in STEPS:
        if name not in todo: continue
        if os.path.exists(ws.path(marker)) and not a.force:
            print(f'[{name}] already done, skipping (use --force to rerun)'); continue
        t0 = time.time(); print(f'[{name}] {desc}', flush=True)
        src = video
        if name in ('export', 'vo', 'vo2', 'sfm') and os.path.exists(ws.path('privacy', 'anonymised.mp4')):
            src = ws.path('privacy', 'anonymised.mp4')      # everything downstream sees blurred frames
        importlib.import_module(f'.{mod}', __package__).run(ws, cfg, src)
        if name == 'vo2': open(ws.path('vo', '.calibrated'), 'w').write('1')
        if name == 'dense': open(ws.path('dense', '.done'), 'w').write('1')
        if name == 'track': open(ws.path('track', '.done'), 'w').write('1')
        if name == 'vio': os.makedirs(ws.path('vio'), exist_ok=True); open(ws.path('vio', '.done'), 'w').write('1')
        print(f'[{name}] {time.time() - t0:.0f} s', flush=True)
    print(f'done in {time.time() - t_all:.0f} s - outputs in {ws.root}')
