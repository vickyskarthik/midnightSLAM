"""Step 'viewer': a self-contained three.js page (index.html + points.json) for the finished map."""
import base64, glob, json, os, shutil
import numpy as np
from .common import log

TEMPLATE = os.path.join(os.path.dirname(__file__), 'viewer_template.html')


def run(ws, cfg, video, out_dir=None, title=None):
    cam_h = cfg['camera']['height_m']; m = np.load(ws.path('map', 'map.npz'))
    P = [m['P']]; Cc = [m['col']]
    for f in sorted(glob.glob(ws.path('dense', 'dense_*.npz'))):
        d = np.load(f); P.append(d['P']); Cc.append(d['col'])
    P = np.vstack(P).astype(np.float64); Cc = np.vstack(Cc).astype(np.uint8); total = len(P)
    rng = np.random.default_rng(0); k = min(total, cfg['viewer']['max_points']); s = rng.choice(total, k, replace=False)
    X = np.c_[P[s, 0], cam_h - P[s, 1], -P[s, 2]]                 # three.js frame: x right, y up, z towards viewer
    off = X.min(0); q = np.round((X - off) * 100)
    if q.max() >= 65535: raise SystemExit('[viewer] map extent too large for 1 cm quantisation')
    C = m['C']; tr = np.c_[C[:, 0], np.full(len(C), cam_h), -C[:, 2]][::3]
    dist = float(np.sum(np.linalg.norm(np.diff(C[:, [0, 2]], axis=0), axis=1)))
    data = dict(n=int(k), total=int(total), path_m=round(dist), title=title or cfg['render']['title'].split(' - ')[0] + ' - 3D map',
                offset=off.round(3).tolist(), scale=0.01, pos=base64.b64encode(q.astype('<u2').tobytes()).decode(),
                col=base64.b64encode(np.ascontiguousarray(Cc[s]).tobytes()).decode(), traj=np.round(tr, 3).ravel().tolist())
    out = out_dir or ws.path('viewer', mkdir=True); os.makedirs(out, exist_ok=True)
    json.dump(data, open(os.path.join(out, 'points.json'), 'w')); shutil.copy(TEMPLATE, os.path.join(out, 'index.html'))
    log('viewer', f'{out}/index.html ({k:,} of {total:,} points); serve the folder over http to open it')
