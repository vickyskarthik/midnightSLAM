"""Shared helpers: workspace layout, video probing and frame decoding."""
import json, os, subprocess
from datetime import datetime
import numpy as np


class Workspace:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def path(self, *parts, mkdir=False):
        p = os.path.join(self.root, *parts)
        os.makedirs(p if mkdir else os.path.dirname(p), exist_ok=True)
        return p

    def meta(self):
        return json.load(open(self.path('input', 'meta.json')))

    def times(self):
        return np.load(self.path('input', 'ts.npy'))


def probe(video):
    """Frame timestamps (s), epoch (unix s) and upright frame size."""
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'frame=pts_time', '-of', 'csv=p=0', video], capture_output=True, text=True, check=True).stdout
    ts = np.array([float(l.split(',')[0]) for l in out.split() if l.strip() and l.split(',')[0] != 'N/A'])
    info = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_streams',
                                      '-show_format', '-of', 'json', video], capture_output=True, text=True, check=True).stdout)
    st = info['streams'][0]; w, h = int(st['width']), int(st['height'])
    rot = 0
    for sd in st.get('side_data_list', []):
        if 'rotation' in sd: rot = int(float(sd['rotation']))
    rot = int(float(st.get('tags', {}).get('rotate', rot)))
    if abs(rot) % 180 == 90: w, h = h, w
    ct = st.get('tags', {}).get('creation_time') or info['format'].get('tags', {}).get('creation_time')
    try:
        epoch = int(datetime.fromisoformat(ct.replace('Z', '+00:00')).timestamp()) if ct else 0
    except ValueError:
        epoch = 0
    return ts - ts[0], epoch, w, h


def scaled_size(meta, width):
    h = int(round(meta['height'] * width / meta['width'] / 2)) * 2
    return width, h


def frames(video, w, h, gray=False):
    """Yield every decoded frame (no duplication or dropping), upright, resized to w x h."""
    ch = 1 if gray else 3
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', video, '-fps_mode', 'passthrough', '-an', '-vf', f'scale={w}:{h}',
                          '-f', 'rawvideo', '-pix_fmt', 'gray' if gray else 'bgr24', '-'], stdout=subprocess.PIPE)
    n = w * h * ch
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n: break
            a = np.frombuffer(b, np.uint8)
            yield a.reshape(h, w) if gray else a.reshape(h, w, 3)
    finally:
        p.kill()


def log(step, msg):
    print(f'[{step}] {msg}', flush=True)
