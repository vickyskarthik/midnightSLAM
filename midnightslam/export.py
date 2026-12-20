"""Step 'export': upright grayscale frames in EuRoC layout (+ TUM list) for external SLAM tools."""
import os
import cv2
from .common import frames, scaled_size, log


def run(ws, cfg, video):
    meta = ws.meta(); ts = ws.times(); W, H = scaled_size(meta, cfg['dataset']['width'])
    d = ws.path('dataset', 'mav0', 'cam0', 'data', mkdir=True)
    base = meta['epoch'] * 10 ** 9
    rows = []
    for i, g in enumerate(frames(video, W, H, gray=True)):
        ns = base + int(round(ts[i] * 1e9)); fn = f'{ns}.png'
        cv2.imwrite(os.path.join(d, fn), g, [cv2.IMWRITE_PNG_COMPRESSION, 3]); rows.append((ns, fn))
    with open(ws.path('dataset', 'mav0', 'cam0', 'data.csv'), 'w') as f:
        f.write('#timestamp [ns],filename\n'); f.writelines(f'{n},{fn}\n' for n, fn in rows)
    with open(ws.path('dataset', 'times.txt'), 'w') as f: f.writelines(f'{n}\n' for n, _ in rows)
    with open(ws.path('dataset', 'rgb.txt'), 'w') as f:
        f.write('# timestamp filename\n'); f.writelines(f'{n / 1e9:.6f} mav0/cam0/data/{fn}\n' for n, fn in rows)
    log('export', f'{len(rows)} frames at {W}x{H}')
