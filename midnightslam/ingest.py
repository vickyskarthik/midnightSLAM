"""Step 'ingest': probe the video, store timestamps and metadata."""
import json, shutil
import numpy as np
from .common import probe, log


def run(ws, cfg, video):
    ts, epoch, w, h = probe(video)
    np.save(ws.path('input', 'ts.npy'), ts)
    meta = dict(video=video, epoch=epoch, width=w, height=h, frames=int(len(ts)), duration=float(ts[-1]),
                fps=float((len(ts) - 1) / ts[-1]) if ts[-1] > 0 else 30.0)
    json.dump(meta, open(ws.path('input', 'meta.json'), 'w'), indent=1)
    log('ingest', f"{len(ts)} frames, {ts[-1]:.1f} s, {w}x{h} upright, {meta['fps']:.1f} fps average")
