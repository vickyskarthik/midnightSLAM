"""Step 'track': run the configured keyframe tracker (tracker.backend: own | orbslam3 | none)."""
from .common import log


def run(ws, cfg, video):
    b = cfg['tracker']['backend']
    if b == 'own':
        from . import tracker; tracker.run(ws, cfg, video)
    elif b == 'orbslam3':
        from . import orbslam; orbslam.run(ws, cfg, video)
    else:
        log('track', 'skipped (tracker.backend is none)')
