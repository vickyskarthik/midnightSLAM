import numpy as np
from midnightslam.tracker import Map, compact


def _kf(t, culled=False):
    kf = dict(fi=int(t * 30), t=t, R=np.eye(3), tv=np.zeros(3), obs={1: np.zeros(2), 2: np.ones(2)})
    if culled: kf['culled'] = True
    return kf


def test_compact_survives_dangling_first():
    # regression: relocalisation could record a first-keyframe index that was never created
    mp = Map(); mp.kfs = [_kf(0), _kf(1, culled=True), _kf(2)]
    mp.pts = {1: np.zeros(3), 2: np.ones(3)}; mp.first = {1: 1, 2: 3}
    compact(mp)
    assert len(mp.kfs) == 2 and all(0 <= f < 2 for f in mp.first.values())
    assert mp.first[1] == 1                      # re-anchored to the next live keyframe


def test_compact_clamps_without_culling():
    mp = Map(); mp.kfs = [_kf(0), _kf(1)]; mp.pts = {1: np.zeros(3)}; mp.first = {1: 5}
    compact(mp)
    assert mp.first[1] == 1
