"""End-to-end run on the bundled 14 s sample (about a minute on a laptop CPU)."""
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_sample_end_to_end(tmp_path):
    out = tmp_path / 'ws'
    subprocess.run([sys.executable, '-m', 'midnightslam', 'run', os.path.join(ROOT, 'sample', 'parking_14s.mp4'),
                    '--out', str(out), '--config', os.path.join(ROOT, 'sample', 'sample.yaml')], check=True, cwd=ROOT)
    s = json.load(open(out / 'map' / 'summary.json'))
    assert 11 < s['path_m'] < 17, s['path_m']              # the camera walked about 14 m
    assert s['sparse_points'] > 300                    # varies by machine: COLMAP's result is not bit-identical
    for f in ('map/map.npz', 'map/sparse_map.ply', 'map/topdown.png', 'render/demo.mp4', 'viewer/index.html'):
        assert (out / f).exists(), f
    # the tracker must cover nearly all of the clip and agree with COLMAP (catches accuracy regressions;
    # thresholds are loose because COLMAP's own result differs between machines)
    from midnightslam import bench
    from midnightslam.common import Workspace
    r = bench.compare(Workspace(str(out)), 'track')
    assert r['tracked_s'] > 0.8 * r['duration_s'], r['tracked_s']
    good = [p for p in r['pairs'] if p['cams'] >= 15]
    assert good, r['pairs']
    assert max(p['rmse_pct'] for p in good) < 5.0, [round(p['rmse_pct'], 2) for p in good]
