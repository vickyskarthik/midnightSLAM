"""Step 'sfm': COLMAP structure from motion on the VO keyframes (self-calibrating a single camera)."""
import json, os, shutil
import cv2
import numpy as np
from .common import frames, scaled_size, log


def run(ws, cfg, video):
    import pycolmap
    meta = ws.meta(); c = cfg['sfm']; W, H = scaled_size(meta, c['width'])
    vo = json.load(open(ws.path('vo', 'vo.json'))); kf = set(vo['kf'])
    img = ws.path('sfm', 'images', mkdir=True)
    for i, im in enumerate(frames(video, W, H)):
        if i in kf: cv2.imwrite(os.path.join(img, f'{i:06d}.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    db = ws.path('sfm', 'db.db'); out = ws.path('sfm', 'sparse', mkdir=True)
    if os.path.exists(db): os.remove(db)
    shutil.rmtree(out); os.makedirs(out)
    f0 = cfg['camera']['focal_guess_ratio'] * max(W, H)
    eo = pycolmap.FeatureExtractionOptions(); eo.sift.max_num_features = c['max_features']
    ro = pycolmap.ImageReaderOptions(); ro.camera_model = 'SIMPLE_RADIAL'; ro.camera_params = f'{f0},{W / 2},{H / 2},0'
    pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro, extraction_options=eo)
    so = pycolmap.SequentialPairingOptions(); so.overlap = c['overlap']; so.quadratic_overlap = True
    pycolmap.match_sequential(db, pairing_options=so)
    if hasattr(pycolmap, 'set_random_seed'): pycolmap.set_random_seed(0)
    # COLMAP's default start needs 16 deg between the first two views, which walking forward may never give;
    # if nothing usable comes out, retry with gentler start conditions
    attempts = [dict(), dict(init_min_tri_angle=8.0, init_min_num_inliers=60, init_max_forward_motion=0.99),
                dict(init_min_tri_angle=4.0, init_min_num_inliers=30, init_max_forward_motion=0.999)]
    for a, opts in enumerate(attempts):
        shutil.rmtree(out); os.makedirs(out)
        mo = pycolmap.IncrementalPipelineOptions(); mo.ba_refine_focal_length = True; mo.ba_refine_extra_params = True
        for key, v in opts.items(): setattr(mo.mapper, key, v)
        recs = pycolmap.incremental_mapping(db, img, out, options=mo)
        ratios, kept = [], []
        for k, r in sorted(recs.items()):
            n = r.num_reg_images()
            log('sfm', f'sub-model {k}: {n} images, {r.num_points3D()} points, reprojection {r.compute_mean_reprojection_error():.2f}px')
            if n >= c['min_images']:
                kept.append(k); ratios += [cam.params[0] / max(cam.width, cam.height) for cam in r.cameras.values()] * n
        if kept: break
        if a + 1 < len(attempts): log('sfm', f'no usable sub-model; retrying with gentler start conditions ({a + 2}/{len(attempts)})')
    if not kept: raise SystemExit('[sfm] no usable sub-model; the footage may be too dark, blurry or fast')
    json.dump(dict(focal_ratio_long=float(np.median(ratios)), models=kept), open(ws.path('sfm', 'calib.json'), 'w'))
    log('sfm', f'self-calibrated focal = {np.median(ratios):.3f} x long side; usable sub-models {kept}')
