"""Step 'dense': OpenMVS multi-view stereo per sub-model, moved into the stitched world frame.

Only cameras up to a detected registration failure are used. Images come from the anonymised video when
the privacy step has produced one, so blurred regions stay blurred in the point colours.
"""
import glob, json, os, pickle, shutil, subprocess
import cv2
import numpy as np
from .common import frames, scaled_size, log


def bins(cfg):
    d = cfg['dense'].get('openmvs_bin')
    if not d: return None
    i, dn = os.path.join(d, 'InterfaceCOLMAP'), os.path.join(d, 'DensifyPointCloud')
    return (i, dn) if os.path.exists(i) and os.path.exists(dn) else None


def available(cfg):
    ok = bins(cfg) is not None
    return ok if cfg['dense'].get('enabled', 'auto') == 'auto' else bool(cfg['dense']['enabled']) and ok


def source_video(ws, video):
    a = ws.path('privacy', 'anonymised.mp4')
    return a if os.path.exists(a) else video


def to_world(ws, cfg, k, ply):
    from plyfile import PlyData
    tf = pickle.load(open(ws.path('map', 'transforms.pkl'), 'rb'))[k]
    m = np.load(ws.path('map', 'map.npz')); C, YAW = m['C'], m['yaw']; cam_h = cfg['camera']['height_m']
    v = PlyData.read(ply)['vertex'].data
    x = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64); col = np.stack([v['red'], v['green'], v['blue']], 1).astype(np.uint8)
    X1 = (tf['L'] @ x.T).T * tf['s']; P = (tf['R2'] @ (X1 - tf['am']).T).T + tf['aw']; P[:, 1] -= tf['ysh']
    hag = cam_h - P[:, 1]
    from scipy.spatial import cKDTree
    dd, _ = cKDTree(C[:, [0, 2]]).query(P[:, [0, 2]])
    ok = (dd < cfg['dense']['max_distance_m']) & (hag > -0.6) & (hag < 24); P, col = P[ok], col[ok]
    first = np.full(len(P), 10 ** 9, np.int64)       # first frame whose 20 m / +-32 deg view cone holds the point
    for f in range(0, len(C), 3):
        a = YAW[f]; dx, dz = P[:, 0] - C[f, 0], P[:, 2] - C[f, 2]
        fw = dx * np.sin(a) + dz * np.cos(a); lat = dx * np.cos(a) - dz * np.sin(a)
        vis = (fw > 0.3) & (fw < 20) & (np.abs(lat) < fw * np.tan(np.radians(32))) & (first > f); first[vis] = f
    first[first == 10 ** 9] = len(C) - 1
    np.savez(ws.path('dense', f'dense_{k}.npz'), P=P.astype(np.float32), col=col, first=first)
    return len(P)


def run(ws, cfg, video):
    if not available(cfg):
        log('dense', 'skipped (set dense.openmvs_bin to the OpenMVS bin folder to enable)'); return
    import pycolmap
    iface, dens = bins(cfg); meta = ws.meta(); W, H = scaled_size(meta, cfg['sfm']['width'])
    tfs = pickle.load(open(ws.path('map', 'transforms.pkl'), 'rb'))
    src = source_video(ws, video)
    need = {}
    for k, tf in tfs.items():
        r = pycolmap.Reconstruction(ws.path('sfm', 'sparse', str(k)))
        for im in r.images.values(): need[int(os.path.splitext(im.name)[0])] = im.name
    img = ws.path('dense', 'images', mkdir=True)
    for i, im in enumerate(frames(src, W, H)):
        if i in need: cv2.imwrite(os.path.join(img, need[i]), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    total = 0
    for k, tf in sorted(tfs.items()):
        d = ws.path('dense', f'model_{k}'); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)   # no stale depth maps
        r = pycolmap.Reconstruction(ws.path('sfm', 'sparse', str(k)))
        if tf.get('cut_frame') is not None:
            for fid in [im.frame_id for im in r.images.values() if int(os.path.splitext(im.name)[0]) > tf['cut_frame']]:
                r.deregister_frame(fid)
        sub = os.path.join(d, 'sparse_in'); shutil.rmtree(sub, ignore_errors=True); os.makedirs(sub); r.write(sub)
        und = os.path.join(d, 'undist'); shutil.rmtree(und, ignore_errors=True)
        pycolmap.undistort_images(und, sub, img)
        rr = pycolmap.Reconstruction(os.path.join(und, 'sparse')); txt = os.path.join(und, 'sparse_txt'); os.makedirs(txt); rr.write_text(txt)
        shutil.move(os.path.join(und, 'sparse'), os.path.join(und, 'sparse_bin')); shutil.move(txt, os.path.join(und, 'sparse'))
        with open(os.path.join(d, 'openmvs.log'), 'w') as lg:
            subprocess.run([iface, '-i', und, '-o', 'scene.mvs', '--image-folder', os.path.join(und, 'images'), '-w', d],
                           stdout=lg, stderr=subprocess.STDOUT, check=True)
            subprocess.run([dens, 'scene.mvs', '-w', d, '--resolution-level', str(cfg['dense']['resolution_level']),
                            '--number-views', '6', '--number-views-fuse', '3', '--estimate-colors', '2', '-v', '1'],
                           stdout=lg, stderr=subprocess.STDOUT, check=True)
        n = to_world(ws, cfg, k, os.path.join(d, 'scene_dense.ply')); total += n
        log('dense', f'sub-model {k}: {n:,} points ({rr.num_reg_images()} cameras)')
    log('dense', f'{total:,} dense points in total')
