#!/usr/bin/env python3
"""
Calibrate the phone camera from a short video of a printed checkerboard.

Record in EXACTLY the video mode you will use for SLAM (same resolution, fps, lens, stabilisation off),
slowly moving the phone so the board covers the centre, all four corners and the edges, at several tilts.

Usage:
    python3 calibrate_camera.py board.mp4 --cols 9 --rows 6 --square 0.025 [--width 540]
cols/rows = INNER corners. --width must match the width you give ocs_to_euroc.py.
Prints fx, fy, cx, cy, k1, k2, p1, p2 in ORB-SLAM3 settings format.
"""
import argparse, subprocess
import numpy as np
import cv2

ap = argparse.ArgumentParser()
ap.add_argument('video'); ap.add_argument('--cols', type=int, default=9); ap.add_argument('--rows', type=int, default=6)
ap.add_argument('--square', type=float, default=0.025); ap.add_argument('--width', type=int, default=0)
ap.add_argument('--every', type=int, default=10, help='use every Nth frame')
a = ap.parse_args()

vf = f'scale={a.width}:-2' if a.width else 'null'
info = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height:stream_side_data=rotation',
                       '-of', 'default=nw=1', a.video], capture_output=True, text=True).stdout
d = dict(l.split('=') for l in info.split() if '=' in l)
W, H = int(d['width']), int(d['height'])
if abs(int(float(d.get('rotation', 0)))) in (90, 270): W, H = H, W
if a.width: H = int(round(H * a.width / W / 2)) * 2; W = a.width
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', a.video, '-vf', vf.replace('-2', str(H)) if a.width else 'null',
                      '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], stdout=subprocess.PIPE)
objp = np.zeros((a.rows * a.cols, 3), np.float32)
objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square
obj, img = [], []; i = 0
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
while True:
    b = p.stdout.read(W * H)
    if len(b) < W * H: break
    i += 1
    if i % a.every: continue
    g = np.frombuffer(b, np.uint8).reshape(H, W)
    ok, c = cv2.findChessboardCornersSB(g, (a.cols, a.rows), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        obj.append(objp); img.append(c.astype(np.float32))
print(f'board found in {len(img)} frames')
if len(img) < 15: raise SystemExit('Need at least 15 good views; record a longer, slower sweep.')
rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, (W, H), None, None, flags=cv2.CALIB_FIX_K3)
print(f'RMS reprojection error: {rms:.3f} px (aim for < 0.5)')
k1, k2, p1, p2 = dist.ravel()[:4]
print(f'\nCamera.width: {W}\nCamera.height: {H}\nCamera1.fx: {K[0,0]:.3f}\nCamera1.fy: {K[1,1]:.3f}\n'
      f'Camera1.cx: {K[0,2]:.3f}\nCamera1.cy: {K[1,2]:.3f}\nCamera1.k1: {k1:.6f}\nCamera1.k2: {k2:.6f}\n'
      f'Camera1.p1: {p1:.6f}\nCamera1.p2: {p2:.6f}')
