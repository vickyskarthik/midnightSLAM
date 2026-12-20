#!/usr/bin/env python3
"""
Sanity-check a phone recording before running VIO: estimates
  1. the camera-to-IMU rotation R_bc (camera axes -> IMU/device axes), and
  2. the time offset between frame and IMU timestamps,
by matching the camera's rotation rate (from the images) against the gyro.

If R_bc is not close to the expected diag(1,-1,-1) (upright portrait, back camera) or the offset is
more than ~20 ms, fix that before running ORB-SLAM3 / OpenVINS, or they will diverge.

Usage:
    python3 imu_cam_check.py EUROC_DIR --fx 900 --fy 900 --cx 270 --cy 480 [--step 1]
Prints the 4x4 T_b_c1 block ready for the ORB-SLAM3 settings file (translation left at 0).
"""
import argparse, os
import numpy as np
import cv2


def load(euroc):
    cams = [l.strip().split(',') for l in open(os.path.join(euroc, 'mav0/cam0/data.csv')) if l[0] != '#']
    imu = np.loadtxt(os.path.join(euroc, 'mav0/imu0/data.csv'), delimiter=',', comments='#')
    return [(int(t), os.path.join(euroc, 'mav0/cam0/data', f)) for t, f in cams], imu


def cam_rates(frames, K, step):
    LK = dict(winSize=(21, 21), maxLevel=3)
    out = []; prev = None
    for t, f in frames[::step]:
        g = cv2.imread(f, 0)
        if prev is not None:
            p0 = cv2.goodFeaturesToTrack(prev[1], 400, 0.01, 10)
            if p0 is not None and len(p0) > 30:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev[1], g, p0, None, **LK)
                ok = st[:, 0] == 1
                if ok.sum() > 30:
                    a, b = p0[ok, 0], p1[ok, 0]
                    # rotation from the infinite homography is robust when translation is small
                    H, m = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
                    if H is not None:
                        R = np.linalg.inv(K) @ H @ K; U, _, Vt = np.linalg.svd(R); R = U @ Vt
                        if np.linalg.det(R) < 0: R = -R
                        dt = (t - prev[0]) * 1e-9
                        # R maps points cam(k-1)->cam(k); camera rotated by R^T: w_c = rotvec(R^T)/dt
                        w = cv2.Rodrigues(R.T)[0][:, 0] / dt
                        out.append(((t + prev[0]) // 2, w))
        prev = (t, g)
    ts = np.array([x[0] for x in out], np.int64); W = np.array([x[1] for x in out])
    return ts, W


def kabsch(A, B):          # find R minimising |R A - B|
    U, _, Vt = np.linalg.svd(B.T @ A)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('euroc'); ap.add_argument('--fx', type=float, required=True); ap.add_argument('--fy', type=float)
    ap.add_argument('--cx', type=float, required=True); ap.add_argument('--cy', type=float, required=True)
    ap.add_argument('--step', type=int, default=1)
    a = ap.parse_args(); fy = a.fy or a.fx
    K = np.array([[a.fx, 0, a.cx], [0, fy, a.cy], [0, 0, 1]])
    frames, imu = load(a.euroc)
    tc, wc = cam_rates(frames, K, a.step)
    ti = imu[:, 0].astype(np.int64); wi = imu[:, 1:4]
    # time offset: cross-correlate |w| on a 1 ms grid
    grid = np.arange(max(tc[0], ti[0]), min(tc[-1], ti[-1]), 1_000_000)
    mc = np.interp(grid, tc, np.linalg.norm(wc, axis=1)); mi = np.interp(grid, ti, np.linalg.norm(wi, axis=1))
    mc -= mc.mean(); mi -= mi.mean()
    lags = np.arange(-200, 201)            # +-200 ms
    cc = [np.dot(mc[max(0, -l):len(mc) - max(0, l)], mi[max(0, l):len(mi) - max(0, -l)]) for l in lags]
    lag_ms = int(lags[int(np.argmax(cc))])
    # rotation: Kabsch on matched vectors (gyro resampled at camera times + lag)
    wi_c = np.stack([np.interp(tc + lag_ms * 1_000_000, ti, wi[:, k]) for k in range(3)], 1)
    # low-pass both (0.3 s box) so translation-induced noise in the image rates averages out
    dtm = np.median(np.diff(tc)) * 1e-9; k = max(1, int(round(0.3 / dtm)))
    box = np.ones(k) / k
    wc = np.stack([np.convolve(wc[:, j], box, 'same') for j in range(3)], 1)
    wi_c = np.stack([np.convolve(wi_c[:, j], box, 'same') for j in range(3)], 1)
    sel = np.linalg.norm(wc, axis=1) > 0.1      # only clearly rotating moments
    R = kabsch(wc[sel], wi_c[sel])
    for _ in range(3):                          # robust re-fit: drop the worst 20 %
        r_ = np.linalg.norm((R @ wc.T).T - wi_c, axis=1); keep = sel & (r_ < np.percentile(r_[sel], 80))
        R = kabsch(wc[keep], wi_c[keep])
    res = np.median(np.linalg.norm((R @ wc[sel].T).T - wi_c[sel], axis=1))
    expected = np.diag([1., -1., -1.])
    ang = np.degrees(np.linalg.norm(cv2.Rodrigues(R @ expected.T)[0]))
    sv = np.linalg.svd(wc[keep], compute_uv=False); exc = sv[2] / sv[0]
    print(f'camera rate samples: {len(tc)} ({keep.sum()} used); rotation excitation ratio {exc:.2f} '
          f'(weakest/strongest axis, want > 0.25)')
    print(f'time offset: IMU clock = camera clock {lag_ms:+d} ms   (timeshift_cam_imu = {lag_ms / 1000:+.3f} s)')
    print(f'R_bc (camera -> IMU):\n{np.round(R, 3)}')
    print(f'differs from upright-portrait expectation diag(1,-1,-1) by {ang:.1f} deg; '
          f'median gyro residual {res:.3f} rad/s')
    T = np.eye(4); T[:3, :3] = R
    print('\nORB-SLAM3 settings block:\nIMU.T_b_c1: !!opencv-matrix\n  rows: 4\n  cols: 4\n  dt: f\n  data: [' +
          ', '.join(f'{v:.6f}' for v in T.ravel()) + ']')
    if abs(lag_ms) > 20: print('\nWARNING: offset > 20 ms - shift the frame timestamps by this amount before VIO.')
    if exc < 0.25:
        print('NOTE: motion is mostly about one axis, so R_bc is poorly constrained. The time offset is still valid. '
              'Record 5-10 s of slow waving about all three axes at the start, or use diag(1,-1,-1) for an upright portrait phone.')
    elif ang > 10: print('WARNING: rotation far from expectation - check recording orientation.')


if __name__ == '__main__':
    main()
