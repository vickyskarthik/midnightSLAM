import numpy as np, sys, pickle
from plyfile import PlyData
from scipy.spatial import cKDTree
import os; ROOT = os.environ.get('NW_ROOT', 'workspace')   # data/workspace root, see README
# dense cloud in COLMAP model-K frame -> world, using the exact transform used for the sparse map (merge_map3)
K, ply_in, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]; DMAX = float(sys.argv[4]) if len(sys.argv) > 4 else 30
tf = pickle.load(open(ROOT + '/work/map3_tf.pkl', 'rb'))[K]
m = np.load(ROOT + '/work/map3.npz'); C = m['C']; YAW = m['yaw']; KF = m['kf']
v = PlyData.read(ply_in)['vertex'].data
x = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
col = np.stack([v['red'], v['green'], v['blue']], 1).astype(np.uint8)
X1 = (tf['L'] @ x.T).T * tf['s']; Pw = (tf['R2'] @ (X1 - tf['am']).T).T + tf['aw']; Pw[:, 1] -= tf['ysh']
hag = 1.4 - Pw[:, 1]
seg = np.where(np.isin(np.arange(len(C)), KF))[0]
d, _ = cKDTree(C[:, [0, 2]]).query(Pw[:, [0, 2]])
ok = (d < DMAX) & (hag > -0.6) & (hag < 24); Pw, col, hag = Pw[ok], col[ok], hag[ok]
# floor check: most-populated height bin should sit at ~0
hist, e = np.histogram(hag, bins=np.arange(-0.6, 3.0, 0.1)); floor = e[np.argmax(hist)] + 0.05
F = np.full(len(Pw), 10 ** 9, np.int64)
for f_ in range(0, len(C), 3):
    a = YAW[f_]; dx = Pw[:, 0] - C[f_, 0]; dz = Pw[:, 2] - C[f_, 2]
    fw = dx * np.sin(a) + dz * np.cos(a); lat = dx * np.cos(a) - dz * np.sin(a)
    vis = (fw > 0.3) & (fw < 20) & (np.abs(lat) < fw * np.tan(np.radians(32))) & (F > f_)
    F[vis] = f_
nev = F == 10 ** 9; F[nev] = len(C) - 1
np.savez(out, P=Pw.astype(np.float32), col=col, first=F)
print(f'model {K}: {len(Pw)} of {len(x)} kept, floor peak at {floor:+.2f} m above assumed ground, never-in-view {nev.mean()*100:.0f}%')
