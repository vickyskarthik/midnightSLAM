import json, cv2, numpy as np, subprocess, sys
import os; ROOT = os.environ.get('NW_ROOT', 'workspace')   # data/workspace root, see README
d = {int(k): v for k, v in json.load(open(ROOT + '/priv/dets.json')).items()}
T = [float(l.split(',')[0]) for l in open(ROOT + '/vid/ts.csv') if l.strip()]
kind, out = sys.argv[1], sys.argv[2]
items = []
for i, v in sorted(d.items()):
    if kind == 'plates': items += [(i, b) for b in v['plates']]
    elif kind == 'people': items += [(i, b) for b in v['people'] if b[4] >= 0.35]
    elif kind == 'faces': items += [(i, b) for b in v['faces']]
    elif kind == 'veh': items += [(i, b) for b in v['vehicles'] if (b[2]-b[0])*(b[3]-b[1]) > 60000]
step = max(1, len(items) // 30); items = items[::step][:30]
need = sorted(set(i for i, _ in items))
W, H = 1080, 1920
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', ROOT + '/vid/in.mp4', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
frames = {}; i = -1
while need and i < max(need):
    b = p.stdout.read(W * H * 3)
    if len(b) < W * H * 3: break
    i += 1
    if i in need: frames[i] = np.frombuffer(b, np.uint8).reshape(H, W, 3).copy()
p.kill()
tiles = []
for i, b in items:
    x1, y1, x2, y2 = [int(v) for v in b[:4]]
    w, h = x2 - x1, y2 - y1; m = max(w, h) * 1.5 + 60
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    X1, Y1, X2, Y2 = int(max(0, cx - m)), int(max(0, cy - m)), int(min(W, cx + m)), int(min(H, cy + m))
    im = frames[i].copy(); cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
    c = cv2.resize(im[Y1:Y2, X1:X2], (240, 240))
    cv2.putText(c, f'{i} {b[4]:.2f}', (4, 20), 0, 0.6, (0, 255, 255), 2)
    tiles.append(c)
while len(tiles) % 6: tiles.append(np.zeros((240, 240, 3), np.uint8))
rows = [np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]
cv2.imwrite(out, np.vstack(rows)); print(len(items))
