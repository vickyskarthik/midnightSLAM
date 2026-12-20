import cv2, numpy as np, subprocess, json, sys
# Blur faces / heads / number plates. Detections (every 2nd frame) are unioned over a +-WIN
# frame window and padded, so a box missed in one frame is still covered.
src, dets, ts_file, out = sys.argv[1:5]
W, H = 1080, 1920; WIN = 6
T = np.array([float(l.split(',')[0]) for l in open(ts_file) if l.strip()])
D = {int(k): v for k, v in json.load(open(dets)).items()}
N = len(T)

def boxes_for(i):
    out = []
    for j in range(i - WIN, i + WIN + 1):
        v = D.get(j)
        if not v: continue
        for x1, y1, x2, y2, s in v['plates']:
            w, h = x2 - x1, y2 - y1
            if w * h < 30 or w > 500: continue
            out.append(('rect', x1 - 0.35 * w, y1 - 0.6 * h, x2 + 0.35 * w, y2 + 0.6 * h))
        for x1, y1, x2, y2, s in v['faces']:
            w, h = x2 - x1, y2 - y1
            out.append(('ell', x1 - 0.4 * w, y1 - 0.4 * h, x2 + 0.4 * w, y2 + 0.4 * h))
        for x1, y1, x2, y2, s in v['people']:
            w, h = x2 - x1, y2 - y1
            if s < 0.25 or h < 1.2 * w or h > 900 or w > 450: continue
            if h < 300: out.append(('rect', x1 - 0.2 * w, y1 - 0.08 * h, x2 + 0.2 * w, y2 + 0.05 * h))
            else: out.append(('ell', x1 - 0.1 * w, y1 - 0.05 * h, x2 + 0.1 * w, y1 + 0.25 * h))
    return out

dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', src, '-fps_mode', 'passthrough', '-f', 'rawvideo',
                        '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
                        '-r', '30', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
fi = -1; cur = None; ot = 0.0; nblur = 0; log = {}
while True:
    while fi + 1 < N and T[fi + 1] <= ot + 1e-6:
        b = dec.stdout.read(W * H * 3)
        if len(b) < W * H * 3: fi = N; break
        fi += 1
        im = np.frombuffer(b, np.uint8).reshape(H, W, 3).copy()
        bx = boxes_for(fi)
        if bx:
            mask = np.zeros((H, W), np.uint8)
            for kind, x1, y1, x2, y2 in bx:
                x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(W - 1, x2)), int(min(H - 1, y2))
                if x2 <= x1 or y2 <= y1: continue
                if kind == 'rect': cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
                else: cv2.ellipse(mask, (((x1 + x2) / 2, (y1 + y2) / 2), (x2 - x1, y2 - y1), 0), 255, -1)
            ys, xs = np.where(mask[::4, ::4])
            if len(ys):
                X1, X2 = max(0, xs.min() * 4 - 8), min(W, xs.max() * 4 + 12)
                Y1, Y2 = max(0, ys.min() * 4 - 8), min(H, ys.max() * 4 + 12)
                roi = im[Y1:Y2, X1:X2]
                # pixelate + blur: irreversible and obvious
                sw, sh = max(1, (X2 - X1) // 14), max(1, (Y2 - Y1) // 14)
                pix = cv2.resize(cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA), (X2 - X1, Y2 - Y1),
                                 interpolation=cv2.INTER_NEAREST)
                pix = cv2.GaussianBlur(pix, (0, 0), 6)
                m = mask[Y1:Y2, X1:X2]
                roi[m > 0] = pix[m > 0]
                nblur += 1; log[fi] = len(bx)
        cur = im
    if fi >= N or cur is None or ot > T[-1] + 0.05: break
    enc.stdin.write(cur.tobytes()); ot += 1 / 30
enc.stdin.close(); enc.wait()
json.dump(log, open(out + '.blurlog.json', 'w'))
print('frames with masking', nblur)
