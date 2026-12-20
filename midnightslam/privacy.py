"""Step 'privacy': blur faces, people and number plates.

Detection runs on every 2nd frame (YOLO for people and vehicles, a plate detector inside vehicle boxes and
on the full frame, CenterFace for faces). Boxes are padded and unioned over +-window frames, so a box missed
in one frame is still covered, then pixelated. The output keeps one frame per input frame, so frame numbers
and timestamps stay aligned. Audio is dropped.
"""
import json, subprocess
import cv2
import numpy as np
from .common import frames, log


def detect(ws, cfg, video, step=2):
    import logging, warnings
    warnings.filterwarnings('ignore'); logging.disable(logging.WARNING)
    from ultralytics import YOLO
    from open_image_models import LicensePlateDetector
    from deface.centerface import CenterFace
    meta = ws.meta(); W, H = meta['width'], meta['height']
    yolo = YOLO(cfg['privacy'].get('yolo_weights', 'yolo11n.pt'))
    lp = LicensePlateDetector(detection_model='yolo-v9-t-640-license-plate-end2end', conf_thresh=0.15)
    cf = CenterFace(); res = {}
    for i, im in enumerate(frames(video, W, H)):
        if i % step: continue
        r = yolo.predict(im, imgsz=960, conf=0.2, classes=[0, 2, 3, 5, 7], verbose=False)[0]
        plates, faces, people = [], [], []
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
            if c == 0:
                people.append([float(x1), float(y1), float(x2), float(y2), float(s)]); continue
            pw, ph = (x2 - x1) * 0.1, (y2 - y1) * 0.1
            X1, Y1, X2, Y2 = int(max(0, x1 - pw)), int(max(0, y1 - ph)), int(min(W, x2 + pw)), int(min(H, y2 + ph))
            if X2 - X1 < 24 or Y2 - Y1 < 24: continue
            for d in lp.predict(np.ascontiguousarray(im[Y1:Y2, X1:X2])):
                b = d.bounding_box; plates.append([b.x1 + X1, b.y1 + Y1, b.x2 + X1, b.y2 + Y1, float(d.confidence)])
        for d in lp.predict(np.ascontiguousarray(im)):
            b = d.bounding_box; plates.append([b.x1, b.y1, b.x2, b.y2, float(d.confidence)])
        sc = 960 / H; dets, _ = cf(cv2.resize(im, (int(W * sc), 960)), threshold=0.35)
        faces += [[x1 / sc, y1 / sc, x2 / sc, y2 / sc, float(s)] for x1, y1, x2, y2, s in dets]
        for x1, y1, x2, y2, s in people:
            X1, Y1, X2, Y2 = int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))
            if X2 - X1 < 16 or Y2 - Y1 < 16: continue
            d2, _ = cf(np.ascontiguousarray(im[Y1:Y2, X1:X2]), threshold=0.3)
            faces += [[a + X1, b + Y1, c + X1, e + Y1, float(s2)] for a, b, c, e, s2 in d2]
        res[i] = dict(plates=[[float(v) for v in q] for q in plates], faces=[[float(v) for v in q] for q in faces], people=people)
    json.dump(res, open(ws.path('privacy', 'detections.json'), 'w'))
    return res


def run(ws, cfg, video):
    if not cfg['privacy']['enabled']:
        log('privacy', 'skipped (privacy.enabled is false)'); return
    meta = ws.meta(); W, H = meta['width'], meta['height']; win = cfg['privacy']['window_frames']; k = H / 1920
    D = detect(ws, cfg, video)

    def boxes(i):
        out = []
        for j in range(i - win, i + win + 1):
            v = D.get(j)
            if not v: continue
            for x1, y1, x2, y2, s in v['plates']:
                w, h = x2 - x1, y2 - y1
                if w * h < 30 * k * k or w > 500 * k: continue
                out.append(('rect', x1 - 0.35 * w, y1 - 0.6 * h, x2 + 0.35 * w, y2 + 0.6 * h))
            for x1, y1, x2, y2, s in v['faces']:
                w, h = x2 - x1, y2 - y1; out.append(('ell', x1 - 0.4 * w, y1 - 0.4 * h, x2 + 0.4 * w, y2 + 0.4 * h))
            for x1, y1, x2, y2, s in v['people']:
                w, h = x2 - x1, y2 - y1
                if s < 0.25 or h < 1.2 * w or h > 900 * k or w > 450 * k: continue
                if h < 300 * k: out.append(('rect', x1 - 0.2 * w, y1 - 0.08 * h, x2 + 0.2 * w, y2 + 0.05 * h))
                else: out.append(('ell', x1 - 0.1 * w, y1 - 0.05 * h, x2 + 0.1 * w, y1 + 0.25 * h))
        return out

    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', f'{meta["fps"]:.3f}',
                            '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p',
                            '-movflags', '+faststart', ws.path('privacy', 'anonymised.mp4')], stdin=subprocess.PIPE)
    nb = 0
    for i, im in enumerate(frames(video, W, H)):
        bx = boxes(i)
        if bx:
            im = im.copy(); mask = np.zeros((H, W), np.uint8)
            for kind, x1, y1, x2, y2 in bx:
                x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(W - 1, x2)), int(min(H - 1, y2))
                if x2 <= x1 or y2 <= y1: continue
                if kind == 'rect': cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
                else: cv2.ellipse(mask, (((x1 + x2) / 2, (y1 + y2) / 2), (x2 - x1, y2 - y1), 0), 255, -1)
            ys, xs = np.where(mask[::4, ::4])
            if len(ys):
                X1, X2 = max(0, xs.min() * 4 - 8), min(W, xs.max() * 4 + 12); Y1, Y2 = max(0, ys.min() * 4 - 8), min(H, ys.max() * 4 + 12)
                roi = im[Y1:Y2, X1:X2]
                pix = cv2.resize(cv2.resize(roi, (max(1, (X2 - X1) // 14), max(1, (Y2 - Y1) // 14)), interpolation=cv2.INTER_AREA),
                                 (X2 - X1, Y2 - Y1), interpolation=cv2.INTER_NEAREST)
                pix = cv2.GaussianBlur(pix, (0, 0), 6); m = mask[Y1:Y2, X1:X2] > 0; roi[m] = pix[m]; nb += 1
        enc.stdin.write(np.ascontiguousarray(im).tobytes())
    enc.stdin.close(); enc.wait()
    log('privacy', f'{nb} frames masked; review privacy/detections.json before sharing anything')
