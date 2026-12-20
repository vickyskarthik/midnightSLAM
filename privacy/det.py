import cv2, numpy as np, subprocess, sys, json, warnings, logging
import os; ROOT = os.environ.get('NW_ROOT', 'workspace')   # data/workspace root, see README
warnings.filterwarnings('ignore'); logging.disable(logging.WARNING)
from ultralytics import YOLO
from open_image_models import LicensePlateDetector
from deface.centerface import CenterFace
src, out = sys.argv[1], sys.argv[2]
step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
only = set(int(x) for x in sys.argv[4].split(',')) if len(sys.argv) > 4 else None
W, H = 1080, 1920
yolo = YOLO(ROOT + '/priv/yolo11n.pt')
lp = LicensePlateDetector(detection_model="yolo-v9-t-640-license-plate-end2end", conf_thresh=0.15)
cf = CenterFace()
VEH = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', src, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                     stdout=subprocess.PIPE)
res = {}; i = -1
while True:
    b = p.stdout.read(W * H * 3)
    if len(b) < W * H * 3: break
    i += 1
    if (only is not None and i not in only) or (only is None and i % step): continue
    im = np.frombuffer(b, np.uint8).reshape(H, W, 3)
    r = yolo.predict(im, imgsz=960, conf=0.2, classes=[0, 2, 3, 5, 7], verbose=False)[0]
    boxes = r.boxes.xyxy.cpu().numpy(); cls = r.boxes.cls.cpu().numpy().astype(int); cf_ = r.boxes.conf.cpu().numpy()
    plates, faces, people, vehicles = [], [], [], []
    for (x1, y1, x2, y2), c, s in zip(boxes, cls, cf_):
        if c == 0:
            people.append([float(x1), float(y1), float(x2), float(y2), float(s)])
        else:
            vehicles.append([float(x1), float(y1), float(x2), float(y2), float(s), int(c)])
            # plate search inside padded vehicle crop
            pw, ph = (x2 - x1) * 0.1, (y2 - y1) * 0.1
            X1, Y1 = int(max(0, x1 - pw)), int(max(0, y1 - ph)); X2, Y2 = int(min(W, x2 + pw)), int(min(H, y2 + ph))
            if X2 - X1 < 24 or Y2 - Y1 < 24: continue
            crop = np.ascontiguousarray(im[Y1:Y2, X1:X2])
            for d in lp.predict(crop):
                bb = d.bounding_box
                plates.append([bb.x1 + X1, bb.y1 + Y1, bb.x2 + X1, bb.y2 + Y1, float(d.confidence)])
    # full-frame plate pass too (cars YOLO missed in the dark)
    for d in lp.predict(np.ascontiguousarray(im)):
        bb = d.bounding_box; plates.append([bb.x1, bb.y1, bb.x2, bb.y2, float(d.confidence)])
    # faces: full frame at reduced res + person crops at full res
    sm = cv2.resize(im, (540, 960))
    dets, _ = cf(sm, threshold=0.35)
    for x1, y1, x2, y2, s in dets: faces.append([x1 * 2, y1 * 2, x2 * 2, y2 * 2, float(s)])
    for x1, y1, x2, y2, s in people:
        X1, Y1, X2, Y2 = int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))
        if X2 - X1 < 16 or Y2 - Y1 < 16: continue
        d2, _ = cf(np.ascontiguousarray(im[Y1:Y2, X1:X2]), threshold=0.3)
        for a1, b1, a2, b2, s2 in d2: faces.append([a1 + X1, b1 + Y1, a2 + X1, b2 + Y1, float(s2)])
    res[i] = dict(plates=[[float(v) for v in q] for q in plates], faces=[[float(v) for v in q] for q in faces],
                  people=people, vehicles=vehicles)
    if i % 100 == 0: print(i, len(vehicles), len(plates), len(people), len(faces), flush=True)
json.dump(res, open(out, 'w'))
