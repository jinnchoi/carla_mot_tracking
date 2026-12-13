# diag_car.py : 평가용 영상마다 승용차 정답 수, 탐지 수, 잘못 잡은 상자(FP)를 세고,
#               FP가 가장 많은 장면 3장을 그림으로 저장합니다(초록=정답, 빨강=정답과 안 겹치는 탐지).
#   python diag_car.py            (승용차, 기본)
#   python diag_car.py 0          (보행자)
#   python diag_car.py 2 seq02    (그림을 저장할 영상을 직접 고름)
import collections, csv, glob, os, sys
import cv2
import numpy as np

SEQ_ROOT = 'C:/autonomous/seqs'
DET_ROOT = 'C:/autonomous/dets'
RES_ROOT = 'C:/autonomous/results'
OUT = os.path.join(RES_ROOT, 'diag')
CLS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
PICK = sys.argv[2] if len(sys.argv) > 2 else ''
MIN_H, DET_THR = 15, 0.3


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def load_gt(seq):
    d = collections.defaultdict(list)
    for line in open(os.path.join(SEQ_ROOT, seq, 'gt.txt')):
        p = line.strip().split(',')
        f, x, y, w, h, c = int(p[0]), *map(float, p[2:6]), int(float(p[7]))
        if c == CLS and h >= MIN_H:
            d[f].append((x, y, x + w, y + h))
    return d


def load_det(seq):
    d = collections.defaultdict(list)
    for line in open(os.path.join(DET_ROOT, f'{seq}.txt')):
        f, x1, y1, x2, y2, conf, c = line.strip().split(',')
        x1, y1, x2, y2, conf = map(float, (x1, y1, x2, y2, conf))
        if int(c) == CLS and conf >= DET_THR and y2 - y1 >= MIN_H:
            d[int(f)].append((x1, y1, x2, y2, conf))
    return d


mota = {}
csv_path = os.path.join(RES_ROOT, 'mot_results.csv')
if os.path.exists(csv_path):
    for r in csv.DictReader(open(csv_path)):
        if r['method'] == 'bytetrack_yolo' and r['class'] == ('Car' if CLS == 2 else 'Pedestrian'):
            mota[r['seq']] = float(r['MOTA'])

os.makedirs(OUT, exist_ok=True)
print(f"{'seq':<18}{'GT boxes':>9}{'GT frames':>10}{'det boxes':>10}{'unmatched det':>14}{'MOTA':>8}")
worst = None
for seq in sorted(s for s in os.listdir(SEQ_ROOT) if 'tune' not in s):
    gt, det = load_gt(seq), load_det(seq)
    n_frames = len(glob.glob(os.path.join(SEQ_ROOT, seq, 'img', '*.jpg')))
    fp_per_frame = {}
    for f in range(1, n_frames + 1):
        fp_per_frame[f] = sum(1 for d in det[f] if all(iou(d, g) < 0.5 for g in gt[f]))
    n_gt = sum(len(v) for v in gt.values())
    n_det = sum(len(v) for v in det.values())
    n_fp = sum(fp_per_frame.values())
    m = mota.get(seq, float('nan'))
    print(f"{seq:<18}{n_gt:>9}{sum(1 for v in gt.values() if v):>10}{n_det:>10}{n_fp:>14}{m:>8.3f}")
    if PICK and PICK in seq:
        worst = (seq, float('inf'), fp_per_frame, gt, det)
    elif (worst is None or n_fp > worst[1]) and not (worst and worst[1] == float('inf')):
        worst = (seq, n_fp, fp_per_frame, gt, det)

seq, _, fp_per_frame, gt, det = worst
for f, n in sorted(fp_per_frame.items(), key=lambda kv: -kv[1])[:3]:
    img = cv2.imread(os.path.join(SEQ_ROOT, seq, 'img', f'{f:06d}.jpg'))
    for x1, y1, x2, y2 in gt[f]:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
    for x1, y1, x2, y2, conf in det[f]:
        if all(iou((x1, y1, x2, y2), g) < 0.5 for g in gt[f]):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.putText(img, f'{conf:.2f}', (int(x1), int(y1) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    path = os.path.join(OUT, f'{seq}_{f:06d}.jpg')
    cv2.imwrite(path, img)
    print('saved', path, f'({n} unmatched)')
