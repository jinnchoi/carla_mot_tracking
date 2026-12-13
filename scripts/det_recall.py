# det_recall.py : 추적 전에 탐지만 따로 채점합니다. 날씨·조건과 상자 크기별로
#                 정답 상자를 몇 % 찾았는지(재현율)와 찾은 상자 중 몇 %가 맞는지(정밀도)를 봅니다.
#   python det_recall.py                 (YOLOv8n 탐지 dets)
#   python det_recall.py dets dets_y26   (두 탐지기를 나란히)
#   python det_recall.py --thr 0.5 dets dets_y26   (확신도 기준을 바꿔서, results/det_recall_t50.csv로 따로 저장)
#   python det_recall.py --tune dets dets_i960   (조정용 2개로 채점, results/det_recall_tune.csv로 따로 저장)
#   python det_recall.py --name det_recall_detvar dets dets_i960   (결과 파일 이름을 정함. 그림용 det_recall.csv는 그대로)
# 평가용 8개만 씁니다. 기준은 추적기와 같게: 확신도 0.3 이상, IoU 0.5 이상이면 맞음, 높이 15픽셀 미만은 뺌.
import collections, csv, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

from tp_paths import SEQ_ROOT, RES_ROOT, DET_BASE as BASE   # 12단계: python v2.py tune|test 로 새 데이터
CLASSES = {0: 'Pedestrian', 2: 'Car'}
MIN_H, DET_THR, IOU_THR = 15, 0.3, 0.5
SIZES = [('small', 15, 40), ('mid', 40, 100), ('large', 100, 1e9)]   # 정답 상자 높이(픽셀)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float)[:, None, :], np.asarray(b, float)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-9)


def load_gt(seq):
    d = collections.defaultdict(lambda: collections.defaultdict(list))   # d[cls][frame] = [x1,y1,x2,y2]
    for line in open(os.path.join(SEQ_ROOT, seq, 'gt.txt')):
        p = line.strip().split(',')
        f, x, y, w, h, c = int(p[0]), *map(float, p[2:6]), int(float(p[7]))
        if c in CLASSES and h >= MIN_H:
            d[c][f].append([x, y, x + w, y + h])
    return d


def load_det(det_dir, seq):
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(os.path.join(BASE, det_dir, f'{seq}.txt')):
        f, x1, y1, x2, y2, conf, c = line.strip().split(',')
        x1, y1, x2, y2, conf, c = float(x1), float(y1), float(x2), float(y2), float(conf), int(c)
        if c in CLASSES and conf >= DET_THR and y2 - y1 >= MIN_H:
            d[c][int(f)].append([x1, y1, x2, y2])
    return d


def score(det_dir, seq):
    """조건 하나(시퀀스 하나)의 클래스·크기별 [정답 수, 찾은 정답 수], 클래스별 [탐지 수, 맞은 탐지 수]"""
    gt, det = load_gt(seq), load_det(det_dir, seq)
    rec = collections.defaultdict(lambda: [0, 0])    # (cls, size) -> [n_gt, n_found]
    prec = collections.defaultdict(lambda: [0, 0])   # cls -> [n_det, n_correct]
    for c in CLASSES:
        for f in set(gt[c]) | set(det[c]):
            g, h = gt[c].get(f, []), det[c].get(f, [])
            m = iou_matrix(g, h)
            found = set()
            if m.size:
                r, k = linear_sum_assignment(-m)
                found = {(i, j) for i, j in zip(r, k) if m[i, j] >= IOU_THR}
            hit_g = {i for i, _ in found}
            for i, b in enumerate(g):
                hgt = b[3] - b[1]
                size = next(s for s, lo, hi in SIZES if lo <= hgt < hi)
                for key in ((c, size), (c, 'all')):
                    rec[key][0] += 1
                    rec[key][1] += i in hit_g
            prec[c][0] += len(h)
            prec[c][1] += len(found)
    return rec, prec


if __name__ == '__main__':
    args = sys.argv[1:]
    out_name = 'det_recall.csv'
    if '--thr' in args:                       # 기본(0.3)과 다른 확신도로 채점. 그림용 det_recall.csv는 덮어쓰지 않음
        i = args.index('--thr')
        DET_THR = float(args[i + 1])
        del args[i:i + 2]
        out_name = f'det_recall_t{round(DET_THR * 100):02d}.csv'
        print(f'확신도 기준 {DET_THR}')
    if '--name' in args:                      # 결과 파일 이름 지정 (예: det_recall_detvar → det_recall_detvar.csv)
        i = args.index('--name')
        out_name = args[i + 1] + '.csv'
        del args[i:i + 2]
    tune = '--tune' in args                   # 조정용 2개로 채점(방법 고르기용). 평가용 결과 파일은 건드리지 않음
    if tune:
        args.remove('--tune')
        out_name = out_name.replace('.csv', '_tune.csv')
        print('조정용 시퀀스로 채점')
    det_dirs = args or ['dets']
    seqs = sorted(s for s in os.listdir(SEQ_ROOT) if ('tune' in s) == tune)
    rows = []
    for dd in det_dirs:
        tot = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
        ptot = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
        for seq in seqs:
            cond = seq.split('_')[1]
            rec, prec = score(dd, seq)
            for cc in (cond, 'all'):
                for key, (n, k) in rec.items():
                    tot[cc][key][0] += n
                    tot[cc][key][1] += k
                for key, (n, k) in prec.items():
                    ptot[cc][key][0] += n
                    ptot[cc][key][1] += k
        for c, cname in CLASSES.items():
            for cond in ('clear', 'rain', 'night', 'all'):
                n_det, n_ok = ptot[cond][c]
                row = [dd, cname, cond, round(n_ok / n_det, 3) if n_det else '']
                for size in ('all', 'small', 'mid', 'large'):
                    n, k = tot[cond][(c, size)]
                    row += [n, round(k / n, 3) if n else '']
                rows.append(row)

    header = ['dets', 'class', 'cond', 'precision', 'GT_all', 'recall_all', 'GT_small', 'recall_small',
              'GT_mid', 'recall_mid', 'GT_large', 'recall_large']
    print(f"{'dets':<12}{'class':<11}{'cond':<7}{'prec':>6}{'recall':>8}   recall by height (GT count)")
    for r in rows:
        f = lambda v: f'{v:.2f}' if v != '' else '  - '
        print(f"{r[0]:<12}{r[1]:<11}{r[2]:<7}{f(r[3]):>6}{f(r[5]):>8}   "
              f"small {f(r[7])} ({r[6]})  mid {f(r[9])} ({r[8]})  large {f(r[11])} ({r[10]})")
    os.makedirs(RES_ROOT, exist_ok=True)
    path = os.path.join(RES_ROOT, out_name)
    with open(path, 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(header)
        w.writerows(rows)
    print('CSV:', path)
