# check_v2.py : 12단계 점검 (학습 전에, CARLA 없이 CPU로). 기존 파일은 읽기만 합니다.
#   python check_v2.py weather     학습·검증 사진을 날씨별로 세기 (사진 수, 보행자·작은 보행자·승용차 상자 수)
#   python check_v2.py headlight   학습용 밤 사진 몇 장과 평가용 밤 영상 한 장을 upgrade_v2/check 에 복사 (전조등 비교)
#   python check_v2.py lowconf     확신도 0.1~0.3 탐지로 더 찾을 수 있는 정답이 얼마나 되는지 (16단계를 할지 정함)
#   python check_v2.py nightfp     밤 승용차 오탐을 종류별로 자동 분류하고 배경 오탐 몇 장을 잘라 저장
# lowconf·nightfp는 기존 영상 10개(이제 '개발용')와 960 탐지 캐시(dets_i960)를 씁니다. --dets로 바꿀 수 있음.
import argparse, collections, glob, os, random, shutil
import numpy as np
from scipy.optimize import linear_sum_assignment

import tp_paths
from det_recall import iou_matrix

ROOT = 'C:/autonomous'
CHECK = ROOT + '/upgrade_v2/check'
IMG_H = 600
NAMES = ['Pedestrian', 'Rider', 'Car', 'Truck', 'Bus', 'Train', 'Motorcycle', 'Bicycle']


def cond_of_weather(w):
    return 'night' if 'Night' in w else ('rain' if 'Rain' in w else 'day')


def weather():
    for split in ('train', 'val'):
        per = collections.defaultdict(lambda: [0, 0, 0, 0])        # 사진, 보행자, 작은 보행자(15~40px), 승용차
        for txt in glob.glob(os.path.join(ROOT, 'dataset', split, '*.txt')):
            w = os.path.basename(txt)[:-4].split('_')[-1]
            r = per[w]
            r[0] += 1
            for line in open(txt):
                p = line.split()
                if not p:
                    continue
                c, h = int(p[0]), float(p[4]) * IMG_H
                if c == 0 and h >= 15:
                    r[1] += 1
                    r[2] += h < 40
                if c == 2 and h >= 15:
                    r[3] += 1
        print(f'\n[{split}] 날씨별 (높이 15px 이상 상자만 셈)')
        print(f"{'weather':<24}{'cond':<7}{'images':>7}{'ped':>7}{'small':>7}{'car':>7}")
        tot = collections.defaultdict(lambda: [0, 0, 0, 0])
        for w in sorted(per):
            r = per[w]
            print(f'{w:<24}{cond_of_weather(w):<7}' + ''.join(f'{v:>7}' for v in r))
            for k in (cond_of_weather(w), 'all'):
                tot[k] = [x + y for x, y in zip(tot[k], r)]
        for k in ('day', 'rain', 'night', 'all'):
            r = tot[k]
            share = r[0] / tot['all'][0] if tot['all'][0] else 0
            print(f"{'합계 ' + k:<24}{'':<7}" + ''.join(f'{v:>7}' for v in r) + f'   사진 비율 {share:.0%}')


def headlight():
    os.makedirs(CHECK, exist_ok=True)
    nights = [p for p in glob.glob(os.path.join(ROOT, 'dataset', 'train', '*.jpg')) if 'Night' in os.path.basename(p)]
    random.Random(0).shuffle(nights)
    for p in nights[:6]:
        shutil.copy2(p, os.path.join(CHECK, 'train_night_' + os.path.basename(p)))
    for seq in ('seq08_night', 'seq09_night'):
        src = os.path.join(ROOT, 'seqs', seq, 'img', '000300.jpg')
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(CHECK, f'eval_{seq}_000300.jpg'))
    print(f'학습용 밤 사진 {len(nights)}장 중 {min(6, len(nights))}장, 평가용 밤 영상 2장을 복사했습니다: {CHECK}')
    print('탐색기로 열어 차 앞 불빛(전조등)이 있는지, 밝기가 비슷한지 비교하세요.')


def load_gt_all(seq):
    d = collections.defaultdict(list)                  # d[frame] = [(cls, x1, y1, x2, y2)]  (모든 종류, 모든 크기)
    for line in open(os.path.join(tp_paths.SEQ_ROOT, seq, 'gt.txt')):
        p = line.strip().split(',')
        f, x, y, w, h, c = int(p[0]), *map(float, p[2:6]), int(float(p[7]))
        d[f].append((c, x, y, x + w, y + h))
    return d


def load_det_all(det_dir, seq):
    d = collections.defaultdict(list)                  # d[frame] = [(cls, x1, y1, x2, y2, conf)]
    for line in open(os.path.join(tp_paths.DET_BASE, det_dir, f'{seq}.txt')):
        f, x1, y1, x2, y2, conf, c = line.strip().split(',')
        d[int(f)].append((int(c), float(x1), float(y1), float(x2), float(y2), float(conf)))
    return d


def hungarian(g, h, thr=0.5):
    m = iou_matrix(g, h)
    if not m.size:
        return []
    r, k = linear_sum_assignment(-m)
    return [(i, j) for i, j in zip(r, k) if m[i, j] >= thr]


def lowconf(det_dir):
    print(f'탐지 {det_dir}, 영상 {tp_paths.SEQ_ROOT} 전체. 높이 15px 이상 정답만. 기준 확신도 0.3, 낮은 구간 0.1~0.3')
    print(f"{'cond':<7}{'class':<11}{'GT':>7}{'hi 찾음':>9}{'low로 추가':>11}{'추가 비율':>10}{'low 오탐':>9}{'low 정탐 비율':>13}")
    tot = collections.defaultdict(lambda: [0, 0, 0, 0])
    for seq in sorted(os.listdir(tp_paths.SEQ_ROOT)):
        cond = seq.split('_')[1]
        gt, det = load_gt_all(seq), load_det_all(det_dir, seq)
        for f in set(gt) | set(det):
            for c in (0, 2):
                g = [b[1:] for b in gt.get(f, []) if b[0] == c and b[4] - b[2] >= 15]
                hi = [b[1:5] for b in det.get(f, []) if b[0] == c and b[5] >= 0.3 and b[4] - b[2] >= 15]
                lo = [b[1:5] for b in det.get(f, []) if b[0] == c and 0.1 <= b[5] < 0.3 and b[4] - b[2] >= 15]
                hit = {i for i, _ in hungarian(g, hi)}
                rest = [b for i, b in enumerate(g) if i not in hit]
                extra = hungarian(rest, lo)
                for k in (cond, 'all'):
                    t = tot[(k, c)]
                    t[0] += len(g)
                    t[1] += len(hit)
                    t[2] += len(extra)
                    t[3] += len(lo)
    for k in ('clear', 'rain', 'night', 'all'):
        for c in (0, 2):
            n, h, e, nl = tot[(k, c)]
            if not n:
                continue
            print(f'{k:<7}{NAMES[c]:<11}{n:>7}{h:>9}{e:>11}{e / n:>10.1%}{nl - e:>9}{(e / nl if nl else 0):>13.1%}')
    print('판단: 추가 비율이 2% 미만이면 16단계(저신뢰도 복구)는 효과가 작을 가능성이 큽니다.')
    print('      low 정탐 비율이 낮을수록(오탐이 많을수록) 모호성 차단(margin)이 중요합니다.')


def nightfp(det_dir, n_crops):
    import cv2
    os.makedirs(CHECK, exist_ok=True)
    kinds = ['다른 차종(트럭·버스 등)', '사람(보행자·자전거 탄 사람)', '평가 제외 작은 차(15px 미만 정답)', '중복 상자', '위치 오차(IoU 0.1~0.5)', '배경(불빛·반사 등)']
    tot = collections.defaultdict(lambda: [0] * 7)     # cond -> [탐지 수, 종류별 오탐 6개]
    crops = []
    for seq in sorted(os.listdir(tp_paths.SEQ_ROOT)):
        cond = seq.split('_')[1]
        gt, det = load_gt_all(seq), load_det_all(det_dir, seq)
        for f, ds in det.items():
            cars = [b for b in ds if b[0] == 2 and b[5] >= 0.3 and b[4] - b[2] >= 15]
            if not cars:
                continue
            g_all = gt.get(f, [])
            g_car = [b[1:] for b in g_all if b[0] == 2 and b[4] - b[2] >= 15]
            boxes = [b[1:5] for b in cars]
            matched = {j for _, j in hungarian(g_car, boxes)}
            t = tot[cond]
            t[0] += len(boxes)
            for j, b in enumerate(boxes):
                if j in matched:
                    continue
                other = [x[1:] for x in g_all if x[0] in (3, 4, 5, 6, 7)]
                people = [x[1:] for x in g_all if x[0] in (0, 1)]          # 일 01:45 추가: 어두운 사람을 차로 부르는 경우
                small = [x[1:] for x in g_all if x[0] == 2 and x[4] - x[2] < 15]
                anycar = [x[1:] for x in g_all if x[0] == 2]
                mb = [boxes[k] for k in matched]
                if other and iou_matrix([b], other).max() >= 0.3:
                    kind = 0
                elif people and iou_matrix([b], people).max() >= 0.3:
                    kind = 1
                elif small and iou_matrix([b], small).max() >= 0.5:
                    kind = 2
                elif mb and iou_matrix([b], mb).max() >= 0.5:
                    kind = 3
                elif anycar and iou_matrix([b], anycar).max() >= 0.1:
                    kind = 4
                else:
                    kind = 5
                t[1 + kind] += 1
                if cond == 'night' and kind in (1, 5):
                    crops.append((seq, f, b, cars[j][5], 'person' if kind == 1 else 'bg'))
    print(f'탐지 {det_dir}, 승용차 탐지(확신도 0.3 이상, 높이 15px 이상) 중 정답과 짝이 안 된 것(오탐)을 나눔')
    print(f"{'cond':<7}{'탐지':>7}{'오탐':>7}{'정밀도':>8}   " + ' / '.join(kinds))
    for cond in ('clear', 'rain', 'night'):
        t = tot[cond]
        fp = sum(t[1:])
        if t[0]:
            print(f'{cond:<7}{t[0]:>7}{fp:>7}{1 - fp / t[0]:>8.2f}   ' + ' / '.join(f'{v} ({v / fp:.0%})' if fp else '0' for v in t[1:]))
    random.Random(0).shuffle(crops)
    for k, (seq, f, (x1, y1, x2, y2), conf, kname) in enumerate(crops[:n_crops]):
        img = cv2.imread(os.path.join(tp_paths.SEQ_ROOT, seq, 'img', f'{f:06d}.jpg'))
        H, W = img.shape[:2]
        pw, ph = (x2 - x1) * 1.5, (y2 - y1) * 1.5
        a, b = int(max(0, x1 - pw)), int(max(0, y1 - ph))
        c, d = int(min(W, x2 + pw)), int(min(H, y2 + ph))
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
        crop = cv2.resize(img[b:d, a:c], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(CHECK, f'nightfp_{kname}_{k:02d}_{seq}_{f:06d}_c{conf:.2f}.jpg'), crop)
    print(f'밤 사람·배경 오탐 {len(crops)}개 중 {min(n_crops, len(crops))}개를 잘라 저장: {CHECK}  (빨간 상자 = 오탐, 이름 nightfp_person / nightfp_bg)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['weather', 'headlight', 'lowconf', 'nightfp'])
    ap.add_argument('--dets', default='dets_i960')
    ap.add_argument('--crops', type=int, default=12)
    a = ap.parse_args()
    if a.what == 'weather':
        weather()
    elif a.what == 'headlight':
        headlight()
    elif a.what == 'lowconf':
        lowconf(a.dets)
    else:
        nightfp(a.dets, a.crops)
