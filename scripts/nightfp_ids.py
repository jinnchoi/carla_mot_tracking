# nightfp_ids.py : 15단계 진단 보강. 밤 승용차 오탐 중 '다른 차종'이 어느 물체(정답 ID) 몇 개에서 나오는지 셉니다.
#   python v2.py tune nightfp_ids.py dets_A1 dets_B1 dets_C2 [dets_C1]
# check_v2.nightfp와 같은 규칙(확신도 0.3, 높이 15px, 정답 승용차와 IoU 0.5 헝가리안, 다른 차종 IoU 0.3)을 씁니다.
# 출력: 탐지기마다 밤 영상의 정답 승용차 물체 수, '다른 차종' 오탐을 만든 물체 상위 5개(종류, 프레임 수, 평균 높이),
#       배경 오탐의 위치(화면 위·가운데·아래 1/3)와 크기. 상위 물체는 한 장씩 잘라 upgrade_v2/check/confuse_*.jpg로 저장.
import collections, os, sys

import cv2
import tp_paths
from check_v2 import CHECK, load_det_all, hungarian
from det_recall import iou_matrix

NAMES = {0: 'Pedestrian', 1: 'Rider', 2: 'Car', 3: 'Truck', 4: 'Bus', 5: 'Train', 6: 'Motorcycle', 7: 'Bicycle'}


def load_gt_ids(seq):
    d = collections.defaultdict(list)                  # d[frame] = [(cls, x1, y1, x2, y2, id)]
    for line in open(os.path.join(tp_paths.SEQ_ROOT, seq, 'gt.txt')):
        p = line.strip().split(',')
        f, i, x, y, w, h, c = int(p[0]), int(float(p[1])), *map(float, p[2:6]), int(float(p[7]))
        d[f].append((c, x, y, x + w, y + h, i))
    return d


def run(det_dir):
    os.makedirs(CHECK, exist_ok=True)
    for seq in sorted(os.listdir(tp_paths.SEQ_ROOT)):
        if seq.split('_')[1] != 'night':
            continue
        gt, det = load_gt_ids(seq), load_det_all(det_dir, seq)
        car_ids = {b[5] for fr in gt.values() for b in fr if b[0] == 2 and b[4] - b[2] >= 15}
        n_car_boxes = sum(1 for fr in gt.values() for b in fr if b[0] == 2 and b[4] - b[2] >= 15)
        conf_obj = collections.defaultdict(list)       # (id, cls) -> [(frame, box, conf)]
        bg = []
        n_det = 0
        for f, ds in det.items():
            cars = [b for b in ds if b[0] == 2 and b[5] >= 0.3 and b[4] - b[2] >= 15]
            if not cars:
                continue
            n_det += len(cars)
            g_all = gt.get(f, [])
            g_car = [b[1:5] for b in g_all if b[0] == 2 and b[4] - b[2] >= 15]
            boxes = [b[1:5] for b in cars]
            matched = {j for _, j in hungarian(g_car, boxes)}
            other = [x for x in g_all if x[0] in (3, 4, 5, 6, 7)]
            anyobj = [x[1:5] for x in g_all]
            for j, b in enumerate(boxes):
                if j in matched:
                    continue
                if other:
                    m = iou_matrix([b], [x[1:5] for x in other])[0]
                    k = int(m.argmax())
                    if m[k] >= 0.3:
                        conf_obj[(other[k][5], other[k][0])].append((f, b, cars[j][5]))
                        continue
                if not anyobj or iou_matrix([b], anyobj).max() < 0.1:
                    bg.append((f, b, cars[j][5]))
        n_conf = sum(len(v) for v in conf_obj.values())
        print(f'\n[{det_dir}] {seq}: 정답 승용차 {len(car_ids)}대(상자 {n_car_boxes}개), 승용차 탐지 {n_det}개, '
              f'다른 차종 오탐 {n_conf}개(물체 {len(conf_obj)}개), 배경 오탐 {len(bg)}개')
        top = sorted(conf_obj.items(), key=lambda kv: -len(kv[1]))[:5]
        for r, ((oid, c), lst) in enumerate(top):
            hs = [b[3] - b[1] for _, b, _ in lst]
            cs = [cf for _, _, cf in lst]
            print(f'  {r + 1}. 정답 ID {oid} {NAMES.get(c, c)}: {len(lst)}프레임 ({len(lst) / max(n_conf, 1):.0%}), '
                  f'평균 높이 {sum(hs) / len(hs):.0f}px, 평균 확신도 {sum(cs) / len(cs):.2f}, '
                  f'프레임 {min(x[0] for x in lst)}~{max(x[0] for x in lst)}')
            f, (x1, y1, x2, y2), cf = lst[len(lst) // 2]
            img = cv2.imread(os.path.join(tp_paths.SEQ_ROOT, seq, 'img', f'{f:06d}.jpg'))
            if img is not None:
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                cv2.imwrite(os.path.join(CHECK, f'confuse_{det_dir}_{seq}_id{oid}_{f:06d}.jpg'), img)
        if bg:
            H = 600
            band = collections.Counter('위' if (b[1] + b[3]) / 2 < H / 3 else '가운데' if (b[1] + b[3]) / 2 < 2 * H / 3
                                       else '아래' for _, b, _ in bg)
            hs = sorted(b[3] - b[1] for _, b, _ in bg)
            frames = len({f for f, _, _ in bg})
            print(f'  배경 오탐 위치: ' + ', '.join(f'{k} {v}' for k, v in band.most_common()) +
                  f' / 높이 중앙값 {hs[len(hs) // 2]:.0f}px / {frames}프레임에 걸침')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit('사용법: python v2.py tune nightfp_ids.py dets_A1 dets_B1 dets_C2')
    for d in sys.argv[1:]:
        run(d)
    print(f'\n상위 물체 한 장씩 저장: {CHECK}  (빨간 상자 = 승용차로 잘못 부른 탐지)')
