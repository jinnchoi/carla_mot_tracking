# switch_frames.py : 한 영상에서 ID가 바뀐(ID switch) 순간을 찾아 앞뒤 프레임을 나란히 그린 그림을 저장합니다.
#                    보고서의 실패 분석 그림용입니다.
#   python switch_frames.py sort_yolo seq03_clear          (보행자, 처음 3개)
#   python switch_frames.py iou_yolo seq03_clear 0 10      (보행자, 처음 10개)
#   python switch_frames.py sort_yolo seq08_night 2        (승용차)
# 그림: 왼쪽 = 바뀌기 직전 그 사람을 마지막으로 맞게 잡은 프레임, 오른쪽 = 바뀐 프레임.
#       초록 = 정답 상자, 색 상자 = 추적 결과(ID마다 고정 색), 노란 굵은 상자 = ID가 바뀐 그 물체의 정답.
import collections, glob, os, sys
import cv2
import motmetrics as mm
import numpy as np

SEQ_ROOT = 'C:/autonomous/seqs'
RES_ROOT = 'C:/autonomous/results'
MIN_H = 15
method, seq = sys.argv[1], sys.argv[2]
CLS = int(sys.argv[3]) if len(sys.argv) > 3 else 0
N_SHOW = int(sys.argv[4]) if len(sys.argv) > 4 else 3


def load(path):
    d = collections.defaultdict(list)          # d[frame] = [(id, x, y, w, h)]
    for line in open(path):
        p = line.strip().split(',')
        f, tid, x, y, w, h, c = int(p[0]), int(float(p[1])), *map(float, p[2:6]), int(float(p[7]))
        if c == CLS and h >= MIN_H:
            d[f].append((tid, x, y, w, h))
    return d


def dist(g, h):                                 # eval_mot.py와 같은 기준: 1 - IoU, IoU 0.5 미만은 짝 불가
    if not g or not h:
        return np.empty((len(g), len(h)))
    g, h = np.array([b[1:] for b in g], float), np.array([b[1:] for b in h], float)
    g[:, 2:] += g[:, :2]
    h[:, 2:] += h[:, :2]
    iw = np.clip(np.minimum(g[:, None, 2], h[None, :, 2]) - np.maximum(g[:, None, 0], h[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(g[:, None, 3], h[None, :, 3]) - np.maximum(g[:, None, 1], h[None, :, 1]), 0, None)
    inter = iw * ih
    iou = inter / (((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))[:, None]
                   + ((h[:, 2] - h[:, 0]) * (h[:, 3] - h[:, 1]))[None, :] - inter)
    d = 1 - iou
    d[iou < 0.5] = np.nan
    return d


def color(tid):
    return ((tid * 37) % 255, (tid * 91) % 255, (tid * 151) % 255)


def draw(frame_no, gt, hyp, oid, title):
    img = cv2.imread(frames[frame_no - 1])
    for gid, x, y, w, h in gt.get(frame_no, []):
        thick, col = (4, (0, 255, 255)) if gid == oid else (1, (0, 200, 0))
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), col, thick)
    for tid, x, y, w, h in hyp.get(frame_no, []):
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color(tid), 2)
        cv2.putText(img, f'ID {tid}', (int(x), int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color(tid), 2)
    cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


if __name__ == '__main__':
    frames = sorted(glob.glob(os.path.join(SEQ_ROOT, seq, 'img', '*.jpg')))
    gt = load(os.path.join(SEQ_ROOT, seq, 'gt.txt'))
    hyp = load(os.path.join(RES_ROOT, method, f'{seq}.txt'))
    acc = mm.MOTAccumulator(auto_id=False)
    for f in range(1, len(frames) + 1):
        g, h = gt.get(f, []), hyp.get(f, [])
        acc.update([b[0] for b in g], [b[0] for b in h], dist(g, h), frameid=f)

    ev = acc.mot_events.reset_index()
    last = {}                                   # 정답 ID → (마지막으로 맞게 잡은 프레임, 그때의 추적 ID)
    switches = []
    for _, e in ev.iterrows():
        if e['Type'] in ('MATCH', 'SWITCH'):          # TRANSFER 등은 SWITCH와 같은 짝을 한 번 더 적은 것이라 뺌
            oid, hid, f = e['OId'], e['HId'], int(e['FrameId'])
            if e['Type'] == 'SWITCH' and oid in last:
                switches.append((f, oid, last[oid][1], hid, last[oid][0]))
            last[oid] = (f, hid)

    cls_name = {0: 'Pedestrian', 2: 'Car'}.get(CLS, str(CLS))
    print(f'{method} {seq} {cls_name}: ID switch {len(switches)}')
    for f, oid, old, new, prev_f in switches:
        print(f'  frame {f:4d}: 정답 {int(oid)}  ID {int(old)} → {int(new)}  (직전에 맞게 잡은 프레임 {prev_f}, {f - prev_f}프레임 전)')

    out_dir = os.path.join(RES_ROOT, 'switches')
    os.makedirs(out_dir, exist_ok=True)
    for f, oid, old, new, prev_f in switches[:N_SHOW]:
        a = draw(prev_f, gt, hyp, oid, f'{method} frame {prev_f}  ID {int(old)}')
        b = draw(f, gt, hyp, oid, f'{method} frame {f}  ID {int(new)}')
        # 같은 프레임에 둘이 바뀌어도 덮어쓰지 않게 정답 ID를 붙임
        path = os.path.join(out_dir, f'{method}_{seq}_{cls_name}_f{f:04d}_gt{int(oid)}.jpg')
        cv2.imwrite(path, np.hstack([a, b]))
        print('saved', path)
