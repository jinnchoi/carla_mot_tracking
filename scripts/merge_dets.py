# merge_dets.py : 두 해상도의 탐지를 상자 크기로 나눠 합칩니다(SNIP의 "해상도마다 맞는 크기만 쓰기", Singh·Davis 2018).
#   작은 물체는 큰 해상도(960) 탐지에서, 큰 물체는 학습 해상도(640) 탐지에서 가져온 뒤, 경계에서 겹친 상자는 NMS로 하나만 남깁니다.
#   재학습·재추론 없이 이미 만든 캐시만 씁니다. 결과 형식은 cache_detections.py와 같습니다.
#   python merge_dets.py --small dets_i960 --large dets --split 40 --out dets_ms40
#   (--split: 상자 높이 기준(픽셀). 이보다 작으면 --small 쪽, 같거나 크면 --large 쪽 탐지를 씀)
import argparse, collections, os
import numpy as np

BASE = 'C:/autonomous'


def load(path):
    d = collections.defaultdict(list)        # d[frame] = [[x1,y1,x2,y2,conf,cls], ...]
    if not os.path.exists(path):
        return d
    for line in open(path):
        p = line.strip().split(',')
        if len(p) < 7:
            continue
        d[int(p[0])].append([float(v) for v in p[1:6]] + [int(float(p[6]))])
    return d


def nms(dets, thr=0.5):
    """같은 종류끼리 IoU thr 이상이면 확신도 높은 상자만 남김"""
    if not dets:
        return []
    a = np.array(dets, float)
    keep = []
    for c in np.unique(a[:, 5]):
        idx = np.where(a[:, 5] == c)[0]
        idx = idx[np.argsort(-a[idx, 4])]
        while len(idx):
            i, idx = idx[0], idx[1:]
            keep.append(i)
            if not len(idx):
                break
            b, o = a[i], a[idx]
            iw = np.clip(np.minimum(b[2], o[:, 2]) - np.maximum(b[0], o[:, 0]), 0, None)
            ih = np.clip(np.minimum(b[3], o[:, 3]) - np.maximum(b[1], o[:, 1]), 0, None)
            inter = iw * ih
            union = (b[2] - b[0]) * (b[3] - b[1]) + (o[:, 2] - o[:, 0]) * (o[:, 3] - o[:, 1]) - inter
            idx = idx[inter / (union + 1e-9) < thr]
    return [dets[i] for i in sorted(keep)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--small', default='dets_i960')
    ap.add_argument('--large', default='dets')
    ap.add_argument('--split', type=float, default=40)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out_dir = os.path.join(BASE, args.out)
    os.makedirs(out_dir, exist_ok=True)
    for fname in sorted(os.listdir(os.path.join(BASE, args.small))):
        if not fname.endswith('.txt'):
            continue
        sm, lg = load(os.path.join(BASE, args.small, fname)), load(os.path.join(BASE, args.large, fname))
        n_s = n_l = 0
        with open(os.path.join(out_dir, fname), 'w') as f:
            for fr in sorted(set(sm) | set(lg)):
                a = [d for d in sm[fr] if d[3] - d[1] < args.split]
                b = [d for d in lg[fr] if d[3] - d[1] >= args.split]
                n_s, n_l = n_s + len(a), n_l + len(b)
                for x1, y1, x2, y2, conf, cls in nms(a + b):
                    f.write(f"{fr},{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f},{conf:.3f},{int(cls)}\n")
        print(fname[:-4], f'small에서 {n_s}개, large에서 {n_l}개')
    print('saved to', out_dir)
