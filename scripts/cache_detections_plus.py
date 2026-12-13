# cache_detections_plus.py : 작은 보행자를 더 찾기 위한 두 가지 추론 방법을 시험해 탐지 캐시로 저장합니다.
#   (1) 입력 해상도 키우기: 800×600 영상을 640 대신 960·1280으로 넣음 (작은 물체가 더 크게 보임)
#   (2) 슬라이스 추론(SAHI 방식, Akyon 외 2022): 영상을 2×2로 겹치게 잘라 각각 탐지하고, 전체 영상 탐지와 합침
# 재학습은 없습니다. 결과 형식은 cache_detections.py와 같아서 det_recall.py, run_tracker.py에 그대로 씁니다.
#   python cache_detections_plus.py --imgsz 960  --out dets_i960  --seqs tune
#   python cache_detections_plus.py --imgsz 1280 --out dets_i1280 --seqs tune
#   python cache_detections_plus.py --slice      --out dets_slice --seqs tune
#   (--seqs를 빼면 10개 모두. --weights로 다른 모델도 가능)
import argparse, glob, os
import cv2
import numpy as np
from ultralytics import YOLO

from tp_paths import SEQ_ROOT, DET_BASE as BASE   # 12단계: python v2.py tune|test 로 새 데이터


def tiles(w, h, n=2, overlap=0.2):
    """n×n 조각의 (x0, y0, x1, y1). 이웃 조각과 overlap 비율만큼 겹침"""
    tw, th = int(np.ceil(w / (n - (n - 1) * overlap))), int(np.ceil(h / (n - (n - 1) * overlap)))
    xs = np.linspace(0, w - tw, n).astype(int)
    ys = np.linspace(0, h - th, n).astype(int)
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def ios(box, others):
    """box와 others 각각의 겹친 넓이 ÷ 둘 중 작은 상자 넓이 (IoS)"""
    iw = np.clip(np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0]), 0, None)
    ih = np.clip(np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1]), 0, None)
    inter = iw * ih
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / (np.minimum(a, b) + 1e-9)


def greedy_merge(boxes, scores, classes, sources, thr=0.5):
    """SAHI의 기본 후처리(GREEDYNMM, IoS 0.5)를 따름: 확신도 높은 상자부터, 같은 종류이고 IoS가 thr 이상인 상자를
    하나로 합침(두 상자를 모두 감싸는 상자, 확신도는 큰 값). 다만 같은 출처(같은 조각) 안의 상자끼리는 합치지 않음.
    YOLO가 이미 조각 안에서 NMS를 했으므로, 나란히 선 두 사람이 한 상자로 합쳐지는 것을 막기 위함."""
    order = np.argsort(-scores)
    used = np.zeros(len(boxes), bool)
    out = []
    for i in order:
        if used[i]:
            continue
        used[i] = True
        b, s, srcs = boxes[i].copy(), scores[i], {sources[i]}
        cand = np.where(~used & (classes == classes[i]))[0]
        if len(cand):
            hit = cand[ios(boxes[i], boxes[cand]) >= thr]
            for j in hit:
                if sources[j] in srcs:
                    continue
                b = np.array([min(b[0], boxes[j][0]), min(b[1], boxes[j][1]),
                              max(b[2], boxes[j][2]), max(b[3], boxes[j][3])])
                srcs.add(sources[j])
                used[j] = True
        out.append((*b, s, classes[i]))
    return out


def predict_frame(model, img, args):
    """한 프레임의 탐지 [(x1, y1, x2, y2, conf, cls), ...]"""
    if not args.slice:
        r = model(img, conf=0.1, imgsz=args.imgsz, verbose=False)[0]
        return [(*b, c, int(k)) for b, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
    h, w = img.shape[:2]
    parts = [(0, 0, w, h)] + tiles(w, h, 2, args.overlap)       # 0번 = 전체 영상, 1~4번 = 조각
    crops = [img[y0:y1, x0:x1] for x0, y0, x1, y1 in parts]
    res = model(crops, conf=0.1, imgsz=args.imgsz, verbose=False)
    boxes, scores, classes, sources = [], [], [], []
    for k, ((x0, y0, _, _), r) in enumerate(zip(parts, res)):
        for (bx1, by1, bx2, by2), c, cl in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            boxes.append([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0])
            scores.append(c)
            classes.append(int(cl))
            sources.append(k)
    if not boxes:
        return []
    return greedy_merge(np.array(boxes, float), np.array(scores), np.array(classes), np.array(sources))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='runs/detect/carla_y8n_e100/weights/best.pt')
    ap.add_argument('--out', required=True)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--slice', action='store_true')
    ap.add_argument('--overlap', type=float, default=0.2)
    ap.add_argument('--seqs', default='')
    args = ap.parse_args()
    out_dir = os.path.join(BASE, args.out)
    os.makedirs(out_dir, exist_ok=True)
    model = YOLO(args.weights)
    for seq in sorted(os.listdir(SEQ_ROOT)):
        if args.seqs and args.seqs not in seq:
            continue
        frames = sorted(glob.glob(os.path.join(SEQ_ROOT, seq, 'img', '*.jpg')))
        with open(os.path.join(out_dir, f'{seq}.txt'), 'w') as f:
            for i, path in enumerate(frames, start=1):
                for x1, y1, x2, y2, conf, cls in predict_frame(model, cv2.imread(path), args):
                    f.write(f"{i},{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f},{conf:.3f},{int(cls)}\n")
        print(seq, len(frames), 'frames')
    print('saved to', out_dir)
