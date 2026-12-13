# run_tracker.py : 저장해 둔 탐지(또는 정답 상자)를 직접 만든 추적기에 넣어 결과를 MOT 형식으로 저장합니다.
#   python run_tracker.py --tracker sort --input yolo
#   python run_tracker.py --tracker iou  --input gt      (정답 상자를 넣으면 순수한 추적 실력만 봄)
#   python run_tracker.py --det-dir dets_y26 --tag _y26  (YOLO26n 탐지로 추적)
#   python run_tracker.py --det-dir dets_i960 --gmc --noise scaled --oru --ocr --tag _i960_all  (10-7 선택 기능)
#   python v2.py tune run_tracker.py --det-dir dets_B1 --gmc --oru --ocr --low-thr 0.1 --margin 0.1 --tag _B1_T2  (16단계)
#   ... --low-thr 0.1 --margin 0.1 --low-classes 0 --tag _A1_T2P   (16단계 보충: 보행자에만 복구)
import argparse, collections, glob, os
from sort_tracker import Tracker

from tp_paths import SEQ_ROOT, DET_BASE, RES_ROOT as OUT_ROOT   # 12단계: python v2.py tune|test 로 새 데이터


def load_dets(seq, source, det_dir='dets'):
    per_frame = collections.defaultdict(list)
    if source == 'yolo':
        for line in open(os.path.join(DET_BASE, det_dir, f'{seq}.txt')):
            f, x1, y1, x2, y2, conf, cls = line.strip().split(',')
            per_frame[int(f)].append([float(x1), float(y1), float(x2), float(y2), float(conf), int(cls)])
    else:  # 정답 상자를 확신도 1인 탐지처럼 넣음
        for line in open(os.path.join(SEQ_ROOT, seq, 'gt.txt')):
            f, _, x, y, w, h, _, cls, _ = line.strip().split(',')
            x, y, w, h = float(x), float(y), float(w), float(h)
            per_frame[int(f)].append([x, y, x + w, y + h, 1.0, int(cls)])
    return per_frame


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracker', choices=['sort', 'iou'], default='sort')
    ap.add_argument('--input', choices=['yolo', 'gt'], default='yolo')
    ap.add_argument('--max-age', type=int, default=30)
    ap.add_argument('--min-hits', type=int, default=3)
    ap.add_argument('--iou-thr', type=float, default=0.3)
    ap.add_argument('--det-thr', type=float, default=0.3)
    ap.add_argument('--seqs', default='')          # 예: --seqs tune (조정용 2개만)
    ap.add_argument('--tag', default='')           # 결과 폴더 이름 뒤에 붙일 말 (예: _age60)
    ap.add_argument('--det-dir', default='dets')   # 탐지 캐시 폴더 (예: dets_y26)
    ap.add_argument('--gmc', action='store_true')  # 카메라 움직임 보정 (gmc.py, BoT-SORT 방식)
    ap.add_argument('--noise', choices=['fixed', 'scaled'], default='fixed')  # scaled: 상자 크기 비례 칼만 잡음
    ap.add_argument('--oru', action='store_true')  # OC-SORT ORU: 다시 찾았을 때 가상 관측으로 칼만 다시 갱신
    ap.add_argument('--ocr', action='store_true')  # OC-SORT OCR: 마지막으로 본 상자로 두 번째 매칭
    ap.add_argument('--low-thr', type=float, default=None)  # 16단계 T1: 확정 트랙을 0.1~det-thr 탐지와 한 번 더 매칭 (예: 0.1)
    ap.add_argument('--margin', type=float, default=0.0)    # 16단계 T2: 저신뢰도 매칭의 1등·2등 IoU 차이 기준 (예: 0.1)
    ap.add_argument('--low-classes', default='')            # 16단계 T1P·T2P: 복구할 클래스 번호, 쉼표로 (예: 0 = 보행자). 비우면 모두
    args = ap.parse_args()
    print(f'options: gmc={args.gmc} noise={args.noise} oru={args.oru} ocr={args.ocr} det_dir={args.det_dir}'
          + (f' low_thr={args.low_thr} margin={args.margin}' if args.low_thr is not None else '')
          + (f' low_classes={args.low_classes}' if args.low_classes else ''))
    low_classes = {int(c) for c in args.low_classes.split(',')} if args.low_classes else None
    if args.gmc:
        from gmc import load_warps

    out_dir = os.path.join(OUT_ROOT, f'{args.tracker}_{args.input}{args.tag}')
    os.makedirs(out_dir, exist_ok=True)
    for seq in sorted(os.listdir(SEQ_ROOT)):
        if args.seqs and args.seqs not in seq:
            continue
        n_frames = len(glob.glob(os.path.join(SEQ_ROOT, seq, 'img', '*.jpg')))
        dets = load_dets(seq, args.input, args.det_dir)
        trk = Tracker(args.max_age, args.min_hits, args.iou_thr, args.det_thr, use_kalman=(args.tracker == 'sort'),
                      noise=args.noise, oru=args.oru, ocr=args.ocr, low_thr=args.low_thr, margin=args.margin,
                      low_classes=low_classes)
        warps = load_warps(seq) if args.gmc else None
        with open(os.path.join(out_dir, f'{seq}.txt'), 'w') as f:
            for fr in range(1, n_frames + 1):
                for x1, y1, x2, y2, tid, cls in trk.update(dets.get(fr, []), warps[fr - 1] if warps is not None else None):
                    f.write(f"{fr},{tid},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},1,{cls},1\n")
        print(seq, 'done')
    print('saved to', out_dir)
