# run_bytetrack.py : ultralytics에 들어 있는 ByteTrack(또는 BoT-SORT)으로 기준선을 만듭니다.
#   python run_bytetrack.py                                   (기본 ByteTrack → results/bytetrack_yolo)
#   python run_bytetrack.py --cfg bytetrack --high 0.5 --buffer 60 --seqs tune --name bt_h50_b60
#   python run_bytetrack.py --cfg botsort --name botsort_yolo  (카메라 움직임 보정이 들어간 BoT-SORT)
#   python run_bytetrack.py --cfg botsort --high 0.5 --buffer 60 --imgsz 960 --name botsort_tuned_i960  (입력 해상도 960)
#   python run_bytetrack.py --cfg botsort --high 0.5 --buffer 60 --imgsz 960 --gmc none --name botsort_tuned_i960_nogmc
#       (--gmc none: 카메라 움직임 보정을 끔. BoT-SORT가 내 SORT보다 나은 이유가 이 보정인지 확인용)
# --high: 이 확신도 이상인 탐지로 먼저 짝짓고 새 트랙을 시작함(내 추적기의 det-thr에 해당)
# --buffer: 안 보여도 트랙을 기억하는 프레임 수(내 추적기의 max-age에 해당)
import argparse, glob, os, re
import ultralytics
from ultralytics import YOLO

from tp_paths import SEQ_ROOT, RES_ROOT   # 12단계: python v2.py tune|test 로 새 데이터
WEIGHTS = 'runs/detect/carla_y8n_e100/weights/best.pt'   # --weights로 바꿀 수 있음


def make_cfg(kind, high, buffer, name, gmc=None):
    """ultralytics 기본 설정 파일을 글자 그대로 읽어 세 줄의 값만 바꾼 새 설정 파일을 만듭니다.
    (yaml 모듈 없이 동작하도록, 'key: value' 줄을 직접 고칩니다.)"""
    src = os.path.join(os.path.dirname(ultralytics.__file__), 'cfg', 'trackers', f'{kind}.yaml')
    text = open(src, encoding='utf-8').read()
    new_vals = {}
    if high is not None:
        new_vals['track_high_thresh'] = high
        new_vals['new_track_thresh'] = high
    if buffer is not None:
        new_vals['track_buffer'] = buffer
    if gmc is not None:
        new_vals['gmc_method'] = gmc
    for key, val in new_vals.items():
        text, n = re.subn(rf'^({key}\s*:\s*)[^#\n]*', rf'\g<1>{val} ', text, flags=re.M)
        if n != 1:
            raise SystemExit(f'{src} 에서 {key} 줄을 찾지 못했습니다')
    os.makedirs(os.path.join(RES_ROOT, 'tracker_cfg'), exist_ok=True)
    path = os.path.join(RES_ROOT, 'tracker_cfg', f'{name}.yaml')
    open(path, 'w', encoding='utf-8').write(text)
    shown = {}
    for key in ('tracker_type', 'track_high_thresh', 'new_track_thresh', 'track_buffer', 'gmc_method'):
        m = re.search(rf'^{key}\s*:\s*([^#\n]*)', text, flags=re.M)
        shown[key] = m.group(1).strip() if m else None
    print('tracker cfg:', shown)
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', choices=['bytetrack', 'botsort'], default='bytetrack')
    ap.add_argument('--high', type=float, default=None)   # 안 주면 ultralytics 기본값 0.25
    ap.add_argument('--buffer', type=int, default=None)   # 안 주면 ultralytics 기본값 30
    ap.add_argument('--seqs', default='')                 # 예: --seqs tune (조정용 2개만)
    ap.add_argument('--imgsz', type=int, default=640)    # 탐지 입력 해상도 (내 추적기의 dets_i960과 같은 조건 비교용)
    ap.add_argument('--gmc', default=None)               # BoT-SORT 카메라 움직임 보정 방법 (예: none). 안 주면 기본 sparseOptFlow
    ap.add_argument('--weights', default=WEIGHTS)        # 12단계: 미세조정한 모델 (예: upgrade_v2/runs/B1_.../weights/last.pt)
    ap.add_argument('--name', default='')                 # 결과 폴더 이름 (기본: bytetrack_yolo 또는 botsort_yolo)
    args = ap.parse_args()

    name = args.name or f'{args.cfg}_yolo'
    out = os.path.join(RES_ROOT, name)
    os.makedirs(out, exist_ok=True)
    tracker = make_cfg(args.cfg, args.high, args.buffer, name, args.gmc)
    for seq in sorted(os.listdir(SEQ_ROOT)):
        if args.seqs and args.seqs not in seq:
            continue
        model = YOLO(args.weights)                  # 시퀀스마다 새로 불러 추적 기억을 지움
        frames = sorted(glob.glob(os.path.join(SEQ_ROOT, seq, 'img', '*.jpg')))
        with open(os.path.join(out, f'{seq}.txt'), 'w') as f:
            for i, path in enumerate(frames, start=1):
                r = model.track(path, persist=True, tracker=tracker, classes=[0, 2], imgsz=args.imgsz, verbose=False)[0]
                if r.boxes.id is None:         # 이 프레임에 확정된 트랙이 없음
                    continue
                for (x1, y1, x2, y2), tid, conf, cls in zip(r.boxes.xyxy.tolist(), r.boxes.id.tolist(),
                                                           r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    f.write(f"{i},{int(tid)},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{conf:.3f},{int(cls)},1\n")
        print(seq, 'done')
    print('saved to', out)
