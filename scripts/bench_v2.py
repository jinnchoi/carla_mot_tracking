# bench_v2.py : 17단계 속도 측정. 한 영상의 앞 N프레임으로 단계별 시간(ms/프레임)과 전체 fps를 잽니다.
#   python v2.py tune bench_v2.py              새 조정용 첫 영상, frozen.json의 탐지기·옵션 (없으면 A1 + 내 SORT)
#   python v2.py tune bench_v2.py --frames 300 --seq seq13_night_tune
# 재는 것 (GPU 한 장, 배치 1, 프레임마다 따로):
#   읽기(cv2.imread) / 탐지 640·고른 해상도 (전처리~후처리 포함) / 카메라 보정(GMC) / 내 SORT 갱신 / BoT-SORT 전체(model.track)
# 처음 20프레임은 준비(warm-up)로 빼고 잽니다. 다른 프로그램(CARLA, 학습)을 끄고 실행하세요.
import argparse, glob, json, os, statistics, time

import cv2
import tp_paths
from gmc import compute_warps
from run_tracker import load_dets
from sort_tracker import Tracker

ROOT = 'C:/autonomous'
FROZEN = ROOT + '/upgrade_v2/frozen.json'
BASE_W = ROOT + '/runs/detect/carla_y8n_e100/weights/best.pt'
WARM = 20


def sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def timed(fn, items):
    out = []
    for i, x in enumerate(items):
        sync()
        t = time.perf_counter()
        fn(x)
        sync()
        if i >= WARM:
            out.append((time.perf_counter() - t) * 1000)
    return statistics.mean(out) if out else float('nan')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=300)
    ap.add_argument('--seq', default='')
    a = ap.parse_args()
    from ultralytics import YOLO
    import run_bytetrack

    seq = a.seq or sorted(os.listdir(tp_paths.SEQ_ROOT))[0]
    frames = sorted(glob.glob(os.path.join(tp_paths.SEQ_ROOT, seq, 'img', '*.jpg')))[:a.frames + WARM]
    if os.path.exists(FROZEN):
        fz = json.load(open(FROZEN, encoding='utf-8'))
        det, w, size, targs = fz['detector'], fz['weights'], fz['imgsz'], fz['tracker_args']
    else:
        det, w, size, targs = 'A1', BASE_W, 960, ['--gmc', '--oru', '--ocr']
        print('frozen.json이 없어 A1(기존 가중치, 960) + 내 SORT로 잽니다.')
    low = float(targs[targs.index('--low-thr') + 1]) if '--low-thr' in targs else None
    margin = float(targs[targs.index('--margin') + 1]) if '--margin' in targs else 0.0
    print(f'영상 {seq}, {len(frames) - WARM}프레임(+준비 {WARM}), 탐지기 {det} {size}, 추적 옵션 {" ".join(targs)}')

    imgs = [cv2.imread(p) for p in frames]
    t_read = timed(cv2.imread, frames)
    base = YOLO(BASE_W)
    t_det640 = timed(lambda im: base(im, conf=0.1, imgsz=640, verbose=False), imgs)
    model = YOLO(w)
    t_det = timed(lambda im: model(im, conf=0.1, imgsz=size, verbose=False), imgs)

    t = time.perf_counter()
    compute_warps(frames)
    t_gmc = (time.perf_counter() - t) * 1000 / len(frames)       # 흑백 변환·축소·특징점·광학 흐름 (이미지 읽기 포함)

    det_dir = f'dets_{det}'
    path = os.path.join(tp_paths.DET_BASE, det_dir, f'{seq}.txt')
    if not os.path.exists(path):
        det_dir, path = 'dets_A1', os.path.join(tp_paths.DET_BASE, 'dets_A1', f'{seq}.txt')
    dets = load_dets(seq, 'yolo', det_dir)
    warps = compute_warps(frames) if '--gmc' in targs else None

    def track_time(use_warp, **kw):
        trk = Tracker(**kw)
        it = list(range(1, len(frames) + 1))
        return timed(lambda fr: trk.update(dets.get(fr, []), warps[fr - 1] if use_warp and warps is not None else None), it)
    t_sort_basic = track_time(False)
    t_sort = track_time(True, oru='--oru' in targs, ocr='--ocr' in targs, low_thr=low, margin=margin)

    cfg = run_bytetrack.make_cfg('botsort', 0.5, 60, 'bench_botsort')
    bt = YOLO(w)
    t_bot = timed(lambda p: bt.track(p, persist=True, tracker=cfg, classes=[0, 2], imgsz=size, verbose=False), frames)

    rows = [
        ('M1: 읽기 + 탐지 640 + 기본 SORT', t_read + t_det640 + t_sort_basic),
        (f'M3: 읽기 + 탐지 {size} + GMC + 내 SORT', t_read + t_det + (t_gmc if warps is not None else 0) + t_sort),
        (f'M4: BoT-SORT 전체 (읽기·탐지 {size}·GMC 포함)', t_bot),
    ]
    print(f'\n단계별 (ms/프레임): 읽기 {t_read:.1f} / 탐지 640 {t_det640:.1f} / 탐지 {size} {t_det:.1f} / '
          f'GMC {t_gmc:.1f} / 기본 SORT {t_sort_basic:.2f} / 내 SORT {t_sort:.2f}')
    print(f"{'방법':<40}{'ms/프레임':>10}{'fps':>8}")
    for name, ms in rows:
        print(f'{name:<40}{ms:>10.1f}{1000 / ms:>8.1f}')
    print('CARLA 카메라는 20fps(0.05초 간격)입니다. fps가 20 이상이면 실시간으로 따라갈 수 있습니다.')
    out = os.path.join(tp_paths.RES_ROOT, 'bench_v2.json')
    os.makedirs(tp_paths.RES_ROOT, exist_ok=True)
    json.dump({'seq': seq, 'frames': len(frames) - WARM, 'detector': det, 'imgsz': size,
               'ms': {'read': t_read, 'det640': t_det640, f'det{size}': t_det, 'gmc': t_gmc,
                      'sort_basic': t_sort_basic, 'sort_final': t_sort, 'botsort_e2e': t_bot},
               'methods': {n: {'ms': ms, 'fps': 1000 / ms} for n, ms in rows}},
              open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('저장:', out)
