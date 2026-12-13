# freeze_v2.py : 17단계 시작. 조정용에서 고른 설정을 frozen.json에 고정합니다. 이 파일이 생긴 뒤에만 시험용(v2.py test)을 쓸 수 있습니다.
#   python freeze_v2.py              select_v2.json(탐지기 + 복구 결정)을 읽어 고정
#   python freeze_v2.py --no-recovery   16단계를 하지 않았을 때 (복구 없음으로 고정)
#   python freeze_v2.py --explore C1    규칙상 제외된 후보 하나를 시험용에서 참고로 함께 채점(M3x). 선택(M3)은 바뀌지 않음
# 고정하는 것: 탐지기 이름·가중치·해상도, 내 SORT 옵션, 복구 옵션, BoT-SORT 비교 설정,
#              가중치 파일과 채점·추적 스크립트의 SHA-256 (시험 뒤 무엇이 바뀌었는지 확인용)
# 이미 frozen.json이 있으면 덮어쓰지 않습니다(시험용은 한 번만 채점).
import argparse, hashlib, json, os, sys, time

ROOT = 'C:/autonomous'
SEL = ROOT + '/upgrade_v2/results/select_v2.json'
FROZEN = ROOT + '/upgrade_v2/frozen.json'
BASE_W = ROOT + '/runs/detect/carla_y8n_e100/weights/best.pt'
RUN = ROOT + '/upgrade_v2/runs/{}/weights/last.pt'
CANDS = {   # select_v2.py의 후보 표와 같음 (이름: 추론 해상도, 가중치, 설명). --explore에만 씀
    'A0': (640, BASE_W, '기존, 640 추론'),
    'A1': (960, BASE_W, '기존, 960 추론'),
    'B0': (960, RUN.format('B0_i640_e30_b8_s0'), '30ep 640 학습'),
    'B1': (960, RUN.format('B1_i960_e30_b8_s0'), '30ep 960 학습'),
    'C1': (960, RUN.format('C1_i960_e30_b8_s0'), '960 + 표적 데이터'),
    'C2': (960, RUN.format('C2_i960_e30_b8_s0'), '960 + 균등 데이터'),
}
SCRIPTS = ['sort_tracker.py', 'run_tracker.py', 'gmc.py', 'eval_mot.py', 'det_recall.py', 'cache_detections_plus.py',
           'run_bytetrack.py', 'final_v2.py', 'tp_paths.py']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-recovery', action='store_true')
    ap.add_argument('--explore', default='')      # 참고 비교 후보 이름(예: C1). 시험용을 열기 전에 정해 여기서 고정
    a = ap.parse_args()
    if os.path.exists(FROZEN):
        sys.exit(f'이미 고정되어 있습니다: {FROZEN}  (시험용은 한 번만 채점합니다. 덮어쓰지 않음)')
    if not os.path.exists(SEL):
        sys.exit('select_v2.json이 없습니다. 먼저 python v2.py tune select_v2.py detectors')
    s = json.load(open(SEL, encoding='utf-8'))
    if 'recovery' not in s and not a.no_recovery:
        sys.exit('복구 결정이 없습니다. python v2.py tune select_v2.py recovery 를 하거나, 16단계를 건너뛰었으면 --no-recovery')
    rec = s.get('recovery') or {'variant': 'T0', 'low_thr': None, 'margin': 0.0}
    for w in (s['weights'], BASE_W):
        if not os.path.exists(w):
            sys.exit(f'가중치 파일이 없습니다: {w}')
    missing = [p for p in SCRIPTS if not os.path.exists(p)]
    if missing:
        sys.exit(f'스크립트가 없습니다: {missing} (C:\\autonomous 에서 실행하세요)')
    explore = None
    if a.explore:
        if a.explore not in CANDS:
            sys.exit(f'--explore 후보 이름이 이상합니다: {a.explore} (가능: {", ".join(CANDS)})')
        if a.explore == s['detector']:
            sys.exit(f'{a.explore}는 이미 선택된 탐지기입니다. --explore 없이 실행하세요.')
        ez, ew, ed = CANDS[a.explore]
        if not os.path.exists(ew):
            sys.exit(f'가중치 파일이 없습니다: {ew}')
        explore = {'name': a.explore, 'weights': ew, 'imgsz': ez, 'desc': ed, 'weights_sha256': sha(ew)}
    extra = [] if rec['low_thr'] is None else ['--low-thr', str(rec['low_thr'])] + \
        (['--margin', str(rec['margin'])] if rec['margin'] else []) + \
        (['--low-classes', rec['low_classes']] if rec.get('low_classes') else [])
    frozen = {
        'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'detector': s['detector'], 'weights': s['weights'], 'imgsz': s['imgsz'],
        'weights_sha256': sha(s['weights']), 'base_weights': BASE_W, 'base_weights_sha256': sha(BASE_W),
        'tracker_args': s['tracker_args'] + extra, 'recovery': rec,
        'methods': {
            'M1': 'A0(기존 가중치, 640) + 기본 SORT',
            'M2': 'A1(기존 가중치, 960) + 내 SORT(카메라 보정+ORU+OCR)',
            'M3': f"{s['detector']}({s['imgsz']}) + 내 SORT" + (f" + 복구 {rec['variant']}" if extra else ''),
            'M4': f"BoT-SORT(high 0.5, buffer 60) + {s['detector']} 가중치, {s['imgsz']}",
        },
        'botsort': {'cfg': 'botsort', 'high': 0.5, 'buffer': 60},
        'exploratory': explore,
        'goals_vs_A1': {'rain_small_ped_recall': 0.10, 'night_car_precision': 0.05, 'macro_IDF1': 0.0},
        'scripts_sha256': {p: sha(p) for p in SCRIPTS},
        'selection': s,
    }
    if explore:
        frozen['methods']['M3x'] = (f"참고: {explore['name']}({explore['imgsz']}, {explore['desc']}) + M3와 같은 추적 설정"
                                    f" (조정용 규칙에서 제외된 후보, 시험용 열기 전에 추가)")
    with open(FROZEN, 'w', encoding='utf-8') as f:
        json.dump(frozen, f, ensure_ascii=False, indent=2)
    print('고정했습니다:', FROZEN)
    for k, v in frozen['methods'].items():
        print(f'  {k}: {v}')
    print('  추적 옵션:', ' '.join(frozen['tracker_args']))
    print('다음: python v2.py test final_v2.py   (시험용 6개, 한 번만)')
