# select_v2.py : 15·16단계. 새 조정용 영상 3개(seq11~13)로 탐지기와 저신뢰도 복구를 미리 정한 규칙대로 고릅니다.
#   python v2.py tune select_v2.py detectors      탐지 캐시가 있는 후보(A0 A1 B0 B1 C1 C2) 모두를 같은 추적기로 돌려 채점·선택
#   python v2.py tune select_v2.py diag           후보마다 lowconf·nightfp 진단 (어떤 오류가 줄었는지, 고르는 데는 안 씀)
#   python v2.py tune select_v2.py recovery       고른 탐지기로 T0(복구 없음)·T1·T2 비교, 채택 여부 결정
# 추적기는 어제 고른 내 SORT 그대로: 카메라 보정 + ORU + OCR, det-thr 0.3, max-age 30, min-hits 3, IoU 0.3.
# 결과: upgrade_v2/results/select_v2.json (freeze_v2.py가 읽음), select_v2_detectors.csv, select_v2_recovery.csv
# 규칙(가이드 12-2, 결과를 보기 전에 고정):
#   - 6칸(보행자·승용차 × 맑음·비·밤) IDF1 평균(macro)이 가장 높은 후보
#   - 1등과 .005 이하 차이면 비 작은 보행자 재현율이 높은 쪽, 그다음 입력 해상도가 작은(빠른) 쪽
#   - 맑은 날 승용차 MOTA 또는 밤 승용차 정밀도가 A1보다 .03 넘게 낮으면 제외
#   - 복구(T1·T2)는 6칸 IDF1 평균을 T0보다 .005 넘게 올릴 때만 채택
#   - 보충(12-13 11:00, 시험용을 열기 전): 보행자에만 복구하는 T1P·T2P를 후보에 더하고,
#     보행자·승용차 전체 MOTA가 T0보다 .03 넘게 떨어지는 복구는 제외 (탐지기 제외 규칙과 같은 기준)
import csv, json, math, os, subprocess, sys, time

import tp_paths
from det_recall import score as det_score
from eval_mot import evaluate

if tp_paths.MODE != 'v2':
    sys.exit('새 조정용에서만 씁니다: python v2.py tune select_v2.py ...')

ROOT = 'C:/autonomous'
BASE_W = ROOT + '/runs/detect/carla_y8n_e100/weights/best.pt'
RUN = ROOT + '/upgrade_v2/runs/{}/weights/last.pt'
CANDS = {   # 이름: (추론 해상도, 가중치, 설명)
    'A0': (640, BASE_W, '기존, 640 추론'),
    'A1': (960, BASE_W, '기존, 960 추론'),
    'B0': (960, RUN.format('B0_i640_e30_b8_s0'), '30ep 640 학습'),
    'B1': (960, RUN.format('B1_i960_e30_b8_s0'), '30ep 960 학습'),
    'C1': (960, RUN.format('C1_i960_e30_b8_s0'), '960 + 표적 데이터'),
    'C2': (960, RUN.format('C2_i960_e30_b8_s0'), '960 + 균등 데이터'),
}
TRACK = ['--gmc', '--oru', '--ocr']                 # det-thr·max-age·min-hits·IoU는 기본값(0.3, 30, 3, 0.3)
RECOVERY = {'T0': None, 'T1': (0.1, 0.0, ''), 'T2': (0.1, 0.1, ''),        # (low_thr, margin, 복구할 클래스)
            'T1P': (0.1, 0.0, '0'), 'T2P': (0.1, 0.1, '0')}              # P = 보행자(0)에만 복구
CELLS = [(c, k) for c in ('Pedestrian', 'Car') for k in ('clear', 'rain', 'night')]
TIE, EXCL, ADOPT = 0.005, 0.03, 0.005
OUT = os.path.join(tp_paths.RES_ROOT, 'select_v2.json')


def seqs():
    return sorted(os.listdir(tp_paths.SEQ_ROOT))


def has_dets(name):
    d = os.path.join(tp_paths.DET_BASE, f'dets_{name}')
    return all(os.path.exists(os.path.join(d, f'{s}.txt')) for s in seqs())


def run_tracker(det, tag, extra=()):
    cmd = [sys.executable, 'run_tracker.py', '--det-dir', f'dets_{det}', *TRACK, *extra, '--tag', tag]
    print('>>', ' '.join(cmd[1:]), flush=True)
    if subprocess.call(cmd, stdout=subprocess.DEVNULL) != 0:
        sys.exit('run_tracker.py가 실패했습니다. 위 명령을 직접 실행해 오류를 확인하세요.')
    return f'sort_yolo{tag}'


def mot_scores(method):
    """조건·클래스별로 영상을 합친 MOTA·IDF1, IDSW, 1000 TP당 IDSW, 6칸 IDF1 평균"""
    acc = {}
    for s in seqs():
        cond = s.split('_')[1]
        for cls, r in evaluate(method, s).items():
            for k in (cond, 'all'):
                a = acc.setdefault((cls, k), [0] * 7)   # fp fn sw gt idtp idfp idfn
                for i, key in enumerate(('num_false_positives', 'num_misses', 'num_switches', 'num_objects',
                                         'idtp', 'idfp', 'idfn')):
                    a[i] += r[key]
    out = {}
    for (cls, k), (fp, fn, sw, gt, tp, ifp, ifn) in acc.items():
        out[f'{cls}_{k}_MOTA'] = 1 - (fp + fn + sw) / gt if gt else float('nan')
        out[f'{cls}_{k}_IDF1'] = 2 * tp / (2 * tp + ifp + ifn) if tp + ifp + ifn else float('nan')
        out[f'{cls}_{k}_IDSW'] = int(sw)
        out[f'{cls}_{k}_IDSW_per_1kTP'] = 1000 * sw / (gt - fn) if gt - fn > 0 else float('nan')
    vals = [out.get(f'{c}_{k}_IDF1', float('nan')) for c, k in CELLS]
    vals = [v for v in vals if not math.isnan(v)]
    out['macro_IDF1'] = sum(vals) / len(vals) if vals else float('nan')
    out['n_cells'] = len(vals)
    return out


def det_scores(det):
    """탐지만: 비 작은 보행자 재현율, 밤 승용차 정밀도, 클래스별 전체 재현율·정밀도"""
    rec, prec = {}, {}
    for s in seqs():
        cond = s.split('_')[1]
        r, p = det_score(f'dets_{det}', s)
        for (c, size), (n, k) in r.items():
            for kk in (cond, 'all'):
                v = rec.setdefault((c, size, kk), [0, 0])
                v[0] += n
                v[1] += k
        for c, (n, k) in p.items():
            for kk in (cond, 'all'):
                v = prec.setdefault((c, kk), [0, 0])
                v[0] += n
                v[1] += k
    f = lambda d, key: (d[key][1] / d[key][0]) if key in d and d[key][0] else float('nan')
    return {'rain_small_ped_recall': f(rec, (0, 'small', 'rain')),
            'night_car_precision': f(prec, (2, 'night')),
            'ped_recall': f(rec, (0, 'all', 'all')), 'ped_precision': f(prec, (0, 'all')),
            'car_recall': f(rec, (2, 'all', 'all')), 'car_precision': f(prec, (2, 'all'))}


def fmt(v):
    return '   -  ' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:6.3f}'


def load_json():
    return json.load(open(OUT, encoding='utf-8')) if os.path.exists(OUT) else {}


def save_json(d):
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    print('저장:', OUT)


def detectors():
    names = [n for n in CANDS if has_dets(n)]
    missing = [n for n in CANDS if n not in names]
    print(f'조정용 영상: {", ".join(seqs())}')
    print(f'후보: {" ".join(names)}' + (f'   (탐지 캐시 없음: {" ".join(missing)})' if missing else ''))
    if 'A1' not in names:
        sys.exit('A1(기존 가중치, 960) 캐시가 있어야 제외 기준을 적용할 수 있습니다.')
    rows = {}
    for n in names:
        m = run_tracker(n, f'_v2_{n}')
        rows[n] = {**mot_scores(m), **det_scores(n), 'method': m}
    a1 = rows['A1']
    for n, r in rows.items():
        why = []
        if r['Car_clear_MOTA'] < a1['Car_clear_MOTA'] - EXCL:
            why.append('맑음 승용차 MOTA')
        if r['night_car_precision'] < a1['night_car_precision'] - EXCL:
            why.append('밤 승용차 정밀도')
        r['excluded'] = ', '.join(why)
    ok = [n for n in rows if not rows[n]['excluded']]
    best = max(rows[n]['macro_IDF1'] for n in ok)
    tied = [n for n in ok if best - rows[n]['macro_IDF1'] <= TIE]
    pick = max(tied, key=lambda n: (rows[n]['rain_small_ped_recall'], -CANDS[n][0], -list(CANDS).index(n)))

    print('\n6칸 IDF1 (영상 합산) · macro · 탐지 지표')
    head = ['P맑음', 'P비', 'P밤', 'C맑음', 'C비', 'C밤', 'macro', '비작은P재현', '밤C정밀', 'C맑음MOTA', 'P_IDSW/1kTP']
    print(f"{'후보':<5}" + ''.join(f'{h:>11}' for h in head) + '  비고')
    for n, r in rows.items():
        cells = [r.get(f'{c}_{k}_IDF1') for c, k in CELLS]
        vals = cells + [r['macro_IDF1'], r['rain_small_ped_recall'], r['night_car_precision'],
                        r['Car_clear_MOTA'], r['Pedestrian_all_IDSW_per_1kTP']]
        note = ('제외: ' + r['excluded']) if r['excluded'] else ('동점권' if n in tied and len(tied) > 1 else '')
        print(f'{n:<5}' + ''.join(f'{fmt(v):>11}' for v in vals) + f'  {note}{"  ← 선택" if n == pick else ""}')
    if len(tied) > 1:
        print(f'1등과 {TIE} 이하 차이 후보: {", ".join(tied)} → 비 작은 보행자 재현율, 그다음 해상도로 결정')
    print(f'\n선택: {pick} ({CANDS[pick][2]}), macro IDF1 {rows[pick]["macro_IDF1"]:.3f}'
          f' (A1 {a1["macro_IDF1"]:.3f}, 차이 {rows[pick]["macro_IDF1"] - a1["macro_IDF1"]:+.3f})')
    print('주의: 조정용은 날씨마다 영상 1개라 이 차이는 표본이 작은 근거입니다. 확정 판단은 17단계 시험용으로 합니다.')

    keys = ['method', 'macro_IDF1'] + [f'{c}_{k}_{m}' for c in ('Pedestrian', 'Car')
                                         for k in ('clear', 'rain', 'night', 'all') for m in ('MOTA', 'IDF1', 'IDSW')] + \
           ['Pedestrian_all_IDSW_per_1kTP', 'Car_all_IDSW_per_1kTP', 'rain_small_ped_recall', 'night_car_precision',
            'ped_recall', 'ped_precision', 'car_recall', 'car_precision', 'excluded']
    path = os.path.join(tp_paths.RES_ROOT, 'select_v2_detectors.csv')
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['candidate', 'imgsz', 'weights'] + keys)
        for n, r in rows.items():
            w.writerow([n, CANDS[n][0], CANDS[n][1]] + [r.get(k, '') for k in keys])
    print('CSV:', path)
    d = load_json()
    if d.get('detector') and d['detector'] != pick:
        print(f'이전 선택({d["detector"]})과 다릅니다. 복구(recovery) 결과는 지웁니다.')
        d.pop('recovery', None)
    d.update({'detector': pick, 'imgsz': CANDS[pick][0], 'weights': CANDS[pick][1], 'det_dir': f'dets_{pick}',
              'tracker_args': TRACK, 'candidates': {n: {k: rows[n][k] for k in ('macro_IDF1', 'rain_small_ped_recall',
                                                                                  'night_car_precision', 'Car_clear_MOTA',
                                                                                  'excluded')} for n in rows},
              'selected_at': time.strftime('%Y-%m-%d %H:%M:%S')})
    save_json(d)
    print('다음: python v2.py tune select_v2.py recovery')


def diag():
    import check_v2
    for n in CANDS:
        if has_dets(n):
            print(f'\n===== {n} ({CANDS[n][2]}) =====')
            check_v2.lowconf(f'dets_{n}')
            check_v2.nightfp(f'dets_{n}', 0)


def recovery():
    d = load_json()
    if 'detector' not in d:
        sys.exit('먼저 python v2.py tune select_v2.py detectors')
    det = d['detector']
    rows = {}
    for t, opt in RECOVERY.items():
        extra = [] if opt is None else ['--low-thr', str(opt[0])] + (['--margin', str(opt[1])] if opt[1] else []) \
            + (['--low-classes', opt[2]] if opt[2] else [])
        rows[t] = mot_scores(run_tracker(det, f'_v2_{det}' + ('' if t == 'T0' else f'_{t}'), extra))
    base = rows['T0']['macro_IDF1']
    drop = {t: max(rows['T0'][f'{c}_all_MOTA'] - rows[t][f'{c}_all_MOTA'] for c in ('Pedestrian', 'Car'))
            for t in rows}
    ok = [t for t in RECOVERY if t != 'T0' and drop[t] <= EXCL]
    best_t = max(ok, key=lambda t: rows[t]['macro_IDF1']) if ok else None
    adopt = best_t is not None and rows[best_t]['macro_IDF1'] - base > ADOPT
    print(f'\n탐지기 {det}: 저신뢰도 복구 비교 (T1 = 0.1~0.3 탐지로 확정 트랙만 한 번 더, T2 = T1 + 모호한 짝 건너뛰기 0.1,'
          f' P = 보행자에만)')
    head = ['P맑음', 'P비', 'P밤', 'C맑음', 'C비', 'C밤', 'macro', 'P MOTA', 'C MOTA', 'P IDSW', 'C IDSW']
    print(f"{'':<4}" + ''.join(f'{h:>9}' for h in head))
    for t, r in rows.items():
        vals = [r.get(f'{c}_{k}_IDF1') for c, k in CELLS] + [r['macro_IDF1'], r['Pedestrian_all_MOTA'],
                                                              r['Car_all_MOTA']]
        print(f'{t:<4}' + ''.join(f'{fmt(v):>9}' for v in vals) +
              f"{r['Pedestrian_all_IDSW']:>9}{r['Car_all_IDSW']:>9}" +
              ('' if t == 'T0' else ('  제외(MOTA -%.3f)' % drop[t] if drop[t] > EXCL else '  통과')))
    if best_t is None:
        print(f'\n모든 복구가 MOTA 기준({EXCL})에 걸려 채택하지 않음(T0 유지)')
    else:
        diff = rows[best_t]['macro_IDF1'] - base
        print(f'\n기준을 통과한 복구 중 가장 나은 {best_t}: macro {diff:+.3f} → ' +
              (f'기준 {ADOPT}를 넘어 채택' if adopt else f'기준 {ADOPT} 이하라 채택하지 않음(T0 유지)'))
    path = os.path.join(tp_paths.RES_ROOT, 'select_v2_recovery.csv')
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        keys = sorted(rows['T0'])
        w.writerow(['variant'] + keys)
        for t, r in rows.items():
            w.writerow([t] + [r[k] for k in keys])
    print('CSV:', path)
    opt = RECOVERY[best_t] if adopt else None
    d['recovery'] = {'variant': best_t if adopt else 'T0', 'low_thr': opt[0] if opt else None,
                     'margin': opt[1] if opt else 0.0, 'low_classes': opt[2] if opt else '',
                     'mota_drop': drop,
                     'macro': {t: rows[t]['macro_IDF1'] for t in rows}, 'decided_at': time.strftime('%Y-%m-%d %H:%M:%S')}
    save_json(d)
    print('다음: python freeze_v2.py   (고정한 뒤에는 조정용 결과를 보고 설정을 바꾸지 않습니다)')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else ''
    if what == 'detectors':
        detectors()
    elif what == 'diag':
        diag()
    elif what == 'recovery':
        recovery()
    else:
        sys.exit('사용법: python v2.py tune select_v2.py detectors | diag | recovery')
