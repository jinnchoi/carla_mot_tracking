# final_v2.py : 17단계. 고정한 설정(frozen.json)으로 새 시험용 영상 6개(seq21~26)를 한 번 채점합니다.
#   python v2.py test final_v2.py
# 하는 일 (중간에 멈추면 다시 실행해도 됨. 끝난 탐지 캐시는 건너뜀):
#   1) 탐지 캐시: dets_A0(기존 640), dets_A1(기존 960), 고른 탐지기
#   2) 방법 4개 추적: M1 A0+기본 SORT, M2 A1+내 SORT, M3 고른 탐지기+내 SORT(+복구), M4 BoT-SORT(같은 가중치·해상도)
#      frozen.json에 참고 후보(exploratory)가 있으면 M3x = 그 탐지기 + M3와 같은 추적 설정도 채점(선택은 그대로 M3)
#   3) 채점: 조건·클래스별 MOTA·IDF1·IDSW(영상 합산), 1000 TP당 IDSW, 6칸 IDF1 평균, 맵(Town02·Town01)별
#   4) 탐지 지표: 비 작은 보행자 재현율, 밤 승용차 정밀도 (A0·A1·고른 탐지기)
#   5) 목표 확인(A1 대비): 비 작은 보행자 재현율 +.10, 밤 승용차 정밀도 +.05, 6칸 IDF1 평균 상승
#   6) 부호 검정: 영상 6개마다 (보행자 IDF1 + 승용차 IDF1)/2 를 비교. 6개 모두 이겨야 p≈.03
# 결과: upgrade_v2/test/results/final_v2_report.json, final_v2_summary.csv, final_v2_perseq.csv
# 보고서가 이미 있으면 다시 계산하지 않고 저장된 결과만 보여 줍니다(시험용은 한 번만 채점).
import argparse, csv, hashlib, json, math, os, subprocess, sys, time

import tp_paths
from det_recall import score as det_score
from eval_mot import evaluate

if tp_paths.MODE != 'v2test':
    sys.exit('시험용에서만 씁니다: python v2.py test final_v2.py')

ROOT = 'C:/autonomous'
FROZEN = ROOT + '/upgrade_v2/frozen.json'
REPORT = os.path.join(tp_paths.RES_ROOT, 'final_v2_report.json')
CELLS = [(c, k) for c in ('Pedestrian', 'Car') for k in ('clear', 'rain', 'night')]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def seqs():
    return sorted(os.listdir(tp_paths.SEQ_ROOT))


def run(cmd):
    print('>>', ' '.join(cmd[1:]), flush=True)
    if subprocess.call(cmd) != 0:
        sys.exit('위 명령이 실패했습니다. 오류를 확인한 뒤 다시 실행하세요(끝난 캐시는 건너뜀).')


def cache(name, weights, imgsz):
    d = os.path.join(tp_paths.DET_BASE, name)
    if all(os.path.exists(os.path.join(d, f'{s}.txt')) for s in seqs()):
        print(f'탐지 캐시 있음: {name}')
        return
    run([sys.executable, 'cache_detections_plus.py', '--weights', weights, '--imgsz', str(imgsz), '--out', name])


def binom_two_sided(k, n):
    """부호 검정: n번 중 k번 이김. 양쪽 정확 p값"""
    if n == 0:
        return float('nan')
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def pooled(rows, keep):
    """rows: (seq, cls, r) 목록 → 합친 MOTA·IDF1·IDSW·1000TP당 IDSW"""
    fp = fn = sw = gt = tp = ifp = ifn = 0
    for s, c, r in rows:
        if keep(s, c):
            fp += r['num_false_positives']; fn += r['num_misses']; sw += r['num_switches']; gt += r['num_objects']
            tp += r['idtp']; ifp += r['idfp']; ifn += r['idfn']
    nan = float('nan')
    return {'MOTA': 1 - (fp + fn + sw) / gt if gt else nan,
            'IDF1': 2 * tp / (2 * tp + ifp + ifn) if tp + ifp + ifn else nan,
            'IDSW': int(sw), 'GT': int(gt), 'IDSW_per_1kTP': 1000 * sw / (gt - fn) if gt - fn > 0 else nan}


def det_metrics(det_dir):
    rec, prec = {}, {}
    for s in seqs():
        cond = s.split('_')[1]
        r, p = det_score(det_dir, s)
        for (c, size), (n, k) in r.items():
            for kk in (cond, 'all'):
                v = rec.setdefault(f'{c}_{size}_{kk}', [0, 0]); v[0] += n; v[1] += k
        for c, (n, k) in p.items():
            for kk in (cond, 'all'):
                v = prec.setdefault(f'{c}_{kk}', [0, 0]); v[0] += n; v[1] += k
    f = lambda d, k: d[k][1] / d[k][0] if k in d and d[k][0] else float('nan')
    return {'rain_small_ped_recall': f(rec, '0_small_rain'), 'night_car_precision': f(prec, '2_night'),
            'ped_recall': f(rec, '0_all_all'), 'ped_small_recall': f(rec, '0_small_all'),
            'ped_precision': f(prec, '0_all'), 'car_recall': f(rec, '2_all_all'), 'car_precision': f(prec, '2_all')}


def show(report):
    fz = report['frozen']
    print(f"\n시험용 영상 {len(report['seqs'])}개: {', '.join(report['seqs'])}")
    for m, desc in fz['methods'].items():
        print(f'  {m}: {desc}')
    print(f"\n{'방법':<5}{'P맑음':>8}{'P비':>8}{'P밤':>8}{'C맑음':>8}{'C비':>8}{'C밤':>8}{'macro':>8}"
          f"{'P MOTA':>8}{'P IDF1':>8}{'C MOTA':>8}{'C IDF1':>8}{'P sw/1k':>9}{'C sw/1k':>9}")
    for m, s in report['summary'].items():
        cells = [s[f'{c}_{k}']['IDF1'] for c, k in CELLS]
        vals = cells + [s['macro_IDF1'], s['Pedestrian_all']['MOTA'], s['Pedestrian_all']['IDF1'],
                        s['Car_all']['MOTA'], s['Car_all']['IDF1']]
        print(f'{m:<5}' + ''.join(f'{v:8.3f}' for v in vals) +
              f"{s['Pedestrian_all']['IDSW_per_1kTP']:9.1f}{s['Car_all']['IDSW_per_1kTP']:9.1f}")
    print('\n맵별 6칸 IDF1 평균 (Town02 = 조정용과 같은 맵, Town01 = 처음 보는 맵)')
    for m, s in report['summary'].items():
        print(f'  {m}: ' + '  '.join(f'{t} {v:.3f}' for t, v in s['macro_by_town'].items()))
    print('\n탐지 지표 (확신도 0.3, IoU 0.5, 높이 15px 이상)')
    for d, v in report['det'].items():
        print(f"  {d:<10} 비 작은 보행자 재현율 {v['rain_small_ped_recall']:.3f}  밤 승용차 정밀도 {v['night_car_precision']:.3f}"
              f"  보행자 재현율 {v['ped_recall']:.3f}/정밀도 {v['ped_precision']:.3f}"
              f"  승용차 재현율 {v['car_recall']:.3f}/정밀도 {v['car_precision']:.3f}")
    print('\n목표 (A1 대비, 미리 정한 값)')
    for k, g in report['goals'].items():
        print(f"  {k}: {g['A1']:.3f} → {g['selected']:.3f} ({g['diff']:+.3f}, 목표 {g['target']:+.2f}) "
              f"{'달성' if g['met'] else '미달'}")
    if report.get('goals_explore'):
        print(f"\n참고 후보 {report['frozen']['exploratory']['name']} (M3x)의 같은 목표 (A1 대비, 선택과 무관)")
        for k, g in report['goals_explore'].items():
            print(f"  {k}: {g['A1']:.3f} → {g['selected']:.3f} ({g['diff']:+.3f}, 목표 {g['target']:+.2f}) "
                  f"{'달성' if g['met'] else '미달'}")
    print('\n부호 검정 (영상마다 (보행자 IDF1 + 승용차 IDF1)/2)')
    for k, t in report['sign_tests'].items():
        print(f"  {k}: 이김 {t['wins']} / 짐 {t['losses']} / 같음 {t['ties']}  p = {t['p']:.3f}")
    if report.get('changed_since_freeze'):
        print('\n주의: 고정 뒤 바뀐 파일:', ', '.join(report['changed_since_freeze']))
    print('\n결과:', REPORT)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--allow-changed', action='store_true')   # 고정 뒤 스크립트를 고쳤을 때(버그 수정 등). 보고서에 기록됨
    a = ap.parse_args()
    if os.path.exists(REPORT):
        print('이미 채점했습니다. 저장된 결과를 보여 줍니다(다시 계산하지 않음).')
        show(json.load(open(REPORT, encoding='utf-8')))
        sys.exit(0)
    fz = json.load(open(FROZEN, encoding='utf-8'))
    changed = [p for p, h in fz['scripts_sha256'].items() if not os.path.exists(p) or sha(p) != h]
    if sha(fz['weights']) != fz['weights_sha256'] or sha(fz['base_weights']) != fz['base_weights_sha256']:
        sys.exit('가중치 파일이 고정할 때와 다릅니다. 멈춥니다.')
    if changed and not a.allow_changed:
        sys.exit(f'고정 뒤 바뀐 스크립트: {changed}. 의도한 수정(버그 수정)이면 --allow-changed 로 실행하고 보고서에 적습니다.')
    S = seqs()
    if len(S) != 6:
        print(f'주의: 시험용 영상이 {len(S)}개입니다(계획은 6개).')
    t0 = time.time()

    # 1) 탐지 캐시
    sel, w, size = fz['detector'], fz['weights'], fz['imgsz']
    cache('dets_A0', fz['base_weights'], 640)
    cache('dets_A1', fz['base_weights'], 960)
    sel_dir = f'dets_{sel}'
    if sel not in ('A0', 'A1'):
        cache(sel_dir, w, size)
    ex = fz.get('exploratory')
    ex_dir = None
    if ex:
        if sha(ex['weights']) != ex['weights_sha256']:
            sys.exit('참고 후보 가중치 파일이 고정할 때와 다릅니다. 멈춥니다.')
        ex_dir = f"dets_{ex['name']}"
        cache(ex_dir, ex['weights'], ex['imgsz'])

    # 2) 추적 4개
    py = sys.executable
    run([py, 'run_tracker.py', '--det-dir', 'dets_A0', '--tag', '_m1'])
    run([py, 'run_tracker.py', '--det-dir', 'dets_A1', '--gmc', '--oru', '--ocr', '--tag', '_m2'])
    run([py, 'run_tracker.py', '--det-dir', sel_dir, *fz['tracker_args'], '--tag', '_m3'])
    b = fz['botsort']
    run([py, 'run_bytetrack.py', '--cfg', b['cfg'], '--high', str(b['high']), '--buffer', str(b['buffer']),
         '--imgsz', str(size), '--weights', w, '--name', 'botsort_m4'])
    methods = {'M1': 'sort_yolo_m1', 'M2': 'sort_yolo_m2', 'M3': 'sort_yolo_m3', 'M4': 'botsort_m4'}
    if ex:
        run([py, 'run_tracker.py', '--det-dir', ex_dir, *fz['tracker_args'], '--tag', '_m3x'])
        methods['M3x'] = 'sort_yolo_m3x'

    # 3) 채점
    per = {m: [(s, c, r) for s in S for c, r in evaluate(d, s).items()] for m, d in methods.items()}
    summary, perseq_rows = {}, []
    for m, rows in per.items():
        sm = {}
        for c in ('Pedestrian', 'Car'):
            for k in ('clear', 'rain', 'night', 'all'):
                sm[f'{c}_{k}'] = pooled(rows, lambda s, cc, c=c, k=k: cc == c and (k == 'all' or s.split('_')[1] == k))
        cells = [sm[f'{c}_{k}']['IDF1'] for c, k in CELLS]
        cells = [v for v in cells if not math.isnan(v)]
        sm['macro_IDF1'] = sum(cells) / len(cells)
        towns = sorted({s.split('_')[2] for s in S if len(s.split('_')) > 2}, reverse=True)
        sm['macro_by_town'] = {}
        for t in towns:
            v = [pooled(rows, lambda s, cc, c=c, k=k, t=t: cc == c and s.split('_')[1] == k and s.endswith(t))['IDF1']
                 for c, k in CELLS]
            v = [x for x in v if not math.isnan(x)]
            sm['macro_by_town'][t] = sum(v) / len(v) if v else float('nan')
        summary[m] = sm
        for s, c, r in rows:
            perseq_rows.append([m, methods[m], s, s.split('_')[1], c, r['mota'], r['idf1'], int(r['num_switches']),
                                int(r['num_false_positives']), int(r['num_misses']), int(r['num_objects'])])

    # 4) 탐지 지표
    det = {d: det_metrics(d) for d in dict.fromkeys(['dets_A0', 'dets_A1', sel_dir] + ([ex_dir] if ex else []))}

    # 5) 목표
    a1, se = det['dets_A1'], det[sel_dir]
    goals = {}
    for k, target in fz['goals_vs_A1'].items():
        if k == 'macro_IDF1':
            x, y = summary['M2']['macro_IDF1'], summary['M3']['macro_IDF1']
        else:
            x, y = a1[k], se[k]
        goals[k] = {'A1': x, 'selected': y, 'diff': y - x, 'target': target,
                    'met': (y - x > target) if target == 0 else (y - x >= target)}
    goals_x = {}
    if ex:
        ae = det[ex_dir]
        for k, target in fz['goals_vs_A1'].items():
            x = summary['M2']['macro_IDF1'] if k == 'macro_IDF1' else a1[k]
            y = summary['M3x']['macro_IDF1'] if k == 'macro_IDF1' else ae[k]
            goals_x[k] = {'A1': x, 'selected': y, 'diff': y - x, 'target': target,
                          'met': (y - x > target) if target == 0 else (y - x >= target)}

    # 6) 부호 검정
    def seq_score(m, s):
        v = [r['idf1'] for ss, c, r in per[m] if ss == s and not math.isnan(r['idf1'])]
        return sum(v) / len(v) if v else float('nan')
    tests = {}
    pairs = [('M3', 'M2'), ('M3', 'M1'), ('M3', 'M4'), ('M2', 'M1')]
    if ex:
        pairs += [('M3x', 'M2'), ('M3x', 'M3')]
    for x, y in pairs:
        d = [seq_score(x, s) - seq_score(y, s) for s in S]
        d = [v for v in d if not math.isnan(v)]
        wins, losses = sum(v > 1e-9 for v in d), sum(v < -1e-9 for v in d)
        tests[f'{x} vs {y}'] = {'wins': wins, 'losses': losses, 'ties': len(d) - wins - losses,
                                'p': binom_two_sided(wins, wins + losses), 'diffs': d}

    report = {'scored_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'seconds': round(time.time() - t0),
              'seqs': S, 'frozen': fz, 'methods': methods, 'summary': summary, 'det': det, 'goals': goals,
              'goals_explore': goals_x, 'sign_tests': tests, 'changed_since_freeze': changed}
    with open(os.path.join(tp_paths.RES_ROOT, 'final_v2_perseq.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w_ = csv.writer(f)
        w_.writerow(['method', 'folder', 'seq', 'cond', 'class', 'MOTA', 'IDF1', 'IDSW', 'FP', 'FN', 'GT'])
        w_.writerows(perseq_rows)
    with open(os.path.join(tp_paths.RES_ROOT, 'final_v2_summary.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w_ = csv.writer(f)
        w_.writerow(['method', 'class', 'cond', 'MOTA', 'IDF1', 'IDSW', 'GT', 'IDSW_per_1kTP'])
        for m, sm in summary.items():
            for key, v in sm.items():
                if isinstance(v, dict) and 'MOTA' in v:
                    c, k = key.split('_')
                    w_.writerow([m, c, k, v['MOTA'], v['IDF1'], v['IDSW'], v['GT'], v['IDSW_per_1kTP']])
            w_.writerow([m, 'macro6', 'all', '', sm['macro_IDF1'], '', '', ''])
    with open(REPORT, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    show(report)
