# tune_options.py : 내 SORT에 넣은 선택 기능 4개(카메라 보정, 크기 비례 잡음, ORU, OCR)를 켜고 끈 조합을 돌리고 평가합니다 (10-7).
#   python tune_options.py                      조정용 2개에서 16조합 모두 (켜고 끄기 2^4) → results/opt_tune.csv
#   python tune_options.py --eval gmc-oru-ocr   평가용에서 기준(base)과 고른 조합 → results/opt_eval.csv
#   python tune_options.py --eval gmc-oru-ocr,gmc-ocr,gmc   쉼표로 여러 조합 (절제 표용, 고르는 데는 쓰지 않음)
# 탐지는 10-3에서 고른 960 입력 캐시(dets_i960), 추적 설정은 det-thr 0.3, max-age 30 그대로입니다.
import collections, csv, itertools, os, subprocess, sys

from tp_paths import RES_ROOT   # 12단계: python v2.py tune|test 로 새 데이터

OPTS = [('gmc', ['--gmc']), ('scaled', ['--noise', 'scaled']), ('oru', ['--oru']), ('ocr', ['--ocr'])]


def name_of(on):
    return '-'.join(n for (n, _), o in zip(OPTS, on) if o) or 'base'


def run(on, seqs):
    flags = [f for (_, fl), o in zip(OPTS, on) if o for f in fl]
    tag = '_i960_' + name_of(on)
    cmd = [sys.executable, 'run_tracker.py', '--det-dir', 'dets_i960', '--tag', tag] + flags
    if seqs:
        cmd += ['--seqs', seqs]
    print('>>', ' '.join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)
    return 'sort_yolo' + tag


def summary(csv_name, folders, pick=True):
    """방법마다 모든 영상을 합친 보행자·승용차 MOTA/IDF1과 고르는 기준(두 IDF1의 평균)을 한 줄씩 보여 줌"""
    acc = collections.defaultdict(lambda: [0] * 7)       # fp fn sw gt idtp idfp idfn
    for r in csv.DictReader(open(os.path.join(RES_ROOT, csv_name + '.csv'))):
        a = acc[(r['method'], r['class'])]
        for i, k in enumerate(['FP', 'FN', 'IDSW', 'GT', 'IDTP', 'IDFP', 'IDFN']):
            a[i] += int(r[k])
    def score(m, c):
        fp, fn, sw, gt, tp, ifp, ifn = acc[(m, c)]
        return 1 - (fp + fn + sw) / gt, 2 * tp / (2 * tp + ifp + ifn), sw
    print()
    print(f"{'option':<22}{'Ped MOTA':>9}{'Ped IDF1':>9}{'Ped SW':>7}{'Car MOTA':>9}{'Car IDF1':>9}{'Car SW':>7}{'IDF1 mean':>10}")
    rows = []
    for m in folders:
        p, c = score(m, 'Pedestrian'), score(m, 'Car')
        rows.append((m.replace('sort_yolo_i960_', ''), p, c, (p[1] + c[1]) / 2))
    for n, p, c, mean in rows:
        print(f"{n:<22}{p[0]:>9.3f}{p[1]:>9.3f}{p[2]:>7d}{c[0]:>9.3f}{c[1]:>9.3f}{c[2]:>7d}{mean:>10.3f}")
    if not pick:
        return                                    # 평가용은 고르는 데 쓰지 않으므로 최고 조합을 표시하지 않음
    best = max(rows, key=lambda r: (round(r[3], 3), r[1][0] + r[2][0]))
    print(f"IDF1 평균이 가장 높은 조합: {best[0]} ({best[3]:.3f})")


if __name__ == '__main__':
    if '--eval' in sys.argv:
        # 쉼표로 여러 조합을 줄 수 있음 (보고서 절제 표용). 예: --eval gmc-oru-ocr,gmc-ocr,gmc,oru,ocr
        combos = [(False,) * 4]
        for name in sys.argv[sys.argv.index('--eval') + 1].split(','):
            parts = name.split('-')
            bad = [x for x in parts if x not in [n for n, _ in OPTS]]
            if bad:
                sys.exit(f'모르는 기능 이름: {bad} (gmc, scaled, oru, ocr 중에서 -로 이어 씀)')
            on = tuple(n in parts for n, _ in OPTS)
            if on not in combos:
                combos.append(on)
        folders = [run(on, '') for on in combos]
        subprocess.run([sys.executable, 'eval_mot.py', '--name', 'opt_eval'] + folders, check=True)
        summary('opt_eval', folders, pick=False)
    else:
        combos = list(itertools.product([False, True], repeat=4))
        combos.sort(key=sum)                      # 기준 → 하나씩 → 둘씩 … 순서
        folders = [run(on, 'tune') for on in combos]
        subprocess.run([sys.executable, 'eval_mot.py', '--tune', '--name', 'opt_tune'] + folders, check=True)
        summary('opt_tune', folders)
