# eval_mot.py : 결과 폴더들을 정답과 비교해 MOTA, IDF1, ID switch를 계산합니다(motmetrics).
#   python eval_mot.py bytetrack_yolo sort_yolo iou_yolo sort_gt iou_gt      (평가용 8개)
#   python eval_mot.py --tune sort_yolo_age10 sort_yolo_age30                (조정용 2개만)
#   python eval_mot.py --name maxage_eval sort_yolo_age10 sort_yolo           (결과 파일 이름을 따로 줌)
#   --name을 주지 않으면 mot_results.csv(--tune이면 mot_tune.csv)를 덮어씁니다.
import collections, csv, os, sys
import motmetrics as mm
import numpy as np

from tp_paths import SEQ_ROOT, RES_ROOT   # 12단계: python v2.py tune|test 로 새 데이터
CLASSES = {0: 'Pedestrian', 2: 'Car'}
MIN_H = 15            # 높이 15픽셀보다 작은 상자는 정답·결과 모두에서 뺌(너무 작아 판단 불가)


def iou_dist(g, h):
    """정답·결과 상자(x,y,w,h) 사이 거리 = 1 - IoU. IoU 0.5 미만은 짝 불가(nan).
    motmetrics의 iou_matrix는 NumPy 2에서 오류가 나서 직접 계산합니다."""
    if len(g) == 0 or len(h) == 0:
        return np.empty((len(g), len(h)))
    g, h = np.array(g, float), np.array(h, float)
    g[:, 2:] += g[:, :2]
    h[:, 2:] += h[:, :2]
    iw = np.clip(np.minimum(g[:, None, 2], h[None, :, 2]) - np.maximum(g[:, None, 0], h[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(g[:, None, 3], h[None, :, 3]) - np.maximum(g[:, None, 1], h[None, :, 1]), 0, None)
    inter = iw * ih
    area_g = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    area_h = (h[:, 2] - h[:, 0]) * (h[:, 3] - h[:, 1])
    iou = inter / (area_g[:, None] + area_h[None, :] - inter)
    d = 1 - iou
    d[iou < 0.5] = np.nan
    return d


def load(path):
    d = collections.defaultdict(lambda: collections.defaultdict(list))  # d[cls][frame] = [(id, x,y,w,h)]
    if not os.path.exists(path):
        return d
    for line in open(path):
        p = line.strip().split(',')
        f, tid, x, y, w, h, cls = int(p[0]), int(float(p[1])), *map(float, p[2:6]), int(float(p[7]))
        if cls in CLASSES and h >= MIN_H:
            d[cls][f].append((tid, x, y, w, h))
    return d


def evaluate(method, seq):
    gt = load(os.path.join(SEQ_ROOT, seq, 'gt.txt'))
    hyp = load(os.path.join(RES_ROOT, method, f'{seq}.txt'))
    n_frames = len(os.listdir(os.path.join(SEQ_ROOT, seq, 'img')))
    rows = {}
    for cls, name in CLASSES.items():
        acc = mm.MOTAccumulator(auto_id=True)
        for f in range(1, n_frames + 1):
            g, h = gt[cls].get(f, []), hyp[cls].get(f, [])
            dist = iou_dist([b[1:] for b in g], [b[1:] for b in h])
            acc.update([b[0] for b in g], [b[0] for b in h], dist)
        s = mm.metrics.create().compute(acc, metrics=['mota', 'idf1', 'num_switches',
                                                       'num_false_positives', 'num_misses', 'num_objects',
                                                       'idtp', 'idfp', 'idfn'])
        rows[name] = s.iloc[0].to_dict()
    return rows


if __name__ == '__main__':
    args = sys.argv[1:]
    out_name = None
    if '--name' in args:                      # 추가 실험은 이름을 따로 줘서 본 평가 CSV를 덮어쓰지 않음
        i = args.index('--name')
        out_name = args[i + 1]
        del args[i:i + 2]
    tune = '--tune' in args
    methods = [a for a in args if a != '--tune']
    # 평가 때는 조정용 시퀀스를 빼고, --tune일 때는 조정용만 씀 (설정을 고른 데이터로 점수를 매기지 않기 위해)
    seqs = sorted(s for s in os.listdir(SEQ_ROOT) if ('tune' in s) == tune)
    # 결과 파일이 없는 방법이 있으면 0점으로 채우지 않고 멈춥니다(앞 단계가 실패했다는 뜻).
    missing = [(m, s) for m in methods for s in seqs if not os.path.exists(os.path.join(RES_ROOT, m, f'{s}.txt'))]
    if missing:
        for m, s in missing:
            print(f'결과 파일 없음: results/{m}/{s}.txt')
        sys.exit('앞 단계(추적 실행)가 끝나지 않았습니다. 위 파일을 만든 뒤 다시 실행하세요. CSV는 쓰지 않았습니다.')
    out = []
    for m in methods:
        for seq in seqs:
            for name, r in evaluate(m, seq).items():
                cond = seq.split('_')[1]
                out.append([m, seq, cond, name, r['mota'], r['idf1'], int(r['num_switches']),
                            int(r['num_false_positives']), int(r['num_misses']), int(r['num_objects']),
                            int(r['idtp']), int(r['idfp']), int(r['idfn'])])
    csv_path = os.path.join(RES_ROOT, (out_name or ('mot_tune' if tune else 'mot_results')) + '.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'seq', 'condition', 'class', 'MOTA', 'IDF1', 'IDSW', 'FP', 'FN', 'GT',
                    'IDTP', 'IDFP', 'IDFN'])
        w.writerows(out)

    # 조건별 점수는 영상들의 프레임을 모두 합쳐서 계산합니다(CLEAR MOT의 표준 방식).
    # 영상별 MOTA를 그냥 평균하면, 정답이 몇십 개뿐인 영상 하나가 평균을 크게 흔들기 때문입니다.
    def pooled(sel):
        fp, fn, sw, gt = (sum(r[i] for r in sel) for i in (7, 8, 6, 9))
        idtp, idfp, idfn = (sum(r[i] for r in sel) for i in (10, 11, 12))
        mota = 1 - (fp + fn + sw) / gt if gt else float('nan')
        idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if idtp + idfp + idfn else float('nan')
        return mota, idf1, sw, gt

    conds = ('clear', 'rain', 'night', 'all')
    summary = []
    print(f"{'method':<16}{'class':<11}{'cond':<7}{'MOTA':>8}{'IDF1':>8}{'IDSW':>7}{'GT':>8}   seq MOTA range")
    for m in methods:
        for name in CLASSES.values():
            for cond in conds:
                sel = [r for r in out if r[0] == m and r[3] == name and (cond == 'all' or r[2] == cond)]
                if not sel:
                    continue
                mota, idf1, sw, gt = pooled(sel)
                lo, hi = min(r[4] for r in sel), max(r[4] for r in sel)
                summary.append([m, name, cond, round(mota, 3), round(idf1, 3), sw, gt])
                print(f"{m:<16}{name:<11}{cond:<7}{mota:>8.3f}{idf1:>8.3f}{sw:>7}{gt:>8}   {lo:.2f} ~ {hi:.2f}")
    sum_path = csv_path.replace('.csv', '_summary.csv')
    with open(sum_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'class', 'condition', 'MOTA', 'IDF1', 'IDSW', 'GT'])
        w.writerows(summary)
    print('CSV:', csv_path)
    print('CSV:', sum_path)
