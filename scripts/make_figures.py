# make_figures.py : 지금까지 나온 CSV로 보고서 그림을 한 번에 만듭니다(results/figs/*.png).
#   python make_figures.py
# 있는 CSV만 그리고, 없는 것은 건너뛴다고 알려 줍니다. 글자는 영어로 둡니다(한글 글꼴이 깨지지 않게).
import csv, os, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RES_ROOT = 'C:/autonomous/results'
OUT = os.path.join(RES_ROOT, 'figs')
CLASSES = ['Pedestrian', 'Car']
CONDS = ['clear', 'rain', 'night', 'all']


def read(name):
    path = os.path.join(RES_ROOT, name)
    if not os.path.exists(path):
        print('건너뜀 (파일 없음):', name)
        return None
    return list(csv.DictReader(open(path, encoding='utf-8')))


def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print('saved', path)


def bars_by_condition(rows, metric, name, title):
    """방법별 막대를 조건(clear/rain/night/all)마다 나란히 그림. 클래스마다 한 칸."""
    methods = list(dict.fromkeys(r['method'] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    width = 0.8 / len(methods)
    lo = 0.0  # 음수 MOTA가 있으면 축 아래쪽을 넓히려고 가장 작은 값을 기억함
    for ax, cls in zip(axes, CLASSES):
        for k, m in enumerate(methods):
            vals = []
            for cond in CONDS:
                v = [float(r[metric]) for r in rows if r['method'] == m and r['class'] == cls and r['condition'] == cond]
                vals.append(v[0] if v else np.nan)
            x = np.arange(len(CONDS)) + (k - (len(methods) - 1) / 2) * width
            ax.bar(x, vals, width, label=m)
            if not np.all(np.isnan(vals)):
                lo = min(lo, float(np.nanmin(vals)))
        ax.set_xticks(np.arange(len(CONDS)))
        ax.set_xticklabels(CONDS)
        ax.set_title(cls)
        ax.axhline(0, color='black', linewidth=0.6)
        ax.grid(axis='y', alpha=0.3)
    # 두 칸이 y축을 같이 쓰므로, 모든 막대를 그린 뒤에 한 번만 범위를 정함
    axes[0].set_ylim(lo - 0.05 if lo < 0 else 0, 1)
    axes[0].set_ylabel(metric)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, labels, loc='lower center', ncol=len(methods), fontsize=8, frameon=False)
    save(fig, name, tight=False)


def tuning_lines(rows, name):
    """sort_yolo_dXX_aYY 이름에서 det-thr와 max-age를 읽어 IDF1을 선으로 그림(조정용 2개)."""
    pts = {}
    for r in rows:
        m = re.search(r'_d(\d+)_a(\d+)$', r['method'])
        if m and r['condition'] == 'all':
            pts.setdefault((r['class'], int(m.group(1)) / 100), []).append((int(m.group(2)), float(r['IDF1'])))
    if not pts:
        print('건너뜀: mot_tune_summary.csv에 _dXX_aYY 이름이 없음')
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, cls in zip(axes, CLASSES):
        for (c, d), xy in sorted(pts.items()):
            if c == cls:
                xy.sort()
                ax.plot([a for a, _ in xy], [v for _, v in xy], marker='o', label=f'det-thr {d:.1f}')
        ax.set_title(cls)
        ax.set_xlabel('max-age (frames)')
        ax.set_ylabel('IDF1 (tuning seqs)')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle('SORT tuning on seq01/seq05')
    save(fig, name)


def maxage_eval(rows, name):
    """평가용 8개에서 max-age 10·30·60의 IDF1과 IDSW."""
    age = {'sort_yolo_age10': 10, 'sort_yolo': 30, 'sort_yolo_age60': 60}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for cls in CLASSES:
        xy = sorted((age[r['method']], float(r['IDF1']), int(r['IDSW'])) for r in rows
                    if r['method'] in age and r['class'] == cls and r['condition'] == 'all')
        axes[0].plot([a for a, _, _ in xy], [v for _, v, _ in xy], marker='o', label=cls)
        axes[1].plot([a for a, _, _ in xy], [s for _, _, s in xy], marker='o', label=cls)
    for ax, lab in zip(axes, ['IDF1', 'ID switches']):
        ax.set_xlabel('max-age (frames)')
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle('max-age on evaluation seqs (SORT, YOLOv8n input)')
    save(fig, name)


def det_recall(rows, name):
    """조건별 재현율(왼쪽)과 상자 크기별 재현율(오른쪽)."""
    dets = list(dict.fromkeys(r['dets'] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    groups = [(d, c) for d in dets for c in CLASSES]
    width = 0.8 / len(groups)
    for k, (d, c) in enumerate(groups):
        sel = {r['cond']: r for r in rows if r['dets'] == d and r['class'] == c}
        x = np.arange(4) + (k - (len(groups) - 1) / 2) * width
        axes[0].bar(x, [float(sel[cd]['recall_all'] or 'nan') for cd in CONDS], width, label=f'{c} ({d})')
        axes[1].bar(np.arange(3) + (k - (len(groups) - 1) / 2) * width,
                    [float(sel['all'][f'recall_{s}'] or 'nan') for s in ('small', 'mid', 'large')], width,
                    label=f'{c} ({d})')
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(CONDS)
    axes[0].set_title('Detection recall by condition')
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(['small\n(15-40px)', 'mid\n(40-100px)', 'large\n(100px+)'])
    axes[1].set_title('Detection recall by box height (all conditions)')
    for ax in axes:
        ax.set_ylim(0, 1)
        ax.set_ylabel('recall (conf>=0.3, IoU>=0.5)')
        ax.grid(axis='y', alpha=0.3)
    axes[1].legend(fontsize=8)
    save(fig, name)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    rows = read('mot_results_summary.csv')
    if rows:
        bars_by_condition(rows, 'MOTA', 'fig1_mota_by_condition.png', 'MOTA by condition (evaluation seqs)')
        bars_by_condition(rows, 'IDF1', 'fig2_idf1_by_condition.png', 'IDF1 by condition (evaluation seqs)')
    rows = read('mot_tune_summary.csv')
    if rows:
        tuning_lines(rows, 'fig3_tuning.png')
    rows = read('maxage_eval_summary.csv')
    if rows:
        maxage_eval(rows, 'fig4_maxage_eval.png')
    rows = read('detector_track_summary.csv')
    if rows:
        bars_by_condition(rows, 'MOTA', 'fig5_detector_track.png', 'SORT with YOLOv8n vs YOLO26n detections')
    rows = read('det_recall.csv')
    if rows:
        det_recall(rows, 'fig6_det_recall.png')
