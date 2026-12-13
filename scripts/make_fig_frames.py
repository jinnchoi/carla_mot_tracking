# make_fig_frames.py : 보고서 그림 2(실제 추적 화면 비교)를 만듭니다. CARLA·GPU 필요 없음.
#   python make_fig_frames.py                    장면을 자동으로 골라 C:/autonomous/submission/fig_frames.png 저장
#   python make_fig_frames.py --rain-frame 310 --night-frame 420   장면을 직접 지정
# 17단계에서 한 번 채점한 시험용 결과(M1·M3·M3x)를 정답(gt.txt)과 비교해 칠합니다.
#   초록 = 정답과 맞은 상자(IoU 0.5 이상), 빨강 = 오탐, 노랑 = 놓친 정답
# 장면 고르기: 비(seq22)는 보행자, 밤 Town01(seq26)은 승용차를 기준으로
#   방법 사이의 차이가 가장 잘 보이는 프레임(50~580)을 고릅니다. 같은 기준을 모든 프레임에 똑같이 적용합니다.
import argparse, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEST = os.environ.get('MV_TEST', 'C:/autonomous/upgrade_v2/test')
METHODS = [('sort_yolo_m1', 'M1 시작점 (640 + 기본 SORT)'),
           ('sort_yolo_m3', 'M3 선택한 방법 (960 + 개선 SORT + 복구)'),
           ('sort_yolo_m3x', 'M3x 참고 비교 (C1 + M3 추적)')]
ROWS = [('seq22_rain_Town02', 0, '비 · Town02 · 보행자', 'rain'),
        ('seq26_night_Town01', 2, '밤 · Town01 · 승용차', 'night')]
KEEP = (0, 2)
MIN_H = 15
CROP = (0, 110, 800, 530)          # 하늘과 자차 보닛을 잘라 물체가 크게 보이게 함
FONTS = ['C:/Windows/Fonts/malgun.ttf', '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc']
FONTS_B = ['C:/Windows/Fonts/malgunbd.ttf'] + FONTS


def font(size, bold=False):
    for n in (FONTS_B if bold else FONTS):
        if os.path.isfile(n):
            return ImageFont.truetype(n, size)
    sys.exit('한글 글꼴(C:/Windows/Fonts/malgun.ttf)을 찾지 못했습니다.')


def load(path):
    if not os.path.isfile(path):
        sys.exit(f'파일이 없습니다: {path}')
    d = {}
    for line in open(path):
        q = line.strip().split(',')
        if len(q) < 8:
            continue
        cls, h = int(float(q[7])), float(q[5])
        if cls in KEEP and h >= MIN_H:
            d.setdefault(int(float(q[0])), []).append((int(float(q[1])), *map(float, q[2:6]), cls))
    return d


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def match(gts, hyps):
    """같은 클래스끼리 IoU 0.5 이상으로 짝지음(eval_mot.py처럼 헝가리안). (맞은 결과 index, 놓친 정답 index)"""
    hit, used = set(), set()
    for c in KEEP:
        gi = [i for i, g in enumerate(gts) if g[5] == c]
        hj = [j for j, h in enumerate(hyps) if h[5] == c]
        if not gi or not hj:
            continue
        cost = np.array([[1 - iou(gts[i][1:5], hyps[j][1:5]) for j in hj] for i in gi])
        cost[cost > 0.5] = 1e6
        try:
            from scipy.optimize import linear_sum_assignment
            rows, cols = linear_sum_assignment(cost)
            pairs = zip(rows, cols)
        except ImportError:                       # scipy가 없으면 IoU 큰 것부터
            pairs, ur, uc = [], set(), set()
            for v, r, k in sorted((cost[r, k], r, k) for r in range(len(gi)) for k in range(len(hj))):
                if r not in ur and k not in uc:
                    pairs.append((r, k)); ur.add(r); uc.add(k)
        for r, k in pairs:
            if cost[r, k] <= 0.5:
                used.add(gi[r]); hit.add(hj[k])
    return hit, [i for i in range(len(gts)) if i not in used]


def tp_count(gt, res, f, cls):
    g = [b for b in gt.get(f, []) if b[5] == cls]
    h = [b for b in res.get(f, []) if b[5] == cls]
    return len(match(g, h)[0]), len(g)


def miss_heights(gt, res, f, cls):
    """M3가 놓치고 M1·M3x는 맞힌 정답 상자의 높이 합(큰 차가 잘 보이는 장면일수록 큼)."""
    g = [b for b in gt.get(f, []) if b[5] == cls]
    m = []
    for r in res:
        h = [b for b in r.get(f, []) if b[5] == cls]
        hit, miss = match(g, h)
        m.append(set(miss))
    return sum(g[i][4] for i in range(len(g)) if i in m[1] and i not in m[0] and i not in m[2])


def score(gt, res, cls, kind, f):
    t1, n = tp_count(gt, res[0], f, cls)
    t3, _ = tp_count(gt, res[1], f, cls)
    tx, _ = tp_count(gt, res[2], f, cls)
    if n < 1:
        return None, (t1, t3, tx, n)
    if kind == 'rain':      # M1 < M3 < M3x 순서가 잘 보이는 장면
        s = (2 * (t3 - t1) + (tx - t3), n)
    else:                   # M3만 놓친 승용차가 크게(잘 보이게) 나오고, 그런 차가 많은 장면
        s = (miss_heights(gt, res, f, cls), tx - t3, n)
    return s, (t1, t3, tx, n)


def candidates(gt, res, cls, kind, k=6, gap=30):
    frames = [f for f in sorted(gt) if 50 <= f <= 580] or sorted(gt)
    sc = []
    for f in frames:
        s, c = score(gt, res, cls, kind, f)
        if s is not None:
            sc.append((s, f, c))
    sc.sort(reverse=True)
    out = []
    for s, f, c in sc:                            # 비슷한 장면이 겹치지 않게 30프레임 이상 띄움
        if all(abs(f - o[0]) >= gap for o in out):
            out.append((f, s, c))
        if len(out) == k:
            break
    return out


def pick(gt, res, cls, kind):
    c = candidates(gt, res, cls, kind, k=1)
    return c[0][0] if c else None


def panel(img, gt_f, res_f, w, zoom=0, zcls=None):
    im = img.copy()
    d = ImageDraw.Draw(im)
    hit, miss = match(gt_f, res_f)
    lw = 3
    for i in miss:
        _, x, y, bw, bh, _ = gt_f[i]
        d.rectangle([x, y, x + bw, y + bh], outline=(255, 215, 0), width=lw)
    for j, (tid, x, y, bw, bh, cls) in enumerate(res_f):
        c = (40, 220, 60) if j in hit else (235, 40, 40)
        d.rectangle([x, y, x + bw, y + bh], outline=c, width=lw)
        lab = ('P' if cls == 0 else 'C') + str(tid)
        f = font(15, True)
        tw = d.textlength(lab, font=f)
        d.rectangle([x, y - 19, x + tw + 6, y - 1], fill=c)
        d.text((x + 3, y - 19), lab, font=f, fill=(0, 0, 0))
    ins = None
    zg = [b for b in gt_f if zcls is None or b[5] == zcls]
    if zoom and zg:                                # 정답 상자 주변을 확대해 오른쪽 아래에 붙임
        x1 = min(b[1] for b in zg) - 40; y1 = min(b[2] for b in zg) - 40
        x2 = max(b[1] + b[3] for b in zg) + 40; y2 = max(b[2] + b[4] for b in zg) + 40
        x1, y1 = max(0, x1), max(CROP[1], y1)
        x2, y2 = min(CROP[2], x2), min(CROP[3], y2)
        ins = im.crop((int(x1), int(y1), int(x2), int(y2)))
        d.rectangle([x1, y1, x2, y2], outline=(255, 255, 255), width=2)
    im = im.crop(CROP)
    if ins is not None:
        iw = int(im.width * 0.36)
        ih = int(iw * ins.height / ins.width)
        if ih > im.height * 0.55:
            ih = int(im.height * 0.55); iw = int(ih * ins.width / ins.height)
        ins = ins.resize((iw, ih), Image.LANCZOS)
        px, py = im.width - iw - 10, im.height - ih - 10
        ImageDraw.Draw(im).rectangle([px - 3, py - 3, px + iw + 2, py + ih + 2], fill=(255, 255, 255))
        im.paste(ins, (px, py))
        f = font(22, True)
        dd = ImageDraw.Draw(im)
        dd.rectangle([px, py, px + dd.textlength('확대', font=f) + 10, py + 28], fill=(255, 255, 255))
        dd.text((px + 5, py + 2), f'확대', font=f, fill=(0, 0, 0))
    return im.resize((w, int(w * im.height / im.width)), Image.LANCZOS), len(hit), len(res_f) - len(hit), len(miss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rain-frame', type=int)
    ap.add_argument('--night-frame', type=int)
    ap.add_argument('--out', default='C:/autonomous/submission/fig_frames.png')
    ap.add_argument('--no-zoom', action='store_true', help='밤 줄의 확대 그림을 넣지 않음')
    ap.add_argument('--candidates', action='store_true',
                    help='행마다 후보 장면 6개를 모은 그림(fig_candidates_rain/night.png)만 만들고 끝냄')
    a = ap.parse_args()
    if a.candidates:
        return make_candidates(a)

    PW, GAP, LEFT, TOP, CAP = 760, 12, 46, 46, 34
    ph = int(PW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0]))
    W = LEFT + 3 * PW + 2 * GAP
    H = TOP + 2 * (ph + CAP) + GAP + 40
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for k, (_, title) in enumerate(METHODS):
        x = LEFT + k * (PW + GAP)
        d.text((x + (PW - d.textlength(title, font=font(26, True))) / 2, 8), title, font=font(26, True), fill=(0, 0, 0))

    for r, (seq, cls, label, kind) in enumerate(ROWS):
        gt = load(os.path.join(TEST, 'seqs', seq, 'gt.txt'))
        res = [load(os.path.join(TEST, 'results', m, f'{seq}.txt')) for m, _ in METHODS]
        f = getattr(a, f'{kind}_frame') or pick(gt, res, cls, kind)
        if f is None:
            sys.exit(f'{seq}: 고를 프레임이 없습니다. --{kind}-frame 으로 직접 지정해 주세요.')
        img = Image.open(os.path.join(TEST, 'seqs', seq, 'img', f'{f:06d}.jpg')).convert('RGB')
        y = TOP + r * (ph + CAP + GAP)
        # 왼쪽 세로 글씨(행 이름)
        tag = Image.new('RGB', (ph, LEFT - 6), (255, 255, 255))
        td = ImageDraw.Draw(tag)
        t = f'{label} · frame {f}'
        td.text(((ph - td.textlength(t, font=font(22, True))) / 2, 6), t, font=font(22, True), fill=(0, 0, 0))
        canvas.paste(tag.rotate(90, expand=True), (0, y))
        line = []
        for k, (m, _) in enumerate(METHODS):
            z = 1 if (kind == 'night' and not a.no_zoom) else 0
            pim, tp, fp, fn = panel(img, gt.get(f, []), res[k].get(f, []), PW, z, cls)
            x = LEFT + k * (PW + GAP)
            canvas.paste(pim, (x, y))
            name = '보행자' if cls == 0 else '승용차'
            s = f'이 프레임 전체: 맞음 {tp} · 오탐 {fp} · 놓침 {fn}'
            d.text((x + (PW - d.textlength(s, font=font(22))) / 2, y + ph + 4), s, font=font(22), fill=(40, 40, 40))
            line.append(f'{m}: TP {tp} FP {fp} FN {fn}')
        print(f'{seq} frame {f}: ' + ' | '.join(line))
    # 맨 아래 색 설명
    x, y = LEFT, H - 34
    for c, t in [((40, 220, 60), '맞은 상자(IoU 0.5 이상)'), ((235, 40, 40), '오탐'), ((255, 215, 0), '놓친 정답')]:
        d.rectangle([x, y + 4, x + 26, y + 26], outline=c, width=5)
        d.text((x + 36, y), t, font=font(22), fill=(0, 0, 0))
        x += 60 + d.textlength(t, font=font(22))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    canvas.save(a.out)
    print('저장:', a.out, canvas.size)


def make_candidates(a):
    """후보 장면을 M1·M3·M3x 세 칸씩 6줄로 모아 저장. 번호를 보고 --rain-frame/--night-frame 으로 고름."""
    PW = 420
    ph = int(PW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0]))
    for seq, cls, label, kind in ROWS:
        gt = load(os.path.join(TEST, 'seqs', seq, 'gt.txt'))
        res = [load(os.path.join(TEST, 'results', m, f'{seq}.txt')) for m, _ in METHODS]
        cand = candidates(gt, res, cls, kind)
        if not cand:
            print(f'{seq}: 후보가 없습니다.'); continue
        HEAD = 34
        W, H = 3 * PW + 4 * 8, len(cand) * (ph + HEAD + 8) + 8
        cv = Image.new('RGB', (W, H), (255, 255, 255))
        d = ImageDraw.Draw(cv)
        print(f'== {label} 후보 ({seq}) ==')
        for r, (f, s, (t1, t3, tx, n)) in enumerate(cand):
            img = Image.open(os.path.join(TEST, 'seqs', seq, 'img', f'{f:06d}.jpg')).convert('RGB')
            y = 8 + r * (ph + HEAD + 8)
            t = f'{r + 1}) frame {f}   정답 {n}개 중 맞음: M1 {t1} · M3 {t3} · M3x {tx}   (왼쪽부터 M1·M3·M3x)'
            d.text((8, y + 4), t, font=font(22, True), fill=(0, 0, 0))
            print('  ' + t)
            for k, (m, _) in enumerate(METHODS):
                pim = panel(img, gt.get(f, []), res[k].get(f, []), PW)[0]
                cv.paste(pim, (8 + k * (PW + 8), y + HEAD))
        out = os.path.join(os.path.dirname(a.out), f'fig_candidates_{kind}.png')
        cv.save(out)
        print('저장:', out, cv.size)
    print(f'마음에 드는 번호를 골라 python make_fig_frames.py --rain-frame N --night-frame N 으로 다시 만듭니다.')


if __name__ == '__main__':
    main()
