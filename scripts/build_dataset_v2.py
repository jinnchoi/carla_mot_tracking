# build_dataset_v2.py : 14단계. 학습용 클립 12개(정답 gt.txt)에서 YOLO 학습 사진을 골라 두 가지 데이터를 만듭니다.
#   targeted(표적): 10프레임 구간마다 1장. 구간의 절반은 무작위, 나머지 절반은 점수가 가장 높은 프레임
#       비: 3 × 작은 보행자(높이 15~40px) + 보행자(15px 이상)     밤: 2 × 승용차(15px 이상) + 작은 보행자
#   uniform(균등, C2 대조군): 같은 구간에서 무작위 1장 (사진 수 같음)
# 학습 라벨은 기존 사진과 같은 규칙(8종류, 5px 이상 모든 상자)이고, 높이 15px 기준은 점수 계산에만 씁니다.
# 기존 dataset/train은 복사하지 않고 그대로 같이 씁니다(data_targeted.yaml의 train 목록). val은 기존 Town02 600장.
#   python build_dataset_v2.py          → upgrade_v2/dataset_targeted, dataset_uniform, data_*.yaml, sampling_manifest.csv
#
# 14단계 보강(일 09:10): 위의 구간별 규칙(block)은 10프레임 안에서만 최고 점수를 고르는데, 이웃 프레임은 거의 같아서
#   targeted가 uniform보다 비 작은 보행자 +11%, 밤 승용차 +2%밖에 많지 않았습니다. 그래서 클립 전체에서 고르는 규칙을 추가합니다.
#   topk: 클립마다 같은 장수(90장) 중 비율 frac은 클립 전체 점수 순으로(서로 GAP프레임 이상 떨어지게), 나머지는 무작위.
#   python build_dataset_v2.py --rule topk --dry-run      비율 0.5 / 0.67 / 1.0 의 표만 출력(파일 안 만듦)
#   python build_dataset_v2.py --rule topk --frac 0.67    dataset_targeted만 새로 만듦(uniform은 그대로, C2와 같은 사진)
#   (먼저 기존 폴더 이름을 바꿔 둠: ren upgrade_v2\dataset_targeted dataset_targeted_block)
import argparse, collections, csv, os, random, shutil, sys

ROOT = 'C:/autonomous'
WORK = ROOT + '/upgrade_v2'
W, H = 800, 600
NAMES = ['Pedestrian', 'Rider', 'Car', 'Truck', 'Bus', 'Train', 'Motorcycle', 'Bicycle']
BLOCK = 10
GAP = 5          # topk에서 고른 프레임끼리 최소 간격(0.25초)


def load_gt(path):
    d = collections.defaultdict(list)
    for line in open(path):
        p = line.strip().split(',')
        if len(p) < 8:
            continue
        f, x, y, w, h, c = int(p[0]), *map(float, p[2:6]), int(float(p[7]))
        if 0 <= c < 8 and w > 0 and h > 0:
            d[f].append((c, x, y, w, h))
    return d


def counts(boxes):
    small = sum(c == 0 and 15 <= h < 40 for c, x, y, w, h in boxes)
    ped = sum(c == 0 and h >= 15 for c, x, y, w, h in boxes)
    car = sum(c == 2 and h >= 15 for c, x, y, w, h in boxes)
    return small, ped, car


def score(boxes, cond):
    small, ped, car = counts(boxes)
    return 3 * small + ped if cond == 'rain' else 2 * car + small


def choose(n_frames, gt, cond, rng):
    target, uniform = [], []
    for k, start in enumerate(range(1, n_frames + 1, BLOCK)):
        group = list(range(start, min(start + BLOCK, n_frames + 1)))
        u = rng.choice(group)
        best = max(group, key=lambda f: (score(gt.get(f, []), cond), rng.random()))
        uniform.append(u)
        target.append(best if k % 2 == 0 else u)     # 짝수 구간은 점수 최고, 홀수 구간은 무작위
    return target, uniform


def choose_topk(n_frames, gt, cond, rng, n_pick, frac):
    """클립 전체에서 점수 상위 프레임(서로 GAP 이상 떨어짐) n_pick*frac장 + 나머지는 무작위(역시 GAP 이상)."""
    frames = list(range(1, n_frames + 1))
    n_score = round(n_pick * frac)
    order = sorted(frames, key=lambda f: (-score(gt.get(f, []), cond), rng.random()))
    picked = []

    def far(f):
        return all(abs(f - p) >= GAP for p in picked)

    for f in order:
        if len(picked) >= n_score:
            break
        if far(f):
            picked.append(f)
    rest = frames[:]
    rng.shuffle(rest)
    for f in rest:
        if len(picked) >= n_pick:
            break
        if far(f):
            picked.append(f)
    for f in rest:                                   # 간격 조건으로 모자라면 남은 프레임으로 채움
        if len(picked) >= n_pick:
            break
        if f not in picked:
            picked.append(f)
    return sorted(picked)


def table(rows, modes):
    print(f"{'mode':<16}{'cond':<7}{'images':>7}{'boxes':>8}{'small_ped':>10}{'ped':>7}{'car':>7}{'empty':>7}")
    for mode in modes:
        for cond in ('rain', 'night'):
            s = [r for r in rows if r[0] == mode and r[2] == cond]
            print(f'{mode:<16}{cond:<7}{len(s):>7}{sum(r[4] for r in s):>8}{sum(r[5] for r in s):>10}'
                  f'{sum(r[6] for r in s):>7}{sum(r[7] for r in s):>7}{sum(r[4] == 0 for r in s):>7}')


def write(clip_dir, clip, f, boxes, out):
    stem = f'{clip}_{f:06d}'
    shutil.copy2(os.path.join(clip_dir, 'img', f'{f:06d}.jpg'), os.path.join(out, stem + '.jpg'))
    with open(os.path.join(out, stem + '.txt'), 'w') as fo:
        for c, x, y, w, h in boxes:
            fo.write(f'{c} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rule', choices=['block', 'topk'], default='block')
    ap.add_argument('--frac', type=float, default=0.5)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    clip_root = WORK + '/train_clips'
    clips = sorted(c for c in os.listdir(clip_root) if os.path.isdir(os.path.join(clip_root, c))
                   and not c.endswith('_incomplete'))
    if len(clips) != 12:
        print(f'주의: 학습용 클립이 {len(clips)}개입니다 (계획 12개)')
    loaded = []
    for j, clip in enumerate(clips):
        cond = clip.split('_')[1]
        cdir = os.path.join(clip_root, clip)
        n_frames = len([x for x in os.listdir(os.path.join(cdir, 'img')) if x.endswith('.jpg')])
        gt = load_gt(os.path.join(cdir, 'gt.txt'))
        target, uniform = choose(n_frames, gt, cond, random.Random(42 + j))   # uniform은 언제나 같은 사진
        loaded.append((j, clip, cond, cdir, n_frames, gt, target, uniform))

    def row(mode, clip, cond, f, gt):
        boxes = gt.get(f, [])
        return [mode, clip, cond, f, len(boxes), *counts(boxes)]

    if a.rule == 'topk' and a.dry_run:
        rows = []
        for j, clip, cond, cdir, n, gt, target, uniform in loaded:
            rows += [row('uniform', clip, cond, f, gt) for f in uniform]
            rows += [row('block(기존)', clip, cond, f, gt) for f in target]
            for fr in (0.5, 0.67, 1.0):
                sel = choose_topk(n, gt, cond, random.Random(1042 + j), len(uniform), fr)
                rows += [row(f'topk {fr}', clip, cond, f, gt) for f in sel]
        table(rows, ['uniform', 'block(기존)', 'topk 0.5', 'topk 0.67', 'topk 1.0'])
        print('파일은 만들지 않았습니다. 고른 비율로: python build_dataset_v2.py --rule topk --frac 0.67')
        sys.exit(0)

    modes = ('targeted',) if a.rule == 'topk' else ('targeted', 'uniform')
    for mode in modes:
        if os.path.exists(f'{WORK}/dataset_{mode}'):
            sys.exit(f'이미 있습니다: {WORK}/dataset_{mode} (덮어쓰지 않음. 다시 만들려면 이름을 바꿔 두세요)')
    if a.rule == 'topk' and not os.path.exists(f'{WORK}/dataset_uniform'):
        sys.exit('dataset_uniform이 없습니다. 먼저 python build_dataset_v2.py 로 기본 두 폴더를 만드세요')
    for mode in modes:
        os.makedirs(f'{WORK}/dataset_{mode}')
    rows = []
    for j, clip, cond, cdir, n, gt, target, uniform in loaded:
        if a.rule == 'topk':
            target = choose_topk(n, gt, cond, random.Random(1042 + j), len(uniform), a.frac)
        for mode, sel in (('targeted', target), ('uniform', uniform)):
            for f in sel:
                if mode in modes:
                    write(cdir, clip, f, gt.get(f, []), f'{WORK}/dataset_{mode}')
                rows.append(row(mode, clip, cond, f, gt))
    for mode in modes:
        with open(f'{WORK}/data_{mode}.yaml', 'w') as fo:
            fo.write(f'train:\n  - {ROOT}/dataset/train\n  - {WORK}/dataset_{mode}\nval: {ROOT}/dataset/val\n\n'
                     f'nc: 8\nnames: {NAMES}\n')
    man = f'{WORK}/sampling_manifest.csv' if a.rule == 'block' else f'{WORK}/sampling_manifest_topk{a.frac}.csv'
    with open(man, 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(['mode', 'clip', 'cond', 'frame', 'boxes', 'small_ped', 'ped', 'car'])
        w.writerows(rows)
    table(rows, ['targeted', 'uniform'])
    if a.rule == 'topk':
        print(f'규칙 topk, frac {a.frac}, GAP {GAP}. uniform 폴더는 건드리지 않았습니다(C2와 같은 사진).')
    print('판단: targeted의 비 small_ped, 밤 car가 uniform보다 분명히 많아야 표적 샘플링이 의미가 있습니다.')
    print('확인: python check_labels.py C:/autonomous/upgrade_v2/dataset_targeted  (30장 눈으로 확인)')
