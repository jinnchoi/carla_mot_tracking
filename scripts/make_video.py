# make_video.py : 교수님께 보낼 제출용 동영상(1920×1080, 약 3분 30초)을 만듭니다.
# CARLA와 GPU는 필요 없습니다. 17단계에서 한 번 채점한 시험용 영상의 저장된 추적 결과(txt)를 사진 위에 그립니다.
#   python make_video.py --name "홍길동 202500000"                 → termproject_demo.mp4 (약 3분 30초)
#   python make_video.py --length 2min --name "홍길동 202500000"   → termproject_demo_2min.mp4 (약 2분)
#   python make_video.py --length github                          → termproject_demo_github.mp4 (약 1분, 이름 없음, 10MB 이하)
#   python make_video.py --length all --name "홍길동 202500000"    (세 개 모두, C:/autonomous/submission 에 저장)
#   python make_video.py --length all --preview                   (영상마다 40프레임만 써서 빠르게 모양만 확인)
# 화면 구성: 제목 → 문제 → 처리 순서(그림 1) → 시험 영상 5개를 M1(시작점)·M3(선택한 방법)·M3x(참고 비교) 세 칸으로
#           → 정답과 비교한 장면(fig_frames.png, 있으면) → IDF1 그래프(0~1 축) → 결과 요약 → 결론
# 상자는 채점과 같게 보행자·승용차 중 높이 15px 이상만 그립니다(자차 보닛 상자는 채점에서 빠지므로 그리지 않음).
# 정한 용량(메일용 24MB, 깃허브용 9.5MB)이 넘으면 화질(crf)을 조금씩 낮춰 다시 저장합니다. 끝나면 장면 6개를 모은 *_sheet.png도 저장합니다.
# H.264로 다시 저장하려면 먼저 한 번: python -m pip install imageio-ffmpeg  (없으면 mp4v로 저장, 일부 플레이어에서 안 열릴 수 있음)
import argparse, csv, glob, os, subprocess, sys, time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEST = os.environ.get('MV_TEST', 'C:/autonomous/upgrade_v2/test')   # 보통은 바꾸지 않음
HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1920, 1080, 20                      # 20fps = CARLA 0.05초 간격, 실제 속도로 재생
PW, PH, PY = 630, 472, 230                      # 패널 크기와 위쪽 위치 (800×600을 줄임)
PX = (10, 645, 1280)                            # M1 · M3 · M3x
MIN_H = 15                                      # eval_mot.py와 같은 기준: 높이 15px 미만 상자는 그리지 않음
SUB = 'C:/autonomous/submission'
SEQS = [('seq21_clear_Town02', '맑음 · Town02', '960 추론과 개선 SORT로 보행자·승용차 모두 M1보다 높음'),
        ('seq22_rain_Town02', '비 · Town02', '비 오는 날의 작은 보행자: 이 과제의 주된 약점'),
        ('seq23_night_Town02', '밤 · Town02', '전조등에 비친 배경을 보행자로 잡는 오탐이 남음(M1·M3), 다시 학습한 C1은 줄어듦'),
        ('seq25_rain_Town01', '비 · Town01', '학습·조정에 쓰지 않은 맵(Town01)'),
        ('seq26_night_Town01', '밤 · Town01', '핵심 사례: 960 추론만 한 M3는 승용차를 놓치고, 960으로 다시 학습한 M3x는 되찾음')]
METHODS = [('sort_yolo_m1', 'M1 시작점', 'YOLOv8n 640 + 기본 SORT'),
           ('sort_yolo_m3', 'M3 선택한 방법', '960 추론 + 개선 SORT + 보행자 복구'),
           ('sort_yolo_m3x', 'M3x 참고 비교', '960 재학습(C1) + M3와 같은 추적')]
KEEP = {0: 'P', 2: 'C'}                          # 평가한 두 클래스(보행자, 승용차)만 그림
FONT_CANDIDATES = ['C:/Windows/Fonts/malgun.ttf', 'C:/Windows/Fonts/malgunbd.ttf',
                   '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc']


def font(size, bold=False):
    names = FONT_CANDIDATES[1:] if bold else FONT_CANDIDATES
    for n in names + FONT_CANDIDATES:
        if os.path.isfile(n):
            return ImageFont.truetype(n, size)
    sys.exit('한글 글꼴(C:/Windows/Fonts/malgun.ttf)을 찾지 못했습니다.')


def to_bgr(pil):
    return cv2.cvtColor(np.array(pil.convert('RGB')), cv2.COLOR_RGB2BGR)


def text_card(lines, bg=(24, 28, 36)):
    """lines: [(글자, 크기, 색, 굵게)] 를 가운데 정렬로 그린 한 장"""
    img = Image.new('RGB', (W, H), bg)
    d = ImageDraw.Draw(img)
    fs = [font(s, b) for _, s, _, b in lines]
    hs = [f.getbbox(t or ' ')[3] + 18 for (t, _, _, _), f in zip(lines, fs)]
    y = (H - sum(hs)) // 2
    for (t, s, c, b), f, h in zip(lines, fs, hs):
        w = d.textlength(t, font=f)
        d.text(((W - w) / 2, y), t, font=f, fill=c)
        y += h
    return to_bgr(img)


def figure_card(path, title):
    img = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f = font(44, True)
    d.text(((W - d.textlength(title, font=f)) / 2, 30), title, font=f, fill=(20, 20, 20))
    if isinstance(path, Image.Image) or os.path.isfile(path):
        fig = path if isinstance(path, Image.Image) else Image.open(path).convert('RGB')
        s = min((W - 80) / fig.width, (H - 150) / fig.height)
        fig = fig.resize((int(fig.width * s), int(fig.height * s)), Image.LANCZOS)
        img.paste(fig, ((W - fig.width) // 2, 110 + (H - 120 - fig.height) // 2))
    else:
        d.text((80, 450), f'그림 파일이 없습니다: {path}', font=font(32), fill=(200, 0, 0))
    return to_bgr(img)


def load_tracks(folder, seq):
    p = os.path.join(TEST, 'results', folder, f'{seq}.txt')
    if not os.path.isfile(p):
        sys.exit(f'결과 파일이 없습니다: {p}\n17단계(python v2.py test final_v2.py)를 먼저 끝냈는지 확인하세요.')
    tr = {}
    for line in open(p):
        q = line.strip().split(',')
        if len(q) < 8:
            continue
        cls = int(float(q[7]))
        if cls in KEEP and float(q[5]) >= MIN_H:
            tr.setdefault(int(float(q[0])), []).append((int(float(q[1])), *map(float, q[2:6]), cls))
    return tr


def load_perseq():
    p = os.path.join(TEST, 'results', 'final_v2_perseq.csv')
    out = {}
    if os.path.isfile(p):
        for r in csv.DictReader(open(p, encoding='utf-8-sig')):
            out[(r['folder'], r['seq'], r['class'])] = r
    return out


def color(tid):
    h = int((tid * 0.61803398875 % 1.0) * 179)
    c = cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(c[0]), int(c[1]), int(c[2])


def draw_panel(img, tracks):
    for tid, x, y, w, h, cls in tracks:
        c = color(tid)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), c, 2)
        lab = f'{KEEP[cls]}{tid}'
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        y0 = max(int(y) - th - 8, 0)
        cv2.rectangle(img, (int(x), y0), (int(x) + tw + 6, y0 + th + 8), c, -1)
        cv2.putText(img, lab, (int(x) + 3, y0 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def clip_hud(cond, note, scores):
    img = Image.new('RGB', (W, H), (18, 20, 26))
    d = ImageDraw.Draw(img)
    d.text((20, 18), f'시험용 영상 · {cond}', font=font(46, True), fill=(255, 255, 255))
    d.text((20, 86), note, font=font(30), fill=(255, 200, 90))
    leg = 'P 보행자 · C 승용차 · 숫자 = 트랙 ID · 높이 15px 이상만(채점 기준)'
    d.text((W - 20 - d.textlength(leg, font=font(24)), 30), leg, font=font(24), fill=(190, 190, 190))
    for x, (_, name, desc), sc in zip(PX, METHODS, scores):
        d.text((x, PY - 84), name, font=font(34, True), fill=(255, 255, 255))
        d.text((x, PY - 38), desc, font=font(24), fill=(200, 200, 200))
        for k, line in enumerate(sc):
            d.text((x, PY + PH + 14 + 42 * k), line, font=font(30), fill=(170, 220, 255))
    d.text((20, H - 110), 'M3는 미리 정한 규칙으로 고른 방법이고, M3x는 시험을 열기 전에 정해 둔 참고 비교입니다(선택을 바꾸지 않음).',
           font=font(26), fill=(210, 210, 210))
    d.text((20, H - 60), '설정을 고정한 뒤 한 번만 채점한 영상 · 점수는 정답(CARLA instance ID)과 비교한 이 영상 전체의 IDF1과 ID 바뀜',
           font=font(24), fill=(150, 150, 150))
    return to_bgr(img)


def score_text(perseq, folder, seq):
    lines = []
    for cls, name in (('Pedestrian', '보행자'), ('Car', '승용차')):
        r = perseq.get((folder, seq, cls))
        if r and r['GT'] not in ('', '0'):
            lines.append(f'{name} IDF1 {float(r["IDF1"]):.3f} · ID 바뀜 {r["IDSW"]}')
    return lines or ['(이 영상의 점수 파일 없음)']


def result_chart(perseq):
    """시험용 IDF1 그래프(0~1 축). 왼쪽 6칸 평균(macro), 오른쪽 Town01 밤 승용차. 수치는 보고서 표 4와 6절."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in FONT_CANDIDATES:
        if os.path.isfile(fp):
            font_manager.fontManager.addfont(fp)
            plt.rcParams['font.family'] = font_manager.FontProperties(fname=fp).get_name()
            break
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.2), dpi=110, gridspec_kw={'width_ratios': [5, 3]})
    names = ['M1\n시작점', 'M2\n960+개선 SORT', 'M3\n선택한 방법', 'M4\nBoT-SORT', 'M3x\n참고 비교']
    vals = [.563, .608, .620, .619, .699]
    cols = ['#9aa3ad', '#c9ced4', '#2f6fde', '#c9ced4', '#e07b20']
    b = axs[0].bar(names, vals, color=cols)
    axs[0].set_title('6칸(보행자·승용차 × 맑음·비·밤) IDF1 평균', fontsize=18)
    for r, v in zip(b, vals):
        axs[0].text(r.get_x() + r.get_width() / 2, v + .015, f'{v:.3f}', ha='center', fontsize=17)
    axs[0].text(2.5, .72, 'M3 .620 대 M4 .619 (차이 .001)', ha='center', fontsize=15, color='#333')
    n2 = ['M1', 'M3', 'M3x']
    v2 = [.889, .123, .902]                                   # 보고서 6절 값, 점수 파일이 있으면 그 값을 씀
    for k, m in enumerate(('sort_yolo_m1', 'sort_yolo_m3', 'sort_yolo_m3x')):
        r = perseq.get((m, 'seq26_night_Town01', 'Car'))
        if r and r.get('IDF1'):
            v2[k] = float(r['IDF1'])
    b2 = axs[1].bar(n2, v2, color=['#9aa3ad', '#2f6fde', '#e07b20'])
    axs[1].set_title('Town01 밤 · 승용차 IDF1', fontsize=18)
    for r, v in zip(b2, v2):
        axs[1].text(r.get_x() + r.get_width() / 2, v + .015, f'{v:.3f}', ha='center', fontsize=17)
    for ax in axs:
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, .2, .4, .6, .8, 1.0])
        ax.tick_params(labelsize=14)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.3)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.canvas.draw()
    im = Image.frombuffer('RGBA', fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert('RGB')
    plt.close(fig)
    return im


# 길이별 설정. 숫자는 화면마다 보여 줄 초(0이면 그 화면을 뺌), frames는 시험 영상마다 쓸 프레임 수.
PRESETS = {
    'full': dict(out='termproject_demo.mp4', frames=600, title=3.5, problem=7, pipe=7, clipcard=2,
                 ffig=9, chart=8, summary=9, concl=7, max_mb=24.0, name=True),             # 약 3분 30초, 메일 첨부
    '2min': dict(out='termproject_demo_2min.mp4', frames=280, title=3, problem=5, pipe=5, clipcard=1.5,
                 ffig=7, chart=7, summary=8, concl=6, max_mb=24.0, name=True),             # 약 2분, 메일 첨부
    'github': dict(out='termproject_demo_github.mp4', frames=180, title=3, problem=0, pipe=0, clipcard=0,
                   ffig=0, chart=6, summary=6, concl=0, max_mb=9.5, name=False),           # 약 1분, 이름 없음, 10MB 이하
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--length', default='full', choices=['full', '2min', 'github', 'all'],
                    help='full 약 3분 30초 · 2min 약 2분 · github 약 1분(이름 없음, 10MB 이하) · all 세 개 모두')
    ap.add_argument('--name', default='', help='제목 화면에 넣을 이름·학번 (github 영상에는 넣지 않음)')
    ap.add_argument('--frames', type=int, help='영상마다 쓸 프레임 수를 직접 정할 때 (최대 600)')
    ap.add_argument('--start', type=int, help='시작 프레임. 안 주면 영상 가운데 구간을 씀')
    ap.add_argument('--frames-fig', default=SUB + '/fig_frames.png', help='make_fig_frames.py가 만든 정답 비교 그림')
    ap.add_argument('--outdir', default=SUB)
    ap.add_argument('--preview', action='store_true')
    ap.add_argument('--crf', type=int, default=26, help='H.264 화질(작을수록 좋고 파일이 큼). 용량을 넘으면 자동으로 올림')
    a = ap.parse_args()
    for L in (['full', '2min', 'github'] if a.length == 'all' else [a.length]):
        make_one(a, PRESETS[L])


def make_one(a, P):
    frames = 40 if a.preview else (a.frames or P['frames'])
    name = a.name if P['name'] else ''
    out = os.path.join(a.outdir, P['out'])
    if a.preview:
        out = out[:-4] + '_preview.mp4'
    print(f'== {out} ==')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    raw = out[:-4] + '_mp4v.mp4'
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    if not vw.isOpened():
        sys.exit('동영상 파일을 만들 수 없습니다: ' + raw)
    sheet, n_written = [], 0

    def hold(img, sec, keep=False):
        nonlocal n_written
        if sec <= 0:
            return
        for _ in range(int(sec * FPS)):
            vw.write(img)
            n_written += 1
        if keep:
            sheet.append(img)

    t0 = time.time()
    sec = 0.6 if a.preview else 1.0
    hold(text_card([('CARLA 기반 보행자·차량 다중 객체 추적', 68, (255, 255, 255), True),
                    ('YOLOv8n 탐지 + 직접 구현한 SORT (카메라 움직임 보정 · OCR · 보행자 저신뢰도 복구)', 34, (200, 215, 235), False),
                    ('', 16, (0, 0, 0), False),
                    ('자율주행 AI 인식기술 · 기말고사 대체 프로젝트' if P['name'] else '자율주행 AI 인식기술 텀프로젝트',
                     34, (170, 170, 170), False),
                    (name, 38, (255, 210, 120), True)]), P['title'] * sec)
    hold(text_card([('문제', 50, (255, 210, 120), True),
                    ('CARLA에서 직접 찍은 영상으로, 비·밤의 작은 보행자와 차를 끊기지 않게 같은 ID로 추적한다', 34, (255, 255, 255), False),
                    ('어려운 점: 작은 보행자(정답의 71%가 높이 40px 미만), 비·밤의 낮은 대비, 자차와 함께 움직이는 카메라', 30, (200, 200, 200), False),
                    ('정답은 CARLA instance 카메라가 주는 물체 ID로 자동 생성 (높이 15px 이상 보행자·승용차)', 30, (200, 200, 200), False),
                    ('', 14, (0, 0, 0), False),
                    ('평가 방법', 50, (255, 210, 120), True),
                    ('설정은 조정용 영상 3개로만 고르고 고정(frozen.json)한 뒤, 새 시험용 영상을 한 번만 채점', 30, (200, 200, 200), False),
                    ('비교: M1 시작점 · M3 선택한 방법 · M3x 참고 비교(시험 전에 정함)', 30, (200, 200, 200), False)]),
         P['problem'] * sec)
    if P['pipe']:
        hold(figure_card(os.path.join(HERE, 'figs', 'fig_pipe.png'), '그림 1. 한 프레임의 처리 순서'), P['pipe'] * sec)

    perseq = load_perseq()
    for seq, cond, note in SEQS:
        imgs = sorted(glob.glob(os.path.join(TEST, 'seqs', seq, 'img', '*.jpg')))
        if not imgs:
            print(f'건너뜀: {seq} 사진 없음')
            continue
        trs = [load_tracks(m, seq) for m, _, _ in METHODS]
        hud = clip_hud(cond, note, [score_text(perseq, m, seq) for m, _, _ in METHODS])
        hold(text_card([(f'시험용 영상: {cond}', 60, (255, 255, 255), True),
                        (note, 34, (255, 200, 90), False)]), P['clipcard'] * sec)
        start = a.start or max(1, (len(imgs) - frames) // 2 + 1)    # 기본: 영상 가운데 구간
        end = min(len(imgs), start - 1 + frames)
        for i in range(start, end + 1):
            frame = cv2.imread(imgs[i - 1])
            canvas = hud.copy()
            for x, tr in zip(PX, trs):
                p = draw_panel(frame.copy(), tr.get(i, []))
                canvas[PY:PY + PH, x:x + PW] = cv2.resize(p, (PW, PH), interpolation=cv2.INTER_AREA)
            cv2.putText(canvas, f'frame {i}/{len(imgs)}', (W - 260, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (190, 190, 190), 2, cv2.LINE_AA)
            vw.write(canvas)
            n_written += 1
            if i == start + (end - start) // 2:
                sheet.append(canvas)
        print(f'{seq}: {start}~{end} 프레임 ({time.time() - t0:.0f}초)', flush=True)

    if not P['ffig']:
        pass
    elif os.path.isfile(a.frames_fig):
        hold(figure_card(a.frames_fig, '정답과 비교한 장면: 초록 맞음 · 빨강 오탐 · 노랑 놓친 정답'), P['ffig'] * sec, keep=True)
    else:
        print('정답 비교 그림이 없어 건너뜀:', a.frames_fig, '(먼저 python make_fig_frames.py)')
    hold(figure_card(result_chart(perseq), '시험용 IDF1 (한 번 채점, 0~1 축)'), P['chart'] * sec, keep=True)
    hold(text_card([('결과 요약 (시험용, 한 번 채점)', 54, (255, 210, 120), True),
                    ('6칸 IDF1 평균: 시작점 M1 .563 → 선택한 M3 .620 · BoT-SORT(M4) .619와 같은 수준', 36, (255, 255, 255), False),
                    ('보행자 복구(M2 → M3): 5개 영상 모두 상승, 보행자 MOTA .293 → .318, ID 바뀜 12.3 → 10.5 / 1,000 TP', 30, (220, 220, 220), False),
                    ('참고 비교 M3x(960 재학습 C1 + 같은 추적): .699, Town01 밤 승용차 .123 → .902로 회복', 30, (255, 200, 120), False),
                    ('속도: 저장 영상 기준(CARLA 끈 상태) 프레임당 23.3 ms, 43 fps → 카메라 20 fps보다 빠름', 30, (220, 220, 220), False),
                    ('BoT-SORT(M4)는 54 fps로 더 빠름', 26, (170, 170, 170), False)]),
         P['summary'] * sec)
    hold(text_card([('결론과 한계', 54, (255, 210, 120), True),
                    ('직접 구현한 SORT + 카메라 보정 + OCR + 보행자 복구로 BoT-SORT 수준의 추적', 32, (255, 255, 255), False),
                    ('추적기보다 탐지가 병목: 해상도에 맞춰 다시 학습한 탐지기(M3x)가 가장 큰 개선', 32, (255, 255, 255), False),
                    ('한계: 시험용 영상 5개(부호 검정 p = .062), 비 오는 날 작은 보행자, 밤 배경 오탐', 28, (190, 190, 190), False),
                    ('M3x는 작은 조정용 때문에 규칙상 선택되지 않았고, 참고 비교로만 보고함', 28, (190, 190, 190), False)]),
         P['concl'] * sec)
    vw.release()
    secs = n_written / FPS
    print(f'mp4v 저장: {raw} ({os.path.getsize(raw) / 1e6:.1f}MB, {secs:.0f}초)')

    final = out
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        crf = a.crf
        while True:
            subprocess.run([ff, '-y', '-loglevel', 'error', '-i', raw, '-c:v', 'libx264', '-preset', 'slow',
                            '-crf', str(crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', final], check=True)
            mb = os.path.getsize(final) / 1e6
            print(f'H.264 저장: {final} ({mb:.1f}MB, {secs:.0f}초, crf {crf})')
            if mb <= P['max_mb'] or crf >= 36:
                break
            crf += 2
            print(f"{P['max_mb']:.1f}MB가 넘어 crf {crf}로 다시 저장합니다.")
        os.remove(raw)
    except ImportError:
        os.replace(raw, final)
        print(f'imageio-ffmpeg가 없어 mp4v 그대로 저장: {final}')
        print('  메일 첨부용으로는 python -m pip install imageio-ffmpeg 후 다시 실행하길 권합니다.')

    # 확인용 장면 모음 (3×2)
    tiles = [cv2.resize(s, (960, 540), interpolation=cv2.INTER_AREA) for s in sheet[:6]]
    while len(tiles) < 6:
        tiles.append(np.zeros((540, 960, 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])])
    sp = final[:-4] + '_sheet.png'
    cv2.imwrite(sp, grid)
    print('장면 모음:', sp)
    if os.path.getsize(final) > P['max_mb'] * 1e6:
        print(f"주의: {P['max_mb']:.0f}MB가 넘습니다. --frames를 줄여 다시 만드세요.")


if __name__ == '__main__':
    main()
