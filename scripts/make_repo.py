# make_repo.py : 깃허브에 올릴 필수 파일만 새 폴더(C:/termproject_repo)에 모읍니다.
#   python make_repo.py                  스크립트·설정·작은 결과 표 (문서는 github_docs_jinnchoi.zip 으로 따로)
#   python make_repo.py --with-weights   최종 가중치 2개(각 약 6MB)도 weights/ 에 넣기
#   python make_repo.py --dry-run        복사하지 않고 목록과 크기만 보기
# C:/autonomous 는 그대로 두고 복사만 합니다. 데이터·영상·runs·제출용 문서는 복사하지 않습니다.
# 깃허브에 올리는 폴더는 C:/autonomous 밖의 C:/termproject_repo 하나뿐입니다.
import argparse, glob, os, shutil, subprocess, sys

ROOT = os.environ.get('MR_ROOT', 'C:/autonomous')
HERE = os.path.dirname(os.path.abspath(__file__))
MAX_MB = 25          # 이보다 큰 파일은 넣지 않음 (깃허브는 50MB부터 경고, 100MB부터 거부)

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='C:/termproject_repo')
ap.add_argument('--with-weights', action='store_true')
ap.add_argument('--dry-run', action='store_true')
a = ap.parse_args()

plan = []            # (원본, 저장할 상대 경로)

def add(src, rel):
    if os.path.isfile(src):
        plan.append((src, rel.replace('\\', '/')))

# 1) 스크립트와 설정: C:/autonomous 바로 아래의 .py, .yaml
for p in sorted(glob.glob(ROOT + '/*.py') + glob.glob(ROOT + '/*.yaml')):
    add(p, 'scripts/' + os.path.basename(p))
for p in glob.glob(ROOT + '/figs/*.png'):                 # make_video.py가 쓰는 그림
    add(p, 'scripts/figs/' + os.path.basename(p))

# 2) 작은 결과: 결과 폴더 바로 아래의 csv·json·png (하위 폴더의 추적 txt는 제외)
RES = [(ROOT + '/results', 'results/stage0-11'),
       (ROOT + '/upgrade_v2/results', 'results/tune_v2'),
       (ROOT + '/upgrade_v2/test/results', 'results/test_v2')]
for src_dir, rel in RES:
    for ext in ('csv', 'json', 'png'):
        for p in sorted(glob.glob(f'{src_dir}/*.{ext}')):
            add(p, f'{rel}/{os.path.basename(p)}')
add(ROOT + '/upgrade_v2/frozen.json', 'results/frozen.json')
for p in sorted(glob.glob(ROOT + '/runs/detect/*/results.csv')):      # 학습 곡선 표
    add(p, 'results/train/' + p.replace('\\', '/').split('/')[-2] + '_results.csv')
for p in sorted(glob.glob(ROOT + '/upgrade_v2/runs/*/results.csv')):
    add(p, 'results/train/' + p.replace('\\', '/').split('/')[-2] + '_results.csv')

# 3) 문서(docs/)는 복사하지 않습니다.
#    이름을 뺀 깃허브용 보고서·가이드(*_jinnchoi)와 그림은 github_docs_jinnchoi.zip 을
#    C:/termproject_repo 에 직접 풀어서 넣습니다. 제출용 파일(C:/autonomous/submission)은 올라가지 않습니다.
DOCS = ['docs/termproject_report_jinnchoi.pdf', 'docs/termproject_report_jinnchoi.md',
        'docs/termproject_guide_jinnchoi.md', 'docs/figs/fig_pipe.png',
        'docs/figs/fig_test.png', 'docs/figs/fig_frames.png']
OLD_DOCS = ['docs/termproject_report.pdf', 'docs/termproject_report.md', 'docs/termproject_guide.md']

# 4) 가중치 (선택)
if a.with_weights:
    add(ROOT + '/runs/detect/carla_y8n_e100/weights/best.pt', 'weights/A1_yolov8n_carla_best.pt')
    add(ROOT + '/upgrade_v2/runs/C1_i960_e30_b8_s0/weights/last.pt', 'weights/C1_yolov8n_carla_ft960.pt')

# 5) README, requirements, .gitignore
add(HERE + '/repo_files/README.md', 'README.md')
add(HERE + '/repo_files/requirements.txt', 'requirements.txt')
add(HERE + '/repo_files/gitignore.txt', '.gitignore')

# 같은 경로가 두 번이면 처음 것만, 너무 큰 파일은 제외
seen, final, skipped = set(), [], []
for src, rel in plan:
    if rel in seen:
        continue
    seen.add(rel)
    mb = os.path.getsize(src) / 1e6
    (skipped if mb > MAX_MB else final).append((src, rel, mb))

total = sum(mb for _, _, mb in final)
groups = {}
for _, rel, mb in final:
    k = rel.split('/')[0] if '/' in rel else '(맨 위)'
    groups.setdefault(k, [0, 0.0]); groups[k][0] += 1; groups[k][1] += mb
print(f'대상 폴더: {a.out}')
for k, (n, mb) in sorted(groups.items()):
    print(f'  {k:10s} {n:4d}개  {mb:7.2f} MB')
print(f'  합계       {len(final):4d}개  {total:7.2f} MB')
for src, rel, mb in skipped:
    print(f'  [제외: {mb:.0f}MB > {MAX_MB}MB] {src}')
need = ['README.md', 'results/frozen.json']
for n in need:
    if n not in seen:
        print(f'  [없음] {n}  (C:/autonomous 안의 위치를 확인하세요)')
for n in DOCS:                                   # 깃허브용 문서는 대상 폴더에 있어야 함
    if not os.path.isfile(os.path.join(a.out, n)):
        print(f'  [없음] {n}  (github_docs_jinnchoi.zip 을 {a.out} 에 풀어 주세요)')
for n in OLD_DOCS:                               # 예전 이름(제출용) 문서가 남아 있으면 알림
    if os.path.isfile(os.path.join(a.out, n)):
        print(f'  [주의] {n} 는 예전 이름의 제출용 문서입니다. 지우고 올리세요: del "{os.path.join(a.out, n)}"')

if a.dry_run:
    print('dry-run: 복사하지 않았습니다. (실제 실행 때는 requirements_snapshot.txt도 만듭니다)')
    raise SystemExit
for src, rel, _ in final:
    dst = os.path.join(a.out, rel)
    if rel == 'README.md' and os.path.isfile(dst) and 'user-attachments' in open(dst, encoding='utf-8').read():
        print('README.md: 깃허브에서 넣은 영상 주소가 있어 덮어쓰지 않았습니다.')
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
# 지금 PC에 실제로 깔린 패키지 버전을 그대로 기록(재현용). requirements.txt는 꼭 필요한 것만 적은 목록입니다.
try:
    frz = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, timeout=120).stdout
    with open(os.path.join(a.out, 'requirements_snapshot.txt'), 'w', encoding='utf-8') as f:
        f.write('# 이 프로젝트를 실행한 PC의 pip freeze 결과 (Python ' + sys.version.split()[0] + ')\n' + frz)
    print(f'requirements_snapshot.txt 저장: 패키지 {len(frz.splitlines())}개')
except Exception as e:
    print('pip freeze 실패(저장소 복사는 끝났습니다):', e)
print(f'복사 완료: {len(final)}개 → {a.out}')
