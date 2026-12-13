# tp_paths.py : 영상·탐지·결과 폴더를 한곳에서 정합니다 (12단계부터).
# 보통은 지금까지 쓰던 폴더(C:/autonomous/seqs, results ...)를 그대로 씁니다. 기존 명령과 결과는 바뀌지 않습니다.
# v2.py로 실행하면 새 데이터를 씁니다:
#   python v2.py tune <스크립트> ...  → upgrade_v2 의 새 조정용 3개 (seq11~13)
#   python v2.py test <스크립트> ...  → upgrade_v2/test 의 새 시험용 6개 (seq21~26, 설정을 고정한 뒤에만)
import os

BASE = 'C:/autonomous'
MODE = os.environ.get('TP_DATA', '').strip().lower()

if MODE == '':
    SEQ_ROOT, RES_ROOT, DET_BASE, GMC_DIR = BASE + '/seqs', BASE + '/results', BASE, BASE + '/gmc'
elif MODE in ('v2', 'v2test'):
    _w = BASE + '/upgrade_v2' + ('/test' if MODE == 'v2test' else '')
    SEQ_ROOT, RES_ROOT, DET_BASE, GMC_DIR = _w + '/seqs', _w + '/results', _w + '/dets', _w + '/gmc'
    if not os.environ.get('TP_QUIET'):
        print(f'[데이터: {"새 시험용" if MODE == "v2test" else "새 조정용"}] 영상 {SEQ_ROOT}', flush=True)
        os.environ['TP_QUIET'] = '1'          # 하위 실행에서는 다시 출력하지 않음
else:
    raise SystemExit(f'TP_DATA 값이 이상합니다: {MODE!r} (v2 또는 v2test)')
