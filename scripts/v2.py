# v2.py : 새 데이터(12단계 이후)로 기존 스크립트를 실행합니다. 기존 스크립트를 복사하지 않고 데이터 위치만 바꿉니다.
#   python v2.py tune run_tracker.py --det-dir dets_B1_i960 --gmc --oru --ocr --tag _B1
#   python v2.py tune eval_mot.py --tune sort_yolo_B1
#   python v2.py test ...   (시험용: upgrade_v2/frozen.json 이 있어야 실행됨 = 설정을 고정한 뒤 한 번)
import os, subprocess, sys

if len(sys.argv) < 3 or sys.argv[1] not in ('tune', 'test'):
    sys.exit('사용법: python v2.py tune|test <스크립트.py> [인자...]')
mode = sys.argv[1]
if mode == 'test' and not os.path.exists('C:/autonomous/upgrade_v2/frozen.json'):
    sys.exit('frozen.json이 없습니다. 조정용에서 설정을 고르고 freeze_v2.py로 고정한 뒤에 시험용을 씁니다.')
env = dict(os.environ, TP_DATA='v2' if mode == 'tune' else 'v2test')
env.pop('TP_QUIET', None)
sys.exit(subprocess.call([sys.executable] + sys.argv[2:], env=env))
