# demo_track.py : 추적 결과를 사진 위에 그려 mp4 동영상으로 만듭니다(보고서 첨부용).
#   python demo_track.py sort_yolo seq08_night
#   python demo_track.py sort_yolo seq04_clear 0,2   (보행자·승용차만 그림, 파일 이름 끝에 _c02)
import collections, glob, os, sys
import cv2

SEQ_ROOT = 'C:/autonomous/seqs'
RES_ROOT = 'C:/autonomous/results'
method = sys.argv[1] if len(sys.argv) > 1 else 'sort_yolo'
seq = sys.argv[2] if len(sys.argv) > 2 else 'seq02_clear'
# 그릴 클래스(쉼표로). 비우면 결과 파일에 있는 것을 모두 그림. BoT-SORT·ByteTrack 결과는 원래 0과 2만 있음
keep = {int(c) for c in sys.argv[3].split(',')} if len(sys.argv) > 3 else None
NAMES = ['Pedestrian', 'Rider', 'Car', 'Truck', 'Bus', 'Train', 'Motorcycle', 'Bicycle']

tracks = collections.defaultdict(list)
for line in open(os.path.join(RES_ROOT, method, f'{seq}.txt')):
    p = line.strip().split(',')
    cls = int(float(p[7]))
    if keep is None or cls in keep:
        tracks[int(p[0])].append((int(float(p[1])), *map(float, p[2:6]), cls))

frames = sorted(glob.glob(os.path.join(SEQ_ROOT, seq, 'img', '*.jpg')))
suffix = '_c' + ''.join(str(c) for c in sorted(keep)) if keep else ''
out_path = os.path.join(RES_ROOT, f'demo_{method}_{seq}{suffix}.mp4')
writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), 20, (800, 600))  # 20fps = CARLA 0.05초 간격
for i, path in enumerate(frames, start=1):
    img = cv2.imread(path)
    for tid, x, y, w, h, cls in tracks.get(i, []):
        color = ((tid * 37) % 255, (tid * 91) % 255, (tid * 151) % 255)  # ID마다 고정된 색
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, 2)
        cv2.putText(img, f"{NAMES[cls][:3]} {tid}", (int(x), int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.putText(img, f"{method} {seq} frame {i}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    writer.write(img)
writer.release()
print('saved', out_path)
