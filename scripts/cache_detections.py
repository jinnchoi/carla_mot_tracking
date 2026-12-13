# cache_detections.py : 모든 시퀀스에 YOLO를 한 번만 돌려 탐지 결과를 저장합니다.
# 추적기 실험은 이 파일을 읽으므로, 모든 추적기가 똑같은 탐지를 입력으로 받습니다(공정한 비교).
#   python cache_detections.py                                                   (YOLOv8n → dets)
#   python cache_detections.py runs/detect/carla_y26n_e100/weights/best.pt dets_y26 (YOLO26n → dets_y26)
import glob, os, sys
from ultralytics import YOLO

SEQ_ROOT = 'C:/autonomous/seqs'
WEIGHTS = sys.argv[1] if len(sys.argv) > 1 else 'runs/detect/carla_y8n_e100/weights/best.pt'
OUT = 'C:/autonomous/' + (sys.argv[2] if len(sys.argv) > 2 else 'dets')

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    model = YOLO(WEIGHTS)
    for seq in sorted(os.listdir(SEQ_ROOT)):
        frames = sorted(glob.glob(os.path.join(SEQ_ROOT, seq, 'img', '*.jpg')))
        with open(os.path.join(OUT, f'{seq}.txt'), 'w') as f:
            for i, path in enumerate(frames, start=1):
                r = model(path, conf=0.1, verbose=False)[0]   # 낮은 확신도까지 남겨 두고 추적기에서 거름
                for (x1, y1, x2, y2), conf, cls in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                                      r.boxes.cls.tolist()):
                    f.write(f"{i},{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f},{conf:.3f},{int(cls)}\n")
        print(seq, len(frames), 'frames')
