# compare_detectors.py : 학습이 끝난 YOLOv8n과 YOLO26n을 같은 검증 사진(Town02)으로 채점해 나란히 비교합니다.
import csv, os
from ultralytics import YOLO

MODELS = {
    'YOLOv8n': 'runs/detect/carla_y8n_e100/weights/best.pt',
    'YOLO26n': 'runs/detect/carla_y26n_e100/weights/best.pt',
}
OUT_CSV = 'C:/autonomous/results/detector_compare.csv'

if __name__ == '__main__':
    rows = []
    for name, weights in MODELS.items():
        m = YOLO(weights)
        r = m.val(data='data.yaml', imgsz=640, batch=16, plots=False, verbose=False)
        rows.append([name,
                     round(r.box.map50, 3),        # 겹침 50% 기준 평균 점수
                     round(r.box.map, 3),          # 50~95% 평균 (더 엄격)
                     round(r.box.maps[0], 3),      # 보행자(0)만의 mAP50-95
                     round(r.box.maps[2], 3),      # 차(2)만의 mAP50-95
                     round(r.speed['inference'], 1)])  # 사진 한 장 추론 시간(ms)
    header = ['model', 'mAP50', 'mAP50-95', 'Pedestrian', 'Car', 'ms/img']
    print(''.join(f'{h:>12}' for h in header))
    for row in rows:
        print(''.join(f'{v:>12}' for v in row))
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print('CSV:', OUT_CSV)
