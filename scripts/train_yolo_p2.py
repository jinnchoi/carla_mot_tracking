# train_yolo_p2.py : 작은 물체용 P2 탐지 층(4픽셀 간격)을 더한 YOLOv8n을 기존과 같은 설정으로 학습합니다.
# 근거: TPH-YOLOv5(Zhu 외 2021)에서 P2 층 추가로 VisDrone mAP +2.15. P2 설정은 사전학습 가중치가 없어서,
# 설정 파일로 만든 뒤 yolov8n.pt에서 모양이 맞는 층만 가져옵니다. 나머지 설정은 train_yolo.py와 똑같습니다.
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolov8n-p2.yaml').load('yolov8n.pt')
    model.train(
        data='data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,                   # GPU 메모리가 모자라면 8
        workers=4,
        seed=0,
        deterministic=True,
        name='carla_y8n_p2_e100',
    )
