# train_yolo.py : 12-2·12-3 학습 코드에 epoch 100, 시드 고정, 이름 지정만 더했습니다.
from ultralytics import YOLO

if __name__ == '__main__':          # Windows에서는 이 줄이 꼭 있어야 합니다
    model = YOLO("yolov8n.pt")
    results = model.train(
        data='data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,                   # GPU 메모리가 모자라면 8
        workers=4,                  # Windows 오류가 나면 2 또는 0
        seed=0,
        deterministic=True,
        name='carla_y8n_e100',
    )
