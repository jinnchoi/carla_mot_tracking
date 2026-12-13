# train_yolo26.py : train_yolo.py와 같은 조건(data.yaml, epoch 100, 시드 0)에서 모델만 YOLO26n으로 바꿉니다.
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolo26n.pt")          # 처음이면 자동으로 내려받음 (ultralytics 8.4.0 이상 필요)
    model.train(
        data='data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        workers=4,
        seed=0,
        deterministic=True,
        name='carla_y26n_e100',
    )
