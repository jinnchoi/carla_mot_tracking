# resume_yolo.py
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("runs/detect/carla_y8n_e100/weights/last.pt")
    model.train(resume=True)
