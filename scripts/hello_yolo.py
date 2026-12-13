# hello_yolo.py : 학습 전 YOLO(COCO 80종)를 CARLA 사진 한 장에 돌려 봅니다.
import glob
import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")              # 처음이면 자동으로 내려받음(약 6MB)
img_path = glob.glob("C:/autonomous/raw/*.jpg")[0]
results = model(img_path)               # 사진 한 장 → 결과 목록(사진이 하나라 [0]만 씀)
r = results[0]
print("상자(xyxy, 픽셀):\n", r.boxes.xyxy)
print("클래스 번호:", r.boxes.cls)
print("확신도:", r.boxes.conf)
print("번호→이름 예시:", {k: model.names[k] for k in (0, 1, 2, 3, 5, 7)})
cv2.imshow('hello yolo', r.plot())      # 상자가 그려진 사진
cv2.waitKey(0)
cv2.destroyAllWindows()
