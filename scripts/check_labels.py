# check_labels.py : 저장한 txt 정답지를 사진 위에 다시 그려 눈으로 확인합니다.
import glob, os, random, sys
import cv2

NAMES = ['Pedestrian', 'Rider', 'Car', 'Truck', 'Bus', 'Train', 'Motorcycle', 'Bicycle']
COLORS = [(0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 0),
          (255, 0, 255), (128, 128, 128), (255, 255, 0), (0, 128, 255)]
folder = sys.argv[1] if len(sys.argv) > 1 else 'C:/autonomous/raw'
jpgs = glob.glob(os.path.join(folder, '*.jpg'))
random.shuffle(jpgs)
print(f"{len(jpgs)} images. 아무 키: 다음 장, q: 끝")
for jpg in jpgs[:30]:
    img = cv2.imread(jpg)
    h, w = img.shape[:2]
    for line in open(jpg[:-4] + '.txt'):
        c, cx, cy, bw, bh = line.split()
        c = int(c)
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        x1, y1, x2, y2 = int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[c], 2)
        cv2.putText(img, NAMES[c], (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS[c], 1)
    cv2.imshow('labels', img)
    if cv2.waitKey(0) == ord('q'):
        break
cv2.destroyAllWindows()
