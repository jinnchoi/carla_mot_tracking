# count_boxes.py : 클래스별 상자 개수와 맵별 사진 수를 세고 목표와 비교합니다.
import collections, glob, os, sys

NAMES = ['Pedestrian', 'Rider', 'Car', 'Truck', 'Bus', 'Train', 'Motorcycle', 'Bicycle']
folder = sys.argv[1] if len(sys.argv) > 1 else 'C:/autonomous/raw'
boxes, per_map = collections.Counter(), collections.Counter()
n_img = n_ped_img = 0
for txt in glob.glob(os.path.join(folder, '*.txt')):
    cls = [int(l.split()[0]) for l in open(txt) if l.strip()]
    n_img += 1
    per_map[os.path.basename(txt).split('_')[0]] += 1
    boxes.update(cls)
    n_ped_img += 0 in cls
print(f"images: {n_img}")
print("images per map:", dict(per_map))
for i, n in enumerate(NAMES):
    print(f"  {n:<11} {boxes[i]:>7} boxes")
ratio = n_ped_img / max(n_img, 1)
print(f"images with pedestrians: {n_ped_img} ({ratio:.0%})")
print("목표 확인:")
print("  사진 3,500장 이상      ", "OK" if n_img >= 3500 else "부족")
print("  Pedestrian 6,000개 이상", "OK" if boxes[0] >= 6000 else "부족")
print("  Car 8,000개 이상       ", "OK" if boxes[2] >= 8000 else "부족")
print("  보행자 사진 50% 이상    ", "OK" if ratio >= 0.5 else "부족")
