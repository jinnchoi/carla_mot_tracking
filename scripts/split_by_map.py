# split_by_map.py : 맵 이름으로 train / val을 나눕니다. val 맵은 학습에 전혀 쓰지 않습니다.
import glob, os, shutil

SRC = 'C:/autonomous/raw'
DST = 'C:/autonomous/dataset'
VAL_MAPS = {'Town02'}          # 파일 이름 맨 앞(첫 '_' 앞) 기준. Town02_Opt도 Town02로 읽힘

n = {'train': 0, 'val': 0}
for split in n:
    os.makedirs(os.path.join(DST, split), exist_ok=True)
for jpg in glob.glob(os.path.join(SRC, '*.jpg')):
    txt = jpg[:-4] + '.txt'
    if not os.path.exists(txt):
        continue
    split = 'val' if os.path.basename(jpg).split('_')[0] in VAL_MAPS else 'train'
    shutil.copy2(jpg, os.path.join(DST, split))
    shutil.copy2(txt, os.path.join(DST, split))
    n[split] += 1
print(n)
