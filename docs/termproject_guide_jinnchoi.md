# CARLA 기반 보행자·차량 다중 객체 추적: 탐지 학습부터 추적 개선까지 단계별 실행 가이드

2026-12-11 작성 · 2026-12-13 최종 정리 · Jinn

이 문서는 자율주행 AI 인식기술 기말고사 대체 프로젝트를 처음 설치부터 보고서 제출까지 순서대로 따라 할 수 있게 정리한 실행 기록입니다. 각 단계에는 실제로 쓴 명령, 그때 나온 결과, 계획과 다르게 한 이유를 함께 적었습니다. 괄호 안의 9-1, 12-3 같은 번호는 근거가 된 수업 자료이고, 수업 자료에 없는 경로와 버전은 **(확인)**이라고 표시했습니다. 단계 제목 아래의 시간은 처음 계획한 시간이며, 실제 결과는 각 단계의 "결과"에 적었습니다.

## 프로젝트 한눈에 보기

- **문제:** CARLA에서 직접 찍은 주행 영상에서 보행자와 승용차를 찾고(탐지), 프레임이 바뀌어도 같은 물체에 같은 번호를 붙입니다(다중 객체 추적). 비 오는 날의 작은 보행자, 밤의 차, 달리는 차에 달린 카메라의 흔들림이 어려운 점입니다.
- **방법:** YOLOv8n을 CARLA 사진으로 학습한 탐지기 + 직접 구현한 SORT(칼만 필터 + 헝가리안 매칭, 수업 13-1·13-2)에 카메라 움직임 보정(GMC), OCR, 보행자 저신뢰도 복구를 더했습니다.
- **정답:** CARLA instance 카메라가 주는 물체 ID로 상자와 ID를 자동으로 만들었습니다(수업 12-3).
- **평가:** 설정은 조정용 영상으로만 고르고 frozen.json으로 고정한 뒤, 새 시험용 영상을 한 번만 채점했습니다(motmetrics, IoU 0.5, MOTA·IDF1).

**최종 결과 (시험용, 한 번 채점, 6칸 IDF1 평균):**

| 방법 | 내용 | 6칸 IDF1 평균 | 속도 |
| --- | --- | --: | --: |
| M1 | 시작점: YOLOv8n 640 + 기본 SORT | .563 | 86 fps |
| M2 | 960 추론 + 개선 SORT(GMC·ORU·OCR) | .608 | 43 fps |
| M3 (최종) | M2 + 보행자 저신뢰도 복구 | **.620** | 43 fps |
| M4 | BoT-SORT (같은 가중치, 960) | .619 | 54 fps |
| M3x (참고) | 표적 데이터로 미세조정한 C1 + M3 추적기 | .699 | 43 fps |

## 단계 지도

| 단계 | 내용 | 주요 산출물 |
| --- | --- | --- |
| 배경 1\~2 | YOLO의 원리, 입력·출력과 파일 형식 | |
| 0 | CARLA·Python·GPU 설치 | .venv |
| 1\~4 | 학습 데이터 수집, 개수 확인, train/val 분할, YOLOv8n 100 epoch 학습 | best.pt (A0·A1) |
| 5\~9 | 추적 영상 수집, ByteTrack 기준선, SORT 직접 구현, 본 평가, 데모 영상 | mot\_results.csv, 데모 mp4 |
| 10 | 논문 근거 개선 실험(960 추론, P2, 슬라이스, OC-SORT, GMC) | 개선 SORT |
| 11 | 보고서 초안과 검토 | 초안 |
| 12\~18 | 960 미세조정, 표적 데이터, 새 조정용·시험용, 고정 후 한 번 채점, 보고서 다시 쓰기 | frozen.json, final\_v2\_report.json, 보고서 PDF |
| 19 | 제출용 동영상, 메일 제출, 깃허브 정리 | termproject\_demo.mp4 |

## 배경 1. YOLO의 원리

한 줄로 말하면, YOLO는 사진 한 장을 받아 **어디에(상자), 무엇이(클래스), 얼마나 확신하는지(confidence)**를 한 번에 돌려주는 함수입니다.

```python
# 개념만 보여 주는 의사 코드 (실제 사용법은 2장)
def yolo(image):                     # image: 800×600 사진
    return [                         # 찾은 물체 하나당 한 줄
        {"box": (380, 250, 420, 350), "cls": "Pedestrian", "conf": 0.87},
        {"box": (500, 300, 600, 350), "cls": "Car",        "conf": 0.93},
    ]
```

교실에 비유하면 이렇습니다.

- **격자와 담당 학생 (11-2):** 사진을 S×S 칸으로 나누고, 칸마다 담당 학생이 "물체의 중심이 내 칸에 있나? 있다면 무엇이고 상자는 얼마나 큰가?"에 동시에 답합니다. 모두가 한 번에 답하니 빠르고, 그래서 이름이 You Only Look Once입니다.
- **confidence 기준 (11-3):** 자신 없는 답(기본 0.25 미만)은 처음부터 버립니다.
- **NMS (11-3):** 같은 사람을 보고 여러 학생이 손을 들면, 가장 자신 있는 학생의 상자만 남기고 그 상자와 많이 겹치는(IoU가 기준보다 큰) 나머지는 지웁니다.

YOLOv8n의 몸 구조는 12-2의 yolov8.yaml에 그대로 있습니다.

- **backbone (눈):** Conv와 C2f 블록이 사진에서 모양·색 같은 특징을 뽑습니다.
- **head의 합치기 부분 (목):** 크기가 다른 특징 맵 세 장, P3(원본의 1/8), P4(1/16), P5(1/32)를 위아래로 섞습니다.
- **Detect (입):** P3는 작은 물체, P5는 큰 물체를 맡아 상자를 말합니다. 멀리 있는 작은 보행자는 P3가 잡아야 합니다.
- **n:** 가장 작은 크기(약 316만 파라미터)라 빠르고, 노트북 GPU로도 학습할 수 있습니다.

학습은 학생을 다시 가르치는 일로 보시면 됩니다.

- **yolov8n.pt (사전학습 가중치):** COCO 80종(사람, 자동차 등)을 이미 배운 학생입니다. 우리는 이 학생을 CARLA 8종으로 다시 가르칩니다. 이것을 전이 학습이라고 합니다.
- **라벨 txt:** 이미지마다 붙는 정답지입니다.
- **epoch:** 문제집(학습 이미지 전체)을 처음부터 끝까지 한 번 푼 것입니다. 100 epoch는 100번 반복입니다.
- **loss (box\_loss, cls\_loss, dfl\_loss):** 학생의 답과 정답지의 차이입니다. 줄어들면 배우는 중입니다.
- **val (검증):** 학습에 쓰지 않은 맵으로 보는 쪽지 시험입니다. 점수는 mAP50으로 나옵니다(1에 가까울수록 좋음).

탐지와 추적의 차이도 미리 잡아 두시면 토요일이 편합니다 (13-1, 13-2). YOLO는 프레임마다 "사람 3명"이라고만 말하고, 지난 프레임의 누구와 같은 사람인지는 모릅니다. 추적기는 출석부입니다. 프레임이 바뀌어도 같은 사람에게 같은 번호(ID)를 계속 붙여 줍니다. 토요일 작업이 이 출석부를 만드는 일입니다.

## 배경 2. 입력과 출력, 그리고 다루는 파일 네 가지

### 입력

이미지 파일 경로를 넘기거나, cv2로 읽은 numpy 배열(BGR, 높이×너비×3)을 넘깁니다. 크기는 YOLO가 내부에서 640에 맞춥니다(학습 때 imgsz=640).

### 출력: results\[0\].boxes

| 속성 | 모양 | 뜻 |
| --- | --- | --- |
| xyxy | N×4 | 상자의 왼쪽 위·오른쪽 아래 픽셀 좌표 |
| cls | N | 클래스 번호 |
| conf | N | 확신도 0\~1 |
| xywhn | N×4 | 중심·크기를 0\~1로 나눈 값 (라벨 txt와 같은 방식) |

12-3의 추론 코드가 바로 이 값을 꺼내 상자를 그립니다.

```python
from ultralytics import YOLO
yolo_model = YOLO("runs/detect/carla_y8n_e100/weights/best.pt")  # 오늘 밤 학습 결과
results = yolo_model(img)                         # img: cv2로 읽은 사진
classes = list(results[0].boxes.cls.cpu().numpy())
boxes = list(results[0].boxes.xyxy.cpu().numpy())
confs = list(results[0].boxes.conf.cpu().numpy())
for (xmin, ymin, xmax, ymax), cls, conf in zip(boxes, classes, confs):
    print(int(cls), round(float(conf), 2), int(xmin), int(ymin), int(xmax), int(ymax))
```

### 파일 ① 라벨 txt (정답지)

이미지와 이름이 같은 txt 파일이고, 물체 하나에 한 줄입니다. 12-3 슬라이드의 실제 예시입니다.

```
클래스번호 중심x 중심y 너비 높이
2 0.515625 0.5058333333333334 0.00625 0.008333333333333333
```

뒤의 네 숫자는 이미지 너비와 높이로 나눈 0\~1 값입니다. 예를 들어 800×600 사진에서 xmin=380, ymin=250, xmax=420, ymax=350인 보행자는 이렇게 계산합니다(12-1의 xyxy\_to\_yolo와 같은 계산).

- 중심x = (380+420)/2/800 = 0.5
- 중심y = (250+350)/2/600 = 0.5
- 너비 = 40/800 = 0.05, 높이 = 100/600 ≈ 0.166667
- 결과 줄: `0 0.5 0.5 0.05 0.166667`

클래스 번호는 12-3의 cls\_map을 그대로 씁니다.

| CARLA 종류 번호 | YOLO 번호 | 이름 |
| --- | --- | --- |
| 12 | 0 | Pedestrian |
| 13 | 1 | Rider |
| 14 | 2 | Car |
| 15 | 3 | Truck |
| 16 | 4 | Bus |
| 17 | 5 | Train |
| 18 | 6 | Motorcycle |
| 19 | 7 | Bicycle |

CARLA에서 정답지를 손으로 그릴 필요가 없는 이유는 instance camera 덕분입니다(12-3). 이 카메라는 색칠공부 그림처럼 물체마다 다른 색을 칠한 사진을 같이 줍니다. 픽셀의 R 값은 종류(보행자, 차 등), G·B 값은 개체 번호입니다. 같은 번호가 칠해진 범위의 가장 왼쪽·오른쪽·위·아래를 재면 그대로 상자가 됩니다. 이 개체 번호는 토요일 추적 평가의 정답 ID로도 씁니다.

### 파일 ② data.yaml (시험 안내문)

YOLO에게 "문제집은 여기, 쪽지 시험은 여기, 종류는 8개"라고 알려 주는 파일입니다(12-3과 같은 형식).

```yaml
train: C:/autonomous/dataset/train   # 학습용 사진 + txt 폴더
val: C:/autonomous/dataset/val       # 검증용 사진 + txt 폴더 (학습에 안 씀)
test:

nc: 8                                 # 클래스 개수
names: ['Pedestrian', 'Rider', 'Car', 'Truck', 'Bus', 'Train', 'Motorcycle', 'Bicycle']
```

names의 순서가 곧 클래스 번호입니다. 0번째가 Pedestrian이므로 txt의 0은 보행자입니다.

### 파일 ③ yolov8n.pt와 ④ best.pt

- **yolov8n.pt:** 출발점입니다. 처음 쓰면 ultralytics가 자동으로 내려받습니다(약 6MB).
- **best.pt:** 학습이 끝나면 runs/detect/<이름>/weights/ 안에 생깁니다. 검증 점수가 가장 좋았던 epoch의 실력을 얼려 둔 파일이고, 토요일 추적에 이 파일을 씁니다.
- **last.pt:** 같은 폴더의 마지막 epoch 저장본입니다. 학습이 중간에 끊기면 이 파일로 이어서 학습합니다.

### 폴더 구성

아래 경로는 예시입니다 **(확인)**. 다른 드라이브나 폴더를 쓰셔도 되고, 그때는 코드와 data.yaml의 경로만 같이 바꾸시면 됩니다.

```
C:/autonomous/
├─ collect_od.py      ← 1단계 수집
├─ check_labels.py    ← 1단계 정답지 눈으로 확인
├─ hello_yolo.py      ← 1단계 YOLO 처음 써 보기
├─ count_boxes.py     ← 2단계 박스 개수 세기
├─ split_by_map.py    ← 3단계 나누기
├─ data.yaml          ← 3단계
├─ train_yolo.py      ← 4단계 학습
├─ raw/               ← 수집한 jpg + txt (맵 구분 없이 한곳에)
├─ dataset/
│  ├─ train/          ← Town03 · Town05 · Town10HD
│  └─ val/            ← Town02 (검증 전용)
└─ runs/detect/carla_y8n_e100/weights/best.pt  ← 학습 결과
```

## 0단계: 처음부터 설치하기

수업 때 만든 환경이 없다는 가정으로, Windows PC(Ryzen 5900X, RAM 32GB, RTX 3080 Ti)의 C:\\autonomous 폴더에 처음부터 설치합니다. Anaconda 없이 Python에 들어 있는 venv와 평소 쓰시는 VS Code만 씁니다. 모든 명령은 Windows의 명령 프롬프트(cmd)에서 칩니다.

### 0-0. 필요한 것과 안 써도 되는 것

- **필요한 것 4가지:** NVIDIA 그래픽 드라이버, CARLA 0.9.16 Windows 판, Python 3.11, VS Code.
- **WSL, Docker, CVAT는 이번에 쓰지 않습니다.** CVAT는 사람이 사진에 상자를 직접 그리는 도구입니다(9-2). 이 프로젝트는 CARLA의 instance camera가 정답 상자를 자동으로 만들어 주므로 손으로 그릴 일이 없습니다. CARLA도 WSL을 거치지 않고 Windows에서 GPU를 바로 쓰는 편이 훨씬 간단합니다. git도 필요 없습니다.
- **Anaconda 대신 venv:** venv는 프로젝트 전용 필통입니다. 이 폴더에 필요한 패키지만 담아 두어서 다른 프로젝트의 패키지와 섞이지 않습니다. conda activate 대신 activate 한 줄로 필통을 엽니다.
- **PyCharm 대신 VS Code 하나로:** 평소 쓰시는 도구로 통일합니다.

### 0-1. CARLA 내려받기와 켜기 (가장 먼저 시작)

파일이 커서 내려받는 데 시간이 걸립니다. 이것부터 시작해 두고 기다리는 동안 0-2를 진행합니다.

- **내려받을 파일:** CARLA GitHub 릴리스 페이지에 있는 공식 Windows 판입니다. AdditionalMaps는 받지 않아도 됩니다. 이 프로젝트에 쓰는 Town02, Town03, Town05, Town10HD는 기본 판에 들어 있습니다(0-4에서 확인).

```
https://downloads.carlasim.com/Windows/CARLA_0.9.16.zip
```

- **왜 0.9.16인가:** 2025년 9월에 나온, Unreal Engine 4 기반의 마지막 판입니다. 수업 코드의 클래스 번호(보행자 12, 차 14 등)와 같은 체계이고 Python 3.10\~3.12를 지원합니다. 0.10은 Unreal Engine 5 기반이라 그래픽카드 요구가 높고, PyPI에는 이번 주에 1.0이 올라왔지만 수업 코드와 맞는지 확인된 것이 없습니다.
- **압축 풀기:** `C:\CARLA_0.9.16`처럼 짧고 한글이 없는 경로에 풉니다. 압축 해제에도 몇 분 걸립니다. 디스크 여유 공간이 충분한지 먼저 보세요(확인).
- **켜기:** 압축을 푼 폴더에서 CarlaUE4.exe를 찾아 더블클릭합니다. 처음 켤 때 Windows 방화벽 창이 뜨면 허용을 누릅니다.
- **성공:** 도시를 내려다보는 창이 뜹니다. 마우스 오른쪽 버튼을 누른 채 W·A·S·D로 시점을 움직일 수 있습니다. 이 창은 작업이 끝날 때까지 켜 둡니다.
- RTX 3080 Ti는 기본 화질로 충분하니 보통은 그냥 켭니다. 그래도 **너무 느리거나 그래픽 메모리 오류가 나면:** cmd에서 그 폴더로 가서 `CarlaUE4.exe -quality-level=Low`로 켭니다. 이렇게 켰다면 토요일 시퀀스 촬영도 같은 설정으로 켜야 사진 품질이 같아집니다.

### 0-2. Python 3.11, 작업 폴더, 가상환경, 패키지

**1) Python 3.11 확인.** 시작 메뉴에서 cmd를 열고 칩니다.

```
py --list
```

- **성공:** 목록에 3.11이 있습니다.
- 목록에 3.11이 있으면 아래 winget 줄은 건너뜁니다. 3.11이 없거나 `py`를 모른다는 오류가 나면 설치한 뒤 cmd를 새로 엽니다. carla 0.9.16은 Python 3.10\~3.12에서만 설치되므로 3.13 이상은 안 됩니다.

```
winget install Python.Python.3.11
```

**2) 작업 폴더와 가상환경 만들기.**

```
mkdir C:\autonomous
cd /d C:\autonomous
py -3.11 -m venv .venv
.venv\Scripts\activate
python --version
```

- **성공:** 줄 맨 앞에 `(.venv)`가 붙고 `Python 3.11.x`가 나옵니다.
- **C 드라이브 여유 공간:** CARLA, 수집한 사진, 학습 결과가 모두 C 드라이브에 쌓입니다. 시작 전에 탐색기에서 C 드라이브 여유 공간이 넉넉한지 확인합니다.
- **앞으로 cmd를 새로 열 때마다** 이 두 줄을 먼저 칩니다. conda activate 대신입니다.

```
cd /d C:\autonomous
.venv\Scripts\activate
```

**3) PyTorch GPU 판을 먼저 설치합니다.** 순서가 중요합니다. ultralytics를 먼저 깔면 GPU를 못 쓰는 CPU 판 torch가 같이 깔립니다. 12-2 안내대로 pytorch.org의 Get Started 페이지에서 Stable, Windows, Pip, Python을 고르고 CUDA는 가장 높은 번호를 고르면 나오는 명령을 복사해 칩니다. 생김새는 아래와 같고, 끝의 숫자는 사이트에 나온 것을 씁니다(확인).

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

**4) 나머지 패키지.** 토요일에 쓸 것까지 한 번에 깝니다.

```
pip install ultralytics carla==0.9.16 scipy motmetrics lap
```

**5) 확인.**

```
pip show carla ultralytics torch
python -c "import ultralytics; print(ultralytics.__version__)"
```

- **성공:** carla는 0.9.16, ultralytics는 8.4로 시작하는 숫자입니다. 토요일 YOLO26n 비교(8장 선택 단계)는 ultralytics 8.4.0 이상에서만 되는데, 새로 깔면 자동으로 최신이 깔립니다.

### 0-3. GPU 확인

```
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

- **성공:** nvidia-smi가 그래픽카드 표를 보여 주고, 둘째 줄에서 `True`와 GPU 이름(예: NVIDIA GeForce RTX 3080 Ti)이 나옵니다.
- **nvidia-smi를 모른다고 나오면:** NVIDIA 드라이버가 없는 것입니다. NVIDIA 공식 사이트에서 최신 드라이버를 설치하고 재부팅합니다.
- **False가 나오면:** CPU 판 torch가 깔린 것입니다. nvidia-smi 표 오른쪽 위의 CUDA Version보다 높지 않은 CUDA 번호를 pytorch.org에서 골라 다시 깝니다. GPU 없이는 100 epoch가 밤새 끝나지 않습니다.

```
pip uninstall -y torch torchvision
```

### 0-4. CARLA 연결과 맵 이름 확인

CARLA 창이 켜진 상태에서 칩니다.

```
python -c "import carla; c=carla.Client('127.0.0.1',2000); c.set_timeout(20); print(c.get_world().get_map().name); print(sorted(m.split('/')[-1] for m in c.get_available_maps()))"
```

- **성공:** 지금 맵 이름과 맵 목록이 나옵니다.
- 목록에서 Town03, Town05, Town10HD, Town02가 어떤 이름으로 적혀 있는지 메모하세요. Town10HD\_Opt처럼 뒤에 \_Opt가 붙을 수 있습니다. 1단계의 --map에 목록 이름을 그대로 씁니다.

### 0-5. VS Code 연결과 스크립트 파일 넣기

- **폴더 열기:** VS Code에서 File → Open Folder → `C:\autonomous`.
- **스크립트 넣기:** 채팅에 첨부한 termproject\_scripts.zip을 이 폴더에 풉니다. 이 문서의 코드 파일 17개(data.yaml 포함)가 들어 있어 하나씩 복사할 필요가 없습니다. 문서의 코드 블록과 내용이 같습니다.
- **인터프리터 고르기:** Ctrl+Shift+P → `Python: Select Interpreter` → `.venv`가 붙은 3.11을 고릅니다.
- **터미널:** Ctrl+\`로 엽니다. 기본이 PowerShell이면 activate에서 "스크립트를 실행할 수 없으므로" 오류가 날 수 있습니다. 터미널 오른쪽 위 ∨ 를 눌러 Command Prompt를 고르면 위의 cmd 명령을 그대로 쓸 수 있습니다.
- **실행은 터미널에서:** `python collect_od.py --map Town03`처럼 칩니다. 오른쪽 위 ▶ 버튼은 --map 같은 옵션을 넣을 수 없어 터미널을 권합니다.
- 앞으로 모든 python 명령은 이 폴더에서 칩니다. 학습 결과 runs 폴더도 이 폴더 아래에 생깁니다.

### 오늘 밤 시간표 조정

설치에 1시간 남짓 걸리는 만큼 뒤 단계가 밀립니다. 1단계 수집이 22:00쯤 시작하면 24:00쯤 끝나고, 2\~4단계를 거쳐 학습은 00:30\~01:00쯤 시작합니다. 학습은 자는 동안 돌아가므로 토요일 일정에는 영향이 거의 없습니다.

### 0단계에서 흔한 오류

- **time-out of 20000ms while waiting for the simulator:** CARLA 창이 아직 로딩 중이거나 꺼져 있습니다. 30초 기다렸다 다시 치고, 그래도 안 되면 CarlaUE4.exe를 다시 켭니다.
- **No module named 'carla' 또는 'ultralytics':** 줄 맨 앞에 `(.venv)`가 없으면 가상환경이 꺼진 것입니다. `.venv\Scripts\activate`를 다시 칩니다.
- **No matching distribution found for carla==0.9.16:** Python이 3.11이 아닙니다. `python --version`을 보고, 다르면 .venv 폴더를 지우고 `py -3.11 -m venv .venv`부터 다시 합니다.
- **client and server API versions don't match 경고:** carla 패키지와 CARLA 창의 버전이 다릅니다. 둘 다 0.9.16인지 확인합니다. 경고만 뜨고 동작하면 일단 진행해도 됩니다.
- **pip가 오래 걸림:** torch는 수 GB라 몇 분 걸립니다. 멈춘 것이 아니니 기다립니다.

## 1단계: 학습 데이터 수집

목표는 맵 4개에서 사진과 정답지 약 3,600쌍을 모으는 것입니다. 수집 코드는 수업 코드 세 개를 합친 것입니다: 10-1의 카메라 장착, 10-2 v4의 맵·날씨 자동 변경과 load\_world\_with\_retry, 12-3의 instance camera 상자 만들기와 txt 저장.

수업 코드와 달라진 점은 세 가지입니다.

- **동기 모드:** 코드가 world.tick()을 부를 때만 시간이 0.05초씩 흐릅니다. 그래서 RGB 사진과 instance 사진이 항상 같은 순간의 것입니다. 토요일 추적에서 프레임 순서가 정확해야 하므로 오늘부터 같은 방식을 씁니다.
- **자동 주행과 교통 생성:** 키보드로 운전하지 않고 내 차를 autopilot으로 돌리며, 차 60대와 보행자 120명을 코드 안에서 만듭니다. 실행 계획 문서는 generate\_traffic.py를 따로 켜는 방식이었는데, 두 프로그램이 동시에 tick을 하면 시간이 두 배로 흐르는 문제가 있어 한 파일로 합쳤습니다. generate\_traffic.py는 함께 켜지 마세요.
- **상자 계산을 빠르게:** 12-3처럼 개체마다 np.where를 돌리면 보행자가 많을 때 느려서, 같은 계산을 scipy의 find\_objects로 한 번에 합니다. 결과(최소·최대 x, y와 5픽셀 미만 제외)는 같습니다.

### 1-1. collect\_od.py 저장

```python
# collect_od.py : CARLA에서 YOLO 학습용 이미지 + 라벨 txt를 자동으로 모읍니다.
# 근거: 10-1 SensorManager(카메라 장착), 10-2 v4(날씨·맵 자동화), 12-3(instance camera로 상자 만들기)
import argparse, math, os, queue, random, time

import carla
import cv2
import numpy as np
from scipy import ndimage

CLS_MAP = {12: 0, 13: 1, 14: 2, 15: 3, 16: 4, 17: 5, 18: 6, 19: 7}  # 12-3과 같음
NAMES = ['Pedestrian', 'Rider', 'Car', 'Truck', 'Bus', 'Train', 'Motorcycle', 'Bicycle']
COLORS = [(0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 0),
          (255, 0, 255), (128, 128, 128), (255, 255, 0), (0, 128, 255)]
W, H = 800, 600  # 수업 코드와 같은 해상도

def load_world_with_retry(client, world_name, max_retries=5, wait_time=5):  # 10-2 v4
    retries = 0
    while retries < max_retries:
        try:
            return client.load_world(world_name)
        except Exception as e:
            print(f"Failed to load world: {e}. Retrying ({retries + 1}/{max_retries})...")
            retries += 1
            time.sleep(wait_time)
    raise RuntimeError(f"Failed to load world {world_name} after {max_retries} retries.")

def weather_presets():  # 10-2 find_weather_presets를 줄인 것
    names = [x for x in dir(carla.WeatherParameters) if x[0].isupper() and x != 'Default']
    return [(getattr(carla.WeatherParameters, x), x) for x in names]

def get_image(q, frame, timeout=5.0):
    """world.tick()이 돌려준 frame 번호와 같은 이미지가 올 때까지 꺼냅니다."""
    while True:
        img = q.get(timeout=timeout)
        if img.frame == frame:
            return img

def boxes_from_instance(ins, min_size=5):
    """instance 이미지 → [(yolo클래스, 개체번호, xmin, ymin, xmax, ymax), ...]
    R = 종류(semantic), G·B = 개체 번호 (12-3). raw_data는 BGRA 순서라 [:,:,2]가 R입니다."""
    a = np.frombuffer(ins.raw_data, dtype=np.uint8).reshape(ins.height, ins.width, 4)
    sem = a[:, :, 2].astype(np.int64)
    gb = a[:, :, 1].astype(np.int64) * 256 + a[:, :, 0].astype(np.int64)
    mask = (sem >= 12) & (sem <= 19)
    if not mask.any():
        return []
    key = sem[mask] * 65536 + gb[mask]          # 종류와 개체 번호를 한 숫자로
    uniq, inv = np.unique(key, return_inverse=True)
    label = np.zeros(sem.shape, np.int32)
    label[mask] = inv.ravel() + 1                # 개체마다 1, 2, 3 ... 번호
    boxes = []
    for i, sl in enumerate(ndimage.find_objects(label)):  # 개체별 최소·최대 x, y를 한 번에
        if sl is None:
            continue
        ymin, ymax = sl[0].start, sl[0].stop - 1
        xmin, xmax = sl[1].start, sl[1].stop - 1
        if xmax - xmin < min_size or ymax - ymin < min_size:  # 12-3: 5픽셀보다 작으면 버림
            continue
        k = int(uniq[i])
        boxes.append((CLS_MAP[k // 65536], k % 65536, xmin, ymin, xmax, ymax))
    return boxes

def spawn_traffic(client, world, tm, n_vehicles, n_walkers):
    bp_lib = world.get_blueprint_library()
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)
    vehicle_bps = list(bp_lib.filter('vehicle.*'))
    walker_bps = list(bp_lib.filter('walker.pedestrian.*'))
    vehicles = []
    for sp in spawn_points[:n_vehicles]:
        v = world.try_spawn_actor(random.choice(vehicle_bps), sp)
        if v is not None:
            v.set_autopilot(True, tm.get_port())
            vehicles.append(v)
    walkers = []
    for _ in range(n_walkers):
        loc = world.get_random_location_from_navigation()
        if loc is None:
            continue
        bp = random.choice(walker_bps)
        if bp.has_attribute('is_invincible'):
            bp.set_attribute('is_invincible', 'false')
        w = world.try_spawn_actor(bp, carla.Transform(loc))
        if w is not None:
            walkers.append(w)
    world.tick()
    ctrl_bp = bp_lib.find('controller.ai.walker')
    controllers = [world.spawn_actor(ctrl_bp, carla.Transform(), attach_to=w) for w in walkers]
    world.tick()
    world.set_pedestrians_cross_factor(0.3)  # 일부 보행자가 차도를 건너게
    for c in controllers:
        c.start()
        c.go_to_location(world.get_random_location_from_navigation())
        c.set_max_speed(1.0 + random.random())
    print(f"traffic: vehicles {len(vehicles)}, walkers {len(walkers)}")
    return vehicles, walkers, controllers

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--map', default='Town03')
    ap.add_argument('--out', default='C:/autonomous/raw')   # 예시 경로
    ap.add_argument('--n-images', type=int, default=1000)   # 이만큼 저장하면 끝
    ap.add_argument('--every', type=int, default=20)        # 몇 tick마다 저장할지 (12-3과 같은 20)
    ap.add_argument('--vehicles', type=int, default=60)
    ap.add_argument('--walkers', type=int, default=120)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--show', action='store_true')          # 화면으로 보기(조금 느려짐)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    run_tag = time.strftime('%H%M')

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    # 이전 실행이 동기 모드를 남기고 꺼졌을 때를 대비해 먼저 풀어 둡니다
    w0 = client.get_world()
    s0 = w0.get_settings()
    s0.synchronous_mode = False
    s0.fixed_delta_seconds = None
    w0.apply_settings(s0)

    world = load_world_with_retry(client, args.map)
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True        # 내가 tick 할 때만 시간이 흐름
    settings.fixed_delta_seconds = 0.05     # 1 tick = 0.05초 (초당 20프레임)
    world.apply_settings(settings)
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.seed)
    world.set_pedestrians_seed(args.seed)
    world.tick()

    vehicles, walkers, controllers, cams, ego = [], [], [], [], None
    saved = 0
    try:
        vehicles, walkers, controllers = spawn_traffic(client, world, tm, args.vehicles, args.walkers)
        bp_lib = world.get_blueprint_library()
        ego_bp = (list(bp_lib.filter('vehicle.tesla.model3')) or list(bp_lib.filter('vehicle.*')))[0]
        spawn_points = world.get_map().get_spawn_points()
        cam_tf = carla.Transform(carla.Location(x=0, z=2.4))  # 수업과 같은 위치

        def spawn_ego_and_cams():
            """내 차와 카메라 2대를 새로 만듭니다. 내 차가 사라졌을 때 다시 부를 수 있습니다."""
            new_ego = None
            while new_ego is None:
                new_ego = world.try_spawn_actor(ego_bp, random.choice(spawn_points))
            new_ego.set_autopilot(True, tm.get_port())   # 내 차도 자동 주행
            rq, iq, new_cams = queue.Queue(), queue.Queue(), []
            for bp_name, q in (('sensor.camera.rgb', rq), ('sensor.camera.instance_segmentation', iq)):
                bp = bp_lib.find(bp_name)
                bp.set_attribute('image_size_x', str(W))
                bp.set_attribute('image_size_y', str(H))
                cam = world.spawn_actor(bp, cam_tf, attach_to=new_ego)
                cam.listen(q.put)
                new_cams.append(cam)
            return new_ego, new_cams, rq, iq

        ego, cams, rgb_q, ins_q = spawn_ego_and_cams()

        presets = weather_presets()
        weather_name = 'Default'
        tick, t0 = 0, time.time()
        while saved < args.n_images:
            if tick % 1000 == 0:                      # 1000 tick마다 날씨 바꾸기 (10-2 v4)
                wp, weather_name = random.choice(presets)
                world.set_weather(wp)
            if tick > 0 and tick % 3000 == 0:         # 3000 tick마다 다른 곳으로 순간이동
                ego.set_transform(random.choice(spawn_points))
            frame = world.tick()
            tick += 1
            if not ego.is_alive:                      # 내 차가 사라지면(맵 밖으로 떨어지는 등) 새로 만듦
                print(f"ego vehicle was destroyed at tick {tick}; respawning")
                for cam in cams:
                    cam.stop()
                client.apply_batch([carla.command.DestroyActor(x) for x in cams])
                ego, cams, rgb_q, ins_q = spawn_ego_and_cams()
                world.tick()
                tick += 1
                continue
            rgb = get_image(rgb_q, frame)
            ins = get_image(ins_q, frame)
            if tick < 100:                            # 처음 5초는 보행자가 자리 잡는 시간
                continue
            v = ego.get_velocity()
            kph = 3.6 * math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)
            period = args.every * (3 if kph < 1 else 1)  # 멈춰 있으면 같은 장면이니 덜 저장
            save_now = tick % period == 0
            show_now = args.show and tick % 5 == 0
            if not (save_now or show_now):
                continue
            img = np.frombuffer(rgb.raw_data, dtype=np.uint8).reshape(H, W, 4)[:, :, :3].copy()
            boxes = boxes_from_instance(ins)
            if save_now and boxes:
                stem = os.path.join(args.out, f"{args.map}_{run_tag}_{saved:05d}_{weather_name}")
                cv2.imwrite(stem + '.jpg', img)
                with open(stem + '.txt', 'w') as f:
                    for c, _, x1, y1, x2, y2 in boxes:   # 12-3과 같은 계산
                        cx = (x2 + x1) / 2 / W
                        cy = (y2 + y1) / 2 / H
                        f.write(f"{c} {cx:.6f} {cy:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
                saved += 1
                if saved % 50 == 0 or saved == args.n_images:
                    rate = tick / (time.time() - t0)
                    print(f"saved {saved}/{args.n_images} | tick {tick} | {rate:.1f} tick/s | weather {weather_name}")
            if show_now:
                for c, _, x1, y1, x2, y2 in boxes:
                    cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[c], 2)
                cv2.putText(img, f"{args.map} {weather_name} saved {saved}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow('collect', img)
                if cv2.waitKey(1) == ord('q'):        # q 누르면 중간에 끝내기
                    break
    except queue.Empty:
        print("카메라 이미지가 5초 넘게 오지 않았습니다. CARLA 창이 멈췄는지 확인하세요.")
    finally:
        world.apply_settings(original)
        tm.set_synchronous_mode(False)
        for c in controllers:
            c.stop()
        for cam in cams:
            cam.stop()
        actors = cams + ([ego] if ego and ego.is_alive else []) + vehicles + controllers + walkers
        client.apply_batch([carla.command.DestroyActor(x) for x in actors])
        cv2.destroyAllWindows()
        print(f"done: saved {saved} images to {args.out}")

if __name__ == '__main__':
    main()
```

### 1-2. 시험 수집 (5분)

본 수집 전에 20장만 모아 코드가 제대로 도는지 봅니다. --map에는 0-4에서 메모한 이름을 씁니다.

```
python collect_od.py --map Town03 --n-images 20 --show
```

- **성공 화면:** 맵 로딩(10\~30초) 뒤 `traffic: vehicles 5x, walkers 1xx`가 찍히고, 상자가 그려진 영상 창이 뜹니다(보행자 초록, 승용차 빨강). `saved 20/20 ...`과 `done: saved 20 images`가 나오면 끝입니다.
- C:/autonomous/raw에 `Town03_2047_00000_ClearNoon.jpg`와 같은 이름의 txt가 20쌍 생깁니다. 파일 이름 맨 앞이 맵, 다음이 실행 시각, 끝이 날씨입니다.
- walkers가 120보다 적게 나오는 것은 정상입니다. 스폰 위치가 겹친 보행자는 건너뜁니다.

### 1-3. 정답지 눈으로 확인 (check\_labels.py)

저장된 txt를 사진 위에 다시 그려서 상자가 물체에 딱 맞는지 봅니다. 이 확인을 건너뛰면 잘못된 정답지로 1시간 반을 학습하게 될 수 있습니다.

```python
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
```

```
python check_labels.py
```

- **성공:** 보행자와 차에 상자가 꼭 맞게 둘러져 있고, 이름 글자가 물체 종류와 맞습니다.
- 상자가 엉뚱한 곳에 있으면 여기서 멈추고 알려 주세요. 수집을 계속하면 안 됩니다.
- 가려진 보행자는 보이는 부분만큼만 상자가 쳐지는 것이 정상입니다(instance camera는 보이는 픽셀만 칠하기 때문입니다).

### 1-4. YOLO 처음 써 보기 (hello\_yolo.py, 5분)

학습 전의 yolov8n.pt(COCO 80종)를 CARLA 사진에 돌려 봅니다. YOLO의 출력이 실제로 어떻게 생겼는지 눈으로 보는 단계입니다.

```python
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
```

```
python hello_yolo.py
```

- **성공:** `image 1/1 ... 2 persons, 3 cars, 12.3ms`처럼 찾은 개수가 찍히고, 상자 좌표 텐서와 사진 창이 뜹니다.
- 이름이 person, car처럼 COCO 이름이고, 번호도 COCO 번호(0=person, 2=car)입니다. 오늘 밤 학습은 이 학생을 우리 8종(0=Pedestrian, 2=Car ...)으로 다시 가르치는 일입니다.
- 작은 보행자를 놓치는 것도 보일 겁니다. 학습 뒤 얼마나 나아지는지가 보고서의 첫 번째 비교 거리입니다.

### 1-5. 본 수집 (약 2시간)

시험 파일 20쌍은 지워도 되고 남겨도 됩니다. 아래 네 줄을 하나씩 순서대로 실행합니다. 한 줄이 끝나야 다음 줄을 칩니다. --show를 빼면 조금 더 빠릅니다.

```
python collect_od.py --map Town03 --n-images 1000
python collect_od.py --map Town05 --n-images 1000
python collect_od.py --map Town10HD_Opt --n-images 1000
python collect_od.py --map Town02_Opt --n-images 600
```

- 맵 이름은 0-4 목록의 이름 그대로 씁니다 **(확인)**. Town02는 검증 전용이라 600장만 모읍니다.
- **진행 화면:** 50장마다 `saved 50/1000 | tick 1500 | 12.3 tick/s | weather WetCloudyNoon`이 찍힙니다.
- **시간 계산:** 한 맵에 걸리는 초 ≈ 1000장 × 20 tick ÷ (초당 tick). 초당 10 tick이면 약 33분, 4개 맵이면 약 2시간입니다. 첫 맵에서 초당 tick이 7보다 낮게 나오면 나머지 맵은 `--every 10`을 붙여 저장 간격을 절반으로 줄이세요.
- 날씨는 1000 tick마다 비·밤·안개를 포함한 프리셋 중에서 무작위로 바뀝니다. CARLA 버전에 따라 밤 프리셋이 없을 수 있습니다 **(확인)**.

### 1단계에서 흔한 오류

- **카메라 이미지가 5초 넘게 오지 않았습니다:** CARLA가 멈췄거나 아주 느립니다. 같은 명령을 다시 실행하고, 계속되면 CarlaUE4.exe를 다시 켭니다.
- **CARLA 창의 화면이 멈춘 채 그대로:** 이전 실행이 강제 종료되면서 동기 모드가 남은 상태입니다. collect\_od.py를 다시 실행하면 시작할 때 풀어 줍니다. 그래도 안 되면 CARLA를 다시 켭니다.
- **Failed to load world:** 맵 이름이 목록과 다릅니다. 0-4의 이름을 그대로 쓰세요.
- **No module named 'scipy':** `pip install scipy`로 설치합니다(보통 ultralytics와 함께 깔려 있습니다).
- **중간에 멈추고 싶을 때:** --show 창에서 q, 또는 터미널에서 Ctrl+C. 이미 저장된 파일은 남고, 코드가 차와 보행자를 지우고 동기 모드를 풀어 줍니다.
- **너무 느릴 때:** --show를 빼고, `--walkers 80 --vehicles 40`으로 줄입니다. 보행자 수가 줄면 2단계 목표를 못 채울 수 있으니 저장 간격(--every)부터 줄이는 편이 낫습니다.

## 2단계: 박스 개수 확인

사진 장수만 많고 보행자가 적으면 보행자를 잘 못 배웁니다. 그래서 학습 전에 클래스별 상자 개수를 셉니다.

```python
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
```

```
python count_boxes.py
```

- **성공:** 마지막 네 줄이 모두 OK입니다. 그러면 23:20에 바로 3단계로 갑니다.
- 이 숫자들(클래스별 상자 수, 맵별 장수)은 보고서의 실험 설정 표에 그대로 씁니다. 화면을 캡처해 두세요.

### 부족할 때만: 보충 수집 (23:20\~00:00)

학습용 맵에서만 보행자를 늘려 더 모읍니다. 검증용 Town02에는 보충하지 않습니다.

```
python collect_od.py --map Town03 --walkers 200 --every 10 --n-images 400
python collect_od.py --map Town10HD_Opt --walkers 200 --every 10 --n-images 400
```

- 실행 시각이 파일 이름에 들어가므로 앞서 모은 파일을 덮어쓰지 않습니다.
- 보충을 하면 3·4단계가 40분 뒤로 밀립니다. 그래도 학습은 밤새 켜 두면 되므로 토요일 일정에는 영향이 없습니다.
- Truck, Bus, Train 같은 클래스가 적은 것은 정상입니다. CARLA에 그런 차가 원래 적습니다. 보고서에서 "수가 적은 클래스는 성능이 낮다"고 한 줄로 밝히면 됩니다.

## 3단계: train/val 나누기와 data.yaml

맵 단위로 나눕니다. Town02 사진은 전부 val로 보내고 학습에 쓰지 않습니다. 같은 맵의 비슷한 장면이 양쪽에 섞이면 시험 문제를 미리 본 것과 같아서 점수가 부풀기 때문입니다. 이것이 실행 계획 문서의 "검증 전용 맵"입니다.

```python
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
```

```
python split_by_map.py
```

- **성공:** `{'train': 3020, 'val': 600}`처럼 두 숫자가 나옵니다. val이 0이면 VAL\_MAPS의 이름이 파일 이름 맨 앞과 다른 것입니다.
- 12-3처럼 사진과 txt를 같은 폴더에 둡니다. ultralytics는 사진 옆의 같은 이름 txt를 정답지로 읽습니다.

이제 2장에서 본 data.yaml을 C:/autonomous에 저장합니다.

```yaml
train: C:/autonomous/dataset/train
val: C:/autonomous/dataset/val
test:

nc: 8
names: ['Pedestrian', 'Rider', 'Car', 'Truck', 'Bus', 'Train', 'Motorcycle', 'Bicycle']
```

- 경로는 슬래시(/)로 적습니다. 역슬래시()는 yaml에서 오류가 날 수 있습니다.
- 나누기를 다시 했다면 dataset/train.cache, dataset/val.cache 파일을 지우고 학습하세요. 옛 목록을 기억한 파일입니다.

## 4단계: YOLOv8n 100 epoch 학습

12-2·12-3의 학습 코드(`epochs=30`)에서 epoch를 100으로 올리고, 결과가 다시 나오도록 시드를 고정하고, 결과 폴더 이름을 정했습니다.

```python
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
```

시작하기 전에 CARLA 창을 닫으세요. CARLA도 GPU를 쓰기 때문에 학습이 느려집니다. 그리고 Windows 설정의 전원에서 절전 모드를 "안 함"으로 바꿔 밤새 컴퓨터가 잠들지 않게 합니다.

```
python train_yolo.py
```

### 성공하면 화면이 이렇게 흘러갑니다

1. 환경 정보 한 줄(Ultralytics 버전, Python, torch, `CUDA:0 (NVIDIA GeForce RTX ...)`). 여기에 CPU라고 나오면 GPU를 못 쓰는 것이니 멈추고 0-3을 다시 보세요.
2. `YOLOv8n summary: 225 layers, ...` 모델 요약. 12-2의 yolov8.yaml 주석과 같은 숫자입니다.
3. `train: Scanning C:\autonomous\dataset\train... 3020 images, 0 backgrounds, 0 corrupt`. images 수가 3단계 숫자와 같아야 합니다.
4. epoch마다 진행 막대: `1/100  2.3G  1.62  2.41  1.05  57  640: 100%|████|`. 앞에서부터 epoch, GPU 메모리, box\_loss, cls\_loss, dfl\_loss입니다. 세 loss가 epoch마다 조금씩 줄면 잘 배우는 중입니다.
5. epoch마다 검증 한 줄: `all  600  4521  0.71  0.55  0.62  0.38`. 순서대로 사진 수, 상자 수, 정밀도(P), 재현율(R), mAP50, mAP50-95입니다.

첫 epoch가 몇 분 걸리는지 보고 전체 시간을 어림합니다. 3080 Ti에서 3,000장이면 epoch당 1분 안팎이라 100 epoch는 1\~1.5시간으로 보고 있습니다(추정).

### 01:00 규칙

- 01:00에 학습이 아직 돌고 있으면 창을 닫지 말고 그대로 두고 주무시면 됩니다.
- 학습 중에 runs/detect/carla\_y8n\_e100/results.png를 열면 loss와 mAP 그래프를 볼 수 있습니다.
- 같은 이름의 폴더가 이미 있으면 carla\_y8n\_e1002처럼 숫자가 붙습니다. 화면 맨 끝의 `Results saved to ...` 경로를 쓰세요.

### 끊겼을 때 이어서 학습하기

정전, 절전, 창 닫힘 등으로 멈췄다면 last.pt에서 이어갑니다.

```python
# resume_yolo.py
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("runs/detect/carla_y8n_e100/weights/last.pt")
    model.train(resume=True)
```

### 4단계에서 흔한 오류

- **CUDA out of memory:** batch=16을 8로 줄입니다.
- **페이징 파일이 너무 작습니다, BrokenPipeError, DataLoader worker 오류:** Windows에서 자주 납니다. workers=4를 2로, 그래도 나면 0으로 바꿉니다.
- **같은 오류가 끝없이 반복되며 프로그램이 여러 번 시작됨:** `if __name__ == '__main__':` 줄이 빠진 것입니다.
- **No labels found 또는 images 수가 0:** data.yaml 경로가 틀렸거나 txt가 사진 옆에 없습니다. 3단계 폴더를 열어 jpg와 txt가 짝으로 있는지 확인하세요.
- **data.yaml does not exist:** C:/autonomous가 아닌 다른 폴더에서 명령을 쳤습니다. `cd /d C:\autonomous` 후 다시 실행합니다.

### 토요일 09:00 확인 (계획의 09:00\~09:15)

학습이 끝나면 클래스별 표가 찍힙니다. 이 중 Pedestrian과 Car 줄의 mAP50을 적어 두세요. 보고서 결과 표의 첫 숫자입니다. 그리고 val 사진에 바로 돌려 상자를 눈으로 봅니다.

```
yolo predict model=runs/detect/carla_y8n_e100/weights/best.pt source=C:/autonomous/dataset/val conf=0.25
```

- **성공:** runs/detect/predict 폴더에 상자가 그려진 val 사진이 저장됩니다. 1-4에서 본 학습 전 결과와 나란히 놓으면 보고서 그림 하나가 됩니다.

## 5\~9단계 들어가기 전에: 추적 준비

토요일에는 YOLO가 찾은 상자들을 프레임 사이에서 이어 ID를 붙이고, CARLA 정답 ID와 비교해 점수를 매깁니다. 모든 파일은 금요일과 같은 C:/autonomous 폴더에 둡니다. collect\_sequences.py는 collect\_od.py의 함수를 가져다 쓰므로 두 파일이 같은 폴더에 있어야 합니다.

**진행 현황 (12/12 토 21:10):** 5·6단계, 7-1·7-2, 8단계와 8-1\~8-4, 추가 8-4b·8-3b가 끝났습니다. 남은 것은 9·9-1단계, 그림 만들기, 보고서입니다. 각 단계의 실제 결과는 그 단계 아래 "결과"에 적어 두었고, 단계 제목의 시간은 처음 계획한 시간입니다.

**추가 실험의 점수 파일:** eval\_mot.py를 --name 없이 돌리면 본 평가 파일(mot\_results.csv)을 덮어씁니다. 그래서 추가 실험은 모두 --name을 붙여 따로 저장합니다. 실수로 덮었다면 8단계(또는 8-2 마지막 줄)의 eval\_mot.py만 다시 돌리면 됩니다.

먼저 평가 도구 하나를 설치합니다.

```
pip install motmetrics
```

## 5단계: 추적용 시퀀스 10개 찍기

탐지용 사진은 20 tick마다 한 장씩 띄엄띄엄 찍었지만, 추적은 연속된 프레임이 필요합니다. 그래서 한 시퀀스에 600프레임(30초)을 빠짐없이 저장하고, 프레임마다 정답 상자와 정답 ID를 gt.txt에 적습니다.

- **맵:** Town02. 탐지 학습에 쓰지 않은 맵이라 추적 점수가 부풀지 않습니다.
- **조건:** 맑음 4, 비 3, 밤 3. 이름에 \_tune이 붙은 seq01(맑음)과 seq05(비)는 추적기 설정을 정할 때만 쓰고 점수에서는 뺍니다. 나머지 8개로만 평가합니다.
- **gt.txt 한 줄:** `프레임,ID,x,y,너비,높이,1,클래스,1` (MOT 형식, 픽셀 단위). ID는 instance camera의 개체 번호입니다.

```python
# collect_sequences.py : 추적 평가용 연속 프레임(사진)과 정답 gt.txt(MOT 형식)를 저장합니다.
# 1단계 collect_od.py의 함수를 그대로 가져다 씁니다(같은 폴더에 있어야 함).
import argparse, os, queue, random

import carla
import cv2
import numpy as np

from collect_od import COLORS, H, W, boxes_from_instance, get_image, load_world_with_retry, spawn_traffic

# (폴더 이름, 날씨, 시드). _tune이 붙은 2개는 추적기 설정을 정할 때만 쓰고 평가에서 뺍니다.
SEQS = [
    ('seq01_clear_tune', 'clear', 1), ('seq02_clear', 'clear', 2),
    ('seq03_clear', 'clear', 3), ('seq04_clear', 'clear', 4),
    ('seq05_rain_tune', 'rain', 5), ('seq06_rain', 'rain', 6), ('seq07_rain', 'rain', 7),
    ('seq08_night', 'night', 8), ('seq09_night', 'night', 9), ('seq10_night', 'night', 10),
]

def set_condition(world, cond):
    if cond == 'clear':
        world.set_weather(carla.WeatherParameters.ClearNoon)
    elif cond == 'rain':
        world.set_weather(carla.WeatherParameters.HardRainNoon)
    else:  # 밤: 해를 지평선 아래로 (버전과 상관없이 동작)
        world.set_weather(carla.WeatherParameters(cloudiness=10.0, sun_altitude_angle=-30.0))

def record(client, name, cond, seed, args):
    random.seed(seed)
    np.random.seed(seed)
    out_dir = os.path.join(args.out, name)
    img_dir = os.path.join(out_dir, 'img')
    os.makedirs(img_dir, exist_ok=True)

    world = load_world_with_retry(client, args.map)
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(seed)
    world.set_pedestrians_seed(seed)
    set_condition(world, cond)
    world.tick()

    vehicles, walkers, controllers, cams, ego = [], [], [], [], None
    try:
        vehicles, walkers, controllers = spawn_traffic(client, world, tm, args.vehicles, args.walkers)
        bp_lib = world.get_blueprint_library()
        ego_bp = (list(bp_lib.filter('vehicle.tesla.model3')) or list(bp_lib.filter('vehicle.*')))[0]
        spawn_points = world.get_map().get_spawn_points()
        while ego is None:
            ego = world.try_spawn_actor(ego_bp, random.choice(spawn_points))
        ego.set_autopilot(True, tm.get_port())
        if cond == 'night':  # 밤에는 전조등 켜기 (지원하지 않는 버전이면 건너뜀)
            try:
                ego.set_light_state(carla.VehicleLightState(carla.VehicleLightState.Position |
                                                            carla.VehicleLightState.LowBeam))
                for v in vehicles:
                    tm.update_vehicle_lights(v, True)
            except Exception:
                pass

        cam_tf = carla.Transform(carla.Location(x=0, z=2.4))
        rgb_q, ins_q = queue.Queue(), queue.Queue()
        for bp_name, q in (('sensor.camera.rgb', rgb_q), ('sensor.camera.instance_segmentation', ins_q)):
            bp = bp_lib.find(bp_name)
            bp.set_attribute('image_size_x', str(W))
            bp.set_attribute('image_size_y', str(H))
            cam = world.spawn_actor(bp, cam_tf, attach_to=ego)
            cam.listen(q.put)
            cams.append(cam)

        for _ in range(100):  # 5초 동안 자리 잡기
            frame = world.tick()
            get_image(rgb_q, frame)
            get_image(ins_q, frame)

        with open(os.path.join(out_dir, 'gt.txt'), 'w') as gt:
            for f in range(1, args.frames + 1):
                frame = world.tick()
                rgb = get_image(rgb_q, frame)
                ins = get_image(ins_q, frame)
                img = np.frombuffer(rgb.raw_data, dtype=np.uint8).reshape(H, W, 4)[:, :, :3].copy()
                cv2.imwrite(os.path.join(img_dir, f"{f:06d}.jpg"), img)
                for c, inst, x1, y1, x2, y2 in boxes_from_instance(ins):
                    tid = c * 100000 + inst  # 종류별로 겹치지 않는 정답 ID
                    gt.write(f"{f},{tid},{x1},{y1},{x2 - x1},{y2 - y1},1,{c},1\n")
                    if args.show:
                        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[c], 2)
                        cv2.putText(img, str(inst), (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[c], 1)
                if args.show:
                    cv2.imshow('sequence', img)
                    cv2.waitKey(1)
                if f % 100 == 0:
                    print(f"{name}: frame {f}/{args.frames}")
    finally:
        world.apply_settings(original)
        tm.set_synchronous_mode(False)
        for c in controllers:
            c.stop()
        for cam in cams:
            cam.stop()
        actors = cams + ([ego] if ego else []) + vehicles + controllers + walkers
        client.apply_batch([carla.command.DestroyActor(x) for x in actors])
        cv2.destroyAllWindows()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--map', default='Town02_Opt')            # 학습에 안 쓴 검증 맵
    ap.add_argument('--out', default='C:/autonomous/seqs')
    ap.add_argument('--frames', type=int, default=600)        # 600프레임 = 30초
    ap.add_argument('--vehicles', type=int, default=40)
    ap.add_argument('--walkers', type=int, default=120)
    ap.add_argument('--only', default='')                     # 예: --only seq01 (하나만 다시 찍기)
    ap.add_argument('--show', action='store_true')
    args = ap.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    for name, cond, seed in SEQS:
        if args.only and not name.startswith(args.only):
            continue
        print(f"=== {name} ({cond}) ===")
        record(client, name, cond, seed, args)

if __name__ == '__main__':
    main()
```

먼저 하나만 화면으로 보며 찍어 정답 ID가 제대로 붙는지 확인합니다.

```
python collect_sequences.py --only seq01 --show
```

- **꼭 볼 것:** 같은 보행자 위의 숫자가 프레임이 바뀌어도 그대로인지 확인합니다. 이 숫자가 추적 평가의 정답이라, 숫자가 계속 바뀌면 평가 전체가 틀어집니다. 바뀐다면 여기서 멈추고 알려 주세요.
- 괜찮으면 나머지를 한 번에 찍습니다. 시퀀스 하나가 2\~3분이라 10개면 30분 안팎입니다(추정).

```
python collect_sequences.py
```

- **성공:** C:/autonomous/seqs 아래 폴더 10개, 각 폴더에 img(사진 600장)와 gt.txt가 생깁니다.
- 맵 이름이 Town02로만 되어 있다면 `--map Town02`를 붙입니다(0-4 목록 기준).

## 6단계: ByteTrack 기준선, 최소 결과 확보

먼저 탐지를 한 번만 돌려 저장해 둡니다. 이후 모든 추적기가 이 같은 탐지를 받으므로, 점수 차이는 오직 추적기 차이가 됩니다.

```python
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
```

그다음 ultralytics에 들어 있는 ByteTrack을 그대로 돌립니다. 직접 만든 추적기가 잘 안 되더라도 이 결과로 보고서를 쓸 수 있습니다.

```python
# run_bytetrack.py : ultralytics에 들어 있는 ByteTrack(또는 BoT-SORT)으로 기준선을 만듭니다.
#   python run_bytetrack.py                                   (기본 ByteTrack → results/bytetrack_yolo)
#   python run_bytetrack.py --cfg bytetrack --high 0.5 --buffer 60 --seqs tune --name bt_h50_b60
#   python run_bytetrack.py --cfg botsort --name botsort_yolo  (카메라 움직임 보정이 들어간 BoT-SORT)
# --high: 이 확신도 이상인 탐지로 먼저 짝짓고 새 트랙을 시작함(내 추적기의 det-thr에 해당)
# --buffer: 안 보여도 트랙을 기억하는 프레임 수(내 추적기의 max-age에 해당)
import argparse, glob, os, re
import ultralytics
from ultralytics import YOLO

SEQ_ROOT = 'C:/autonomous/seqs'
WEIGHTS = 'runs/detect/carla_y8n_e100/weights/best.pt'
RES_ROOT = 'C:/autonomous/results'

def make_cfg(kind, high, buffer, name):
    """ultralytics 기본 설정 파일을 글자 그대로 읽어 세 줄의 값만 바꾼 새 설정 파일을 만듭니다.
    (yaml 모듈 없이 동작하도록, 'key: value' 줄을 직접 고칩니다.)"""
    src = os.path.join(os.path.dirname(ultralytics.__file__), 'cfg', 'trackers', f'{kind}.yaml')
    text = open(src, encoding='utf-8').read()
    new_vals = {}
    if high is not None:
        new_vals['track_high_thresh'] = high
        new_vals['new_track_thresh'] = high
    if buffer is not None:
        new_vals['track_buffer'] = buffer
    for key, val in new_vals.items():
        text, n = re.subn(rf'^({key}\s*:\s*)[^#\n]*', rf'\g<1>{val} ', text, flags=re.M)
        if n != 1:
            raise SystemExit(f'{src} 에서 {key} 줄을 찾지 못했습니다')
    os.makedirs(os.path.join(RES_ROOT, 'tracker_cfg'), exist_ok=True)
    path = os.path.join(RES_ROOT, 'tracker_cfg', f'{name}.yaml')
    open(path, 'w', encoding='utf-8').write(text)
    shown = {}
    for key in ('tracker_type', 'track_high_thresh', 'new_track_thresh', 'track_buffer'):
        m = re.search(rf'^{key}\s*:\s*([^#\n]*)', text, flags=re.M)
        shown[key] = m.group(1).strip() if m else None
    print('tracker cfg:', shown)
    return path

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', choices=['bytetrack', 'botsort'], default='bytetrack')
    ap.add_argument('--high', type=float, default=None)   # 안 주면 ultralytics 기본값 0.25
    ap.add_argument('--buffer', type=int, default=None)   # 안 주면 ultralytics 기본값 30
    ap.add_argument('--seqs', default='')                 # 예: --seqs tune (조정용 2개만)
    ap.add_argument('--name', default='')                 # 결과 폴더 이름 (기본: bytetrack_yolo 또는 botsort_yolo)
    args = ap.parse_args()

    name = args.name or f'{args.cfg}_yolo'
    out = os.path.join(RES_ROOT, name)
    os.makedirs(out, exist_ok=True)
    tracker = make_cfg(args.cfg, args.high, args.buffer, name)
    for seq in sorted(os.listdir(SEQ_ROOT)):
        if args.seqs and args.seqs not in seq:
            continue
        model = YOLO(WEIGHTS)                  # 시퀀스마다 새로 불러 추적 기억을 지움
        frames = sorted(glob.glob(os.path.join(SEQ_ROOT, seq, 'img', '*.jpg')))
        with open(os.path.join(out, f'{seq}.txt'), 'w') as f:
            for i, path in enumerate(frames, start=1):
                r = model.track(path, persist=True, tracker=tracker, classes=[0, 2], verbose=False)[0]
                if r.boxes.id is None:         # 이 프레임에 확정된 트랙이 없음
                    continue
                for (x1, y1, x2, y2), tid, conf, cls in zip(r.boxes.xyxy.tolist(), r.boxes.id.tolist(),
                                                           r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    f.write(f"{i},{int(tid)},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{conf:.3f},{int(cls)},1\n")
        print(seq, 'done')
    print('saved to', out)
```

점수를 매기는 코드입니다. MOTA는 놓침·헛탐지·ID 바뀜을 모두 합친 점수이고, IDF1은 ID를 얼마나 오래 제대로 유지했는지, IDSW는 ID가 바뀐 횟수입니다(13-2).

```python
# eval_mot.py : 결과 폴더들을 정답과 비교해 MOTA, IDF1, ID switch를 계산합니다(motmetrics).
#   python eval_mot.py bytetrack_yolo sort_yolo iou_yolo sort_gt iou_gt      (평가용 8개)
#   python eval_mot.py --tune sort_yolo_age10 sort_yolo_age30                (조정용 2개만)
#   python eval_mot.py --name maxage_eval sort_yolo_age10 sort_yolo           (결과 파일 이름을 따로 줌)
#   --name을 주지 않으면 mot_results.csv(--tune이면 mot_tune.csv)를 덮어씁니다.
import collections, csv, os, sys
import motmetrics as mm
import numpy as np

SEQ_ROOT = 'C:/autonomous/seqs'
RES_ROOT = 'C:/autonomous/results'
CLASSES = {0: 'Pedestrian', 2: 'Car'}
MIN_H = 15            # 높이 15픽셀보다 작은 상자는 정답·결과 모두에서 뺌(너무 작아 판단 불가)

def iou_dist(g, h):
    """정답·결과 상자(x,y,w,h) 사이 거리 = 1 - IoU. IoU 0.5 미만은 짝 불가(nan).
    motmetrics의 iou_matrix는 NumPy 2에서 오류가 나서 직접 계산합니다."""
    if len(g) == 0 or len(h) == 0:
        return np.empty((len(g), len(h)))
    g, h = np.array(g, float), np.array(h, float)
    g[:, 2:] += g[:, :2]
    h[:, 2:] += h[:, :2]
    iw = np.clip(np.minimum(g[:, None, 2], h[None, :, 2]) - np.maximum(g[:, None, 0], h[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(g[:, None, 3], h[None, :, 3]) - np.maximum(g[:, None, 1], h[None, :, 1]), 0, None)
    inter = iw * ih
    area_g = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    area_h = (h[:, 2] - h[:, 0]) * (h[:, 3] - h[:, 1])
    iou = inter / (area_g[:, None] + area_h[None, :] - inter)
    d = 1 - iou
    d[iou < 0.5] = np.nan
    return d

def load(path):
    d = collections.defaultdict(lambda: collections.defaultdict(list))  # d[cls][frame] = [(id, x,y,w,h)]
    if not os.path.exists(path):
        return d
    for line in open(path):
        p = line.strip().split(',')
        f, tid, x, y, w, h, cls = int(p[0]), int(float(p[1])), *map(float, p[2:6]), int(float(p[7]))
        if cls in CLASSES and h >= MIN_H:
            d[cls][f].append((tid, x, y, w, h))
    return d

def evaluate(method, seq):
    gt = load(os.path.join(SEQ_ROOT, seq, 'gt.txt'))
    hyp = load(os.path.join(RES_ROOT, method, f'{seq}.txt'))
    n_frames = len(os.listdir(os.path.join(SEQ_ROOT, seq, 'img')))
    rows = {}
    for cls, name in CLASSES.items():
        acc = mm.MOTAccumulator(auto_id=True)
        for f in range(1, n_frames + 1):
            g, h = gt[cls].get(f, []), hyp[cls].get(f, [])
            dist = iou_dist([b[1:] for b in g], [b[1:] for b in h])
            acc.update([b[0] for b in g], [b[0] for b in h], dist)
        s = mm.metrics.create().compute(acc, metrics=['mota', 'idf1', 'num_switches',
                                                       'num_false_positives', 'num_misses', 'num_objects', 'idtp', 'idfp', 'idfn'])
        rows[name] = s.iloc[0].to_dict()
    return rows

if __name__ == '__main__':
    args = sys.argv[1:]
    out_name = None
    if '--name' in args:                      # 추가 실험은 이름을 따로 줘서 본 평가 CSV를 덮어쓰지 않음
        i = args.index('--name')
        out_name = args[i + 1]
        del args[i:i + 2]
    tune = '--tune' in args
    methods = [a for a in args if a != '--tune']
    # 평가 때는 조정용 시퀀스를 빼고, --tune일 때는 조정용만 씀 (설정을 고른 데이터로 점수를 매기지 않기 위해)
    seqs = sorted(s for s in os.listdir(SEQ_ROOT) if ('tune' in s) == tune)
    # 결과 파일이 없는 방법이 있으면 0점으로 채우지 않고 멈춥니다(앞 단계가 실패했다는 뜻).
    missing = [(m, s) for m in methods for s in seqs if not os.path.exists(os.path.join(RES_ROOT, m, f'{s}.txt'))]
    if missing:
        for m, s in missing:
            print(f'결과 파일 없음: results/{m}/{s}.txt')
        sys.exit('앞 단계(추적 실행)가 끝나지 않았습니다. 위 파일을 만든 뒤 다시 실행하세요. CSV는 쓰지 않았습니다.')
    out = []
    for m in methods:
        for seq in seqs:
            for name, r in evaluate(m, seq).items():
                cond = seq.split('_')[1]
                out.append([m, seq, cond, name, r['mota'], r['idf1'], int(r['num_switches']),
                            int(r['num_false_positives']), int(r['num_misses']), int(r['num_objects']), int(r['idtp']), int(r['idfp']), int(r['idfn'])])
    csv_path = os.path.join(RES_ROOT, (out_name or ('mot_tune' if tune else 'mot_results')) + '.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'seq', 'condition', 'class', 'MOTA', 'IDF1', 'IDSW', 'FP', 'FN', 'GT',
                    'IDTP', 'IDFP', 'IDFN'])
        w.writerows(out)

    # 조건별 점수는 영상들의 프레임을 모두 합쳐서 계산합니다(CLEAR MOT의 표준 방식).
    # 영상별 MOTA를 그냥 평균하면, 정답이 몇십 개뿐인 영상 하나가 평균을 크게 흔들기 때문입니다.
    def pooled(sel):
        fp, fn, sw, gt = (sum(r[i] for r in sel) for i in (7, 8, 6, 9))
        idtp, idfp, idfn = (sum(r[i] for r in sel) for i in (10, 11, 12))
        mota = 1 - (fp + fn + sw) / gt if gt else float('nan')
        idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if idtp + idfp + idfn else float('nan')
        return mota, idf1, sw, gt

    conds = ('clear', 'rain', 'night', 'all')
    summary = []
    print(f"{'method':<16}{'class':<11}{'cond':<7}{'MOTA':>8}{'IDF1':>8}{'IDSW':>7}{'GT':>8}   seq MOTA range")
    for m in methods:
        for name in CLASSES.values():
            for cond in conds:
                sel = [r for r in out if r[0] == m and r[3] == name and (cond == 'all' or r[2] == cond)]
                if not sel:
                    continue
                mota, idf1, sw, gt = pooled(sel)
                lo, hi = min(r[4] for r in sel), max(r[4] for r in sel)
                summary.append([m, name, cond, round(mota, 3), round(idf1, 3), sw, gt])
                print(f"{m:<16}{name:<11}{cond:<7}{mota:>8.3f}{idf1:>8.3f}{sw:>7}{gt:>8}   {lo:.2f} ~ {hi:.2f}")
    sum_path = csv_path.replace('.csv', '_summary.csv')
    with open(sum_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'class', 'condition', 'MOTA', 'IDF1', 'IDSW', 'GT'])
        w.writerows(summary)
    print('CSV:', csv_path)
    print('CSV:', sum_path)
```

```
python cache_detections.py
python run_bytetrack.py
python eval_mot.py bytetrack_yolo
```

- **성공:** 조건(clear, rain, night)과 클래스별로 `MOTA 평균±표준편차, IDF1 평균±표준편차, IDSW 합계` 표가 찍히고 results/mot\_results.csv가 생깁니다. 여기까지 되면 최소 결과가 확보된 것입니다(계획의 12:45 기준).

## 7단계: 추적기 직접 만들기와 설정 정하기

보고서의 "본인 노력에 의한 개선" 부분입니다. 13-1·13-2의 SORT 이론을 그대로 코드로 옮긴 것이라 한 줄씩 읽어 보시길 권합니다. 비유하면 이렇습니다.

- **칼만 필터 (예측):** 외야수가 공이 날아오는 속도를 보고 떨어질 자리로 미리 가 있는 것과 같습니다. 각 트랙은 지금 위치와 속도로 다음 프레임 위치를 예상합니다. 그래서 사람이 잠깐 가려졌다 나와도 예상 자리 근처라 같은 ID로 이어집니다.
- **헝가리안 매칭 (짝짓기):** 예상 상자들과 새 탐지 상자들의 겹침(IoU) 표를 만들고, 겹침 합이 가장 큰 짝을 한 번에 고릅니다(scipy의 linear\_sum\_assignment).
- **max\_age와 min\_hits:** max\_age는 안 보여도 ID를 기억하는 프레임 수, min\_hits는 누적으로 몇 번 매칭돼야 진짜로 인정할지입니다(연속일 필요는 없음).
- **IoU 추적기 (비교용):** 같은 코드에서 예측을 끄면(use\_kalman=False) 지난 프레임 상자와 겹치는 것만 잇는 단순한 추적기가 됩니다. 두 추적기의 차이가 곧 "예측을 넣은 효과"입니다.

```python
# sort_tracker.py : 칼만 필터 + 헝가리안 매칭으로 만든 SORT 방식 다중 객체 추적기 (13-1·13-2 이론 구현)
# use_kalman=False로 만들면 움직임 예측 없이 "지난 프레임 상자와 겹치는 것"만 잇는 IoU 추적기가 됩니다.
import numpy as np
from scipy.optimize import linear_sum_assignment

def iou_matrix(a, b):
    """a: N×4, b: M×4 (x1,y1,x2,y2) → N×M IoU"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float)[:, None, :], np.asarray(b, float)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-9)

class Track:
    """물체 하나의 기록. 상태 = [중심x, 중심y, 너비, 높이, 각각의 속도 4개] (등속 모델)"""
    next_id = 1

    def __init__(self, box, cls, use_kalman):
        x1, y1, x2, y2 = box
        self.x = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0, 0, 0, 0], float)
        self.P = np.diag([10, 10, 10, 10, 1000, 1000, 1000, 1000]).astype(float)  # 처음엔 속도를 모름
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)                       # 다음 위치 = 지금 위치 + 속도
        self.Hm = np.eye(4, 8)                           # 우리가 보는 것은 위치·크기 4개뿐
        self.Q = np.diag([1, 1, 1, 1, 0.01, 0.01, 0.01, 0.01])  # 움직임의 불확실성
        self.R = np.diag([1, 1, 10, 10])                 # 탐지 상자의 흔들림
        self.cls = cls
        self.use_kalman = use_kalman
        self.id = Track.next_id
        Track.next_id += 1
        self.hits = 1                 # 지금까지 매칭된 횟수
        self.time_since_update = 0    # 마지막 매칭 뒤 지난 프레임 수

    def predict(self):
        if self.use_kalman:
            self.x = self.F @ self.x
            self.P = self.F @ self.P @ self.F.T + self.Q
            self.x[2:4] = np.maximum(self.x[2:4], 1)
        self.time_since_update += 1
        return self.box()

    def update(self, box):
        x1, y1, x2, y2 = box
        z = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
        if self.use_kalman:
            y = z - self.Hm @ self.x
            S = self.Hm @ self.P @ self.Hm.T + self.R
            K = self.P @ self.Hm.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            self.P = (np.eye(8) - K @ self.Hm) @ self.P
        else:
            self.x[:4] = z
        self.hits += 1
        self.time_since_update = 0

    def box(self):
        cx, cy, w, h = self.x[:4]
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]

class Tracker:
    def __init__(self, max_age=30, min_hits=3, iou_thr=0.3, det_thr=0.3, use_kalman=True):
        self.max_age = max_age        # 이 프레임 수만큼 안 보여도 ID를 기억 (20fps에서 30 = 1.5초)
        self.min_hits = min_hits      # 누적으로 이만큼 매칭돼야 결과로 내보냄(잡음 거르기, 연속일 필요는 없음)
        self.iou_thr = iou_thr        # 이보다 덜 겹치면 같은 물체로 보지 않음
        self.det_thr = det_thr        # 확신도가 이보다 낮은 탐지는 버림
        self.use_kalman = use_kalman
        self.tracks = []
        Track.next_id = 1

    def update(self, dets):
        """dets: [[x1, y1, x2, y2, conf, cls], ...] → [[x1, y1, x2, y2, id, cls], ...]"""
        dets = [d for d in dets if d[4] >= self.det_thr]
        preds = [t.predict() for t in self.tracks]                      # 1) 모든 트랙의 다음 위치 예측
        iou = iou_matrix(preds, [d[:4] for d in dets])                  # 2) 예측과 탐지가 얼마나 겹치나
        for i, t in enumerate(self.tracks):                             #    종류가 다르면 짝짓지 않음
            for j, d in enumerate(dets):
                if t.cls != int(d[5]):
                    iou[i, j] = 0
        matched_t, matched_d = set(), set()
        if iou.size:
            rows, cols = linear_sum_assignment(-iou)                    # 3) 헝가리안: 겹침 합이 최대인 짝
            for r, c in zip(rows, cols):
                if iou[r, c] >= self.iou_thr:
                    self.tracks[r].update(dets[c][:4])
                    matched_t.add(r)
                    matched_d.add(c)
        for j, d in enumerate(dets):                                    # 4) 짝 없는 탐지 = 새 물체
            if j not in matched_d:
                self.tracks.append(Track(d[:4], int(d[5]), self.use_kalman))
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]  # 5) 오래 안 보이면 삭제
        return [t.box() + [t.id, t.cls] for t in self.tracks
                if t.time_since_update == 0 and t.hits >= self.min_hits]
```

이 추적기에 저장해 둔 탐지(또는 정답 상자)를 넣는 실행 파일입니다.

```python
# run_tracker.py : 저장해 둔 탐지(또는 정답 상자)를 직접 만든 추적기에 넣어 결과를 MOT 형식으로 저장합니다.
#   python run_tracker.py --tracker sort --input yolo
#   python run_tracker.py --tracker iou  --input gt      (정답 상자를 넣으면 순수한 추적 실력만 봄)
#   python run_tracker.py --det-dir dets_y26 --tag _y26  (YOLO26n 탐지로 추적)
import argparse, collections, glob, os
from sort_tracker import Tracker

SEQ_ROOT = 'C:/autonomous/seqs'
DET_BASE = 'C:/autonomous'
OUT_ROOT = 'C:/autonomous/results'

def load_dets(seq, source, det_dir='dets'):
    per_frame = collections.defaultdict(list)
    if source == 'yolo':
        for line in open(os.path.join(DET_BASE, det_dir, f'{seq}.txt')):
            f, x1, y1, x2, y2, conf, cls = line.strip().split(',')
            per_frame[int(f)].append([float(x1), float(y1), float(x2), float(y2), float(conf), int(cls)])
    else:  # 정답 상자를 확신도 1인 탐지처럼 넣음
        for line in open(os.path.join(SEQ_ROOT, seq, 'gt.txt')):
            f, _, x, y, w, h, _, cls, _ = line.strip().split(',')
            x, y, w, h = float(x), float(y), float(w), float(h)
            per_frame[int(f)].append([x, y, x + w, y + h, 1.0, int(cls)])
    return per_frame

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracker', choices=['sort', 'iou'], default='sort')
    ap.add_argument('--input', choices=['yolo', 'gt'], default='yolo')
    ap.add_argument('--max-age', type=int, default=30)
    ap.add_argument('--min-hits', type=int, default=3)
    ap.add_argument('--iou-thr', type=float, default=0.3)
    ap.add_argument('--det-thr', type=float, default=0.3)
    ap.add_argument('--seqs', default='')          # 예: --seqs tune (조정용 2개만)
    ap.add_argument('--tag', default='')           # 결과 폴더 이름 뒤에 붙일 말 (예: _age60)
    ap.add_argument('--det-dir', default='dets')   # 탐지 캐시 폴더 (예: dets_y26)
    args = ap.parse_args()

    out_dir = os.path.join(OUT_ROOT, f'{args.tracker}_{args.input}{args.tag}')
    os.makedirs(out_dir, exist_ok=True)
    for seq in sorted(os.listdir(SEQ_ROOT)):
        if args.seqs and args.seqs not in seq:
            continue
        n_frames = len(glob.glob(os.path.join(SEQ_ROOT, seq, 'img', '*.jpg')))
        dets = load_dets(seq, args.input, args.det_dir)
        trk = Tracker(args.max_age, args.min_hits, args.iou_thr, args.det_thr, use_kalman=(args.tracker == 'sort'))
        with open(os.path.join(out_dir, f'{seq}.txt'), 'w') as f:
            for fr in range(1, n_frames + 1):
                for x1, y1, x2, y2, tid, cls in trk.update(dets.get(fr, [])):
                    f.write(f"{fr},{tid},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},1,{cls},1\n")
        print(seq, 'done')
    print('saved to', out_dir)
```

설정은 조정용 2개(seq01, seq05)로만 정합니다. 7-1에서 det\_thr(0.3·0.5)와 max\_age(10·30·60)를 함께 바꿔 6가지 조합을 비교하고, 7-2에서 나머지 두 값(min\_hits, IoU 임계값)을 하나씩 바꿔 봅니다. 고르는 기준은 all 줄의 IDF1이고, 비슷하면 MOTA를 봅니다.

```
python run_tracker.py --tracker sort --seqs tune --det-thr 0.3 --max-age 10 --tag _d30_a10
python run_tracker.py --tracker sort --seqs tune --det-thr 0.3 --max-age 30 --tag _d30_a30
python run_tracker.py --tracker sort --seqs tune --det-thr 0.3 --max-age 60 --tag _d30_a60
python run_tracker.py --tracker sort --seqs tune --det-thr 0.5 --max-age 10 --tag _d50_a10
python run_tracker.py --tracker sort --seqs tune --det-thr 0.5 --max-age 30 --tag _d50_a30
python run_tracker.py --tracker sort --seqs tune --det-thr 0.5 --max-age 60 --tag _d50_a60
python eval_mot.py --tune sort_yolo_d30_a10 sort_yolo_d30_a30 sort_yolo_d30_a60 sort_yolo_d50_a10 sort_yolo_d50_a30 sort_yolo_d50_a60
```

- 고른 값과 그 이유(조정용 점수)를 메모해 두세요. 보고서의 실험 설정에 그대로 씁니다.
- 고른 값이 기본값과 다르면 run\_tracker.py의 default를 그 값으로 바꿔 둡니다. 8단계가 그 값으로 돕니다.

**7-1 결과 (12/12, 조정용 2개, all 줄):**

| det\_thr | max\_age | 보행자 MOTA | 보행자 IDF1 | 승용차 MOTA | 승용차 IDF1 |
| --- | --- | --- | --- | --- | --- |
| 0.3 | 10 | 0.191 | 0.352 | 0.535 | 0.593 |
| 0.3 | 30 | 0.201 | 0.374 | 0.541 | 0.626 |
| 0.3 | 60 | 0.200 | 0.374 | 0.541 | 0.627 |
| 0.5 | 10 | 0.216 | 0.325 | 0.559 | 0.580 |
| 0.5 | 30 | 0.212 | 0.317 | 0.564 | 0.577 |
| 0.5 | 60 | 0.204 | 0.307 | 0.561 | 0.557 |

- **고른 값:** det\_thr 0.3, max\_age 30. run\_tracker.py의 기본값과 같아 코드는 그대로 둡니다.
- **이유:** 0.5는 헛탐지가 줄어 MOTA가 조금 높지만, 상자가 자주 끊겨 IDF1이 확실히 낮습니다(보행자 0.37 → 0.32). max\_age는 10 → 30에서 IDF1이 오르고 60에서는 그대로입니다.
- **주의:** 맑음 승용차 줄은 조정용 정답이 147개뿐이라 흔들리므로 판단에서 비중을 낮춥니다.

### 7-2: min\_hits와 IoU 임계값 (조정용 2개, 약 5분)

7-1에서 고른 값(det\_thr 0.3, max\_age 30)은 그대로 두고 한 번에 하나만 바꿉니다. min\_hits는 누적으로 몇 번 매칭돼야 결과로 내보낼지, IoU 임계값은 예측 상자와 새 탐지가 얼마나 겹쳐야 같은 물체로 볼지입니다.

```
python run_tracker.py --tracker sort --seqs tune --min-hits 1 --tag _h1
python run_tracker.py --tracker sort --seqs tune --min-hits 3 --tag _h3
python run_tracker.py --tracker sort --seqs tune --min-hits 5 --tag _h5
python run_tracker.py --tracker sort --seqs tune --iou-thr 0.2 --tag _i20
python run_tracker.py --tracker sort --seqs tune --iou-thr 0.5 --tag _i50
python eval_mot.py --tune --name tune_hits_iou sort_yolo_h1 sort_yolo_h3 sort_yolo_h5 sort_yolo_i20 sort_yolo_i50
```

- **기준:** \_h3이 지금 기본값(min\_hits 3, IoU 0.3)입니다. 다른 값이 \_h3보다 all IDF1이 뚜렷이 높을 때만 바꿉니다.
- **바꿀 때:** run\_tracker.py의 default를 고친 뒤 8단계를 다시 돌립니다(1분 안팎). 그대로면 8단계 결과를 그대로 씁니다.

**결과 (12/12 토 13:20, 조정용 2개, all 줄):**

| 설정 | 보행자 MOTA | 보행자 IDF1 | 보행자 IDSW | 승용차 MOTA | 승용차 IDF1 | 승용차 IDSW |
| --- | --- | --- | --- | --- | --- | --- |
| min\_hits 1 | 0.186 | 0.368 | 65 | 0.503 | 0.613 | 19 |
| min\_hits 3, IoU 0.3 (기본값) | 0.201 | 0.374 | 16 | 0.541 | 0.626 | 12 |
| min\_hits 5 | 0.194 | 0.371 | 16 | 0.545 | 0.627 | 9 |
| IoU 0.2 | 0.203 | 0.378 | 15 | 0.527 | 0.635 | 7 |
| IoU 0.5 | 0.177 | 0.284 | 25 | 0.524 | 0.558 | 20 |

- **선택:** 기본값(min\_hits 3, IoU 0.3)을 그대로 둡니다. IoU 0.2가 IDF1은 조금 높지만(보행자 +0.004, 승용차 +0.009) 뚜렷하지 않고, 승용차 MOTA는 0.014 낮습니다. 그래서 8단계와 8-1을 다시 돌리지 않습니다.
- **min\_hits 1:** 한 번만 잡혀도 트랙을 내보내 잘못된 트랙이 늘고, 보행자 ID 바뀜이 16 → 65로 늘었습니다.
- **IoU 0.5:** 너무 깐깐해서 움직이는 보행자를 다른 물체로 보고 새 ID를 붙입니다(보행자 IDF1 0.374 → 0.284). 보고서에 "IoU 임계값이 크면 ID가 끊긴다"는 예로 씁니다.
- **확인 (1분):** 8-1처럼 IoU 0.2도 평가용 8개에서 확인만 해 둡니다. 결과가 달라도 값은 바꾸지 않고 차이를 적습니다.

```
python run_tracker.py --tracker sort --input yolo --iou-thr 0.2 --tag _i20
python eval_mot.py --name iou_eval sort_yolo sort_yolo_i20
```

**확인 결과 (12/12 토 13:22, 평가용 8개, all 줄):** IoU 0.2가 모든 지표에서 조금 낫습니다. 보행자 MOTA 0.329 → 0.332, IDF1 0.439 → 0.448, ID 바뀜 80 → 73이고, 승용차 MOTA 0.596 → 0.600, IDF1 0.722 → 0.737, ID 바뀜 23 → 13입니다. 비 영상의 승용차 ID 바뀜은 11 → 4로 줄었습니다. 그래도 평가용 결과를 보고 값을 바꾸면 평가용에 맞춘 것이 되므로, 본 결과는 0.3으로 두고 보고서에 "IoU 0.2가 평가용에서 조금 더 나았다(특히 승용차 ID 바뀜)"고 한 줄 적습니다.

## 8단계: 본 평가

평가용 8개 시퀀스에서 추적기와 입력을 바꿔 가며 돌립니다. 정답 상자를 넣은 결과(\_gt)는 "탐지가 완벽하다면"의 점수라, YOLO 입력 점수와의 차이가 곧 탐지 오류의 몫입니다. ByteTrack은 ultralytics 안에서 자기 탐지만 받으므로 YOLO 입력 결과만 있습니다.

```
python run_tracker.py --tracker sort --input yolo
python run_tracker.py --tracker iou --input yolo
python run_tracker.py --tracker sort --input gt
python run_tracker.py --tracker iou --input gt
python eval_mot.py bytetrack_yolo sort_yolo iou_yolo sort_gt iou_gt
```

- **성공:** 추적기 5가지 × 클래스 2개 × 조건 3개 표가 찍히고, results/mot\_results.csv에 시퀀스별 값이 모두 저장됩니다. 이 CSV가 보고서 결과 표와 그림의 원본입니다.
- **보는 법:** sort\_yolo의 IDSW가 iou\_yolo보다 적으면 예측(칼만 필터)이 ID 유지에 도움이 된 것입니다. night 줄의 MOTA가 clear보다 많이 낮다면 탐지가 어두운 곳에서 약하다는 뜻이고, \_gt 결과와 비교하면 확인할 수 있습니다.

**결과 (12/12, 평가용 8개, all 줄):**

| 방법 | 보행자 MOTA | 보행자 IDF1 | 보행자 IDSW | 승용차 MOTA | 승용차 IDF1 | 승용차 IDSW |
| --- | --- | --- | --- | --- | --- | --- |
| bytetrack\_yolo | 0.313 | 0.405 | 87 | 0.529 | 0.689 | 27 |
| sort\_yolo | 0.329 | 0.439 | 80 | 0.596 | 0.722 | 23 |
| iou\_yolo | 0.310 | 0.381 | 124 | 0.597 | 0.722 | 28 |
| sort\_gt | 0.904 | 0.729 | 126 | 0.927 | 0.882 | 49 |
| iou\_gt | 0.891 | 0.686 | 256 | 0.943 | 0.910 | 46 |

- **SORT vs ByteTrack:** 직접 만든 SORT가 두 클래스 모두 높습니다. 다만 ByteTrack은 기본 설정이었습니다. 8-2에서 같은 조건으로 조정해 다시 비교한 결과, 조정한 BoT-SORT가 가장 좋았습니다(8-2의 최종 결과 참고).
- **칼만 필터의 효과:** 보행자에서 큽니다(ID 바뀜 124 → 80, 정답 상자 입력에서는 256 → 126). 승용차는 차이가 거의 없습니다.
- **병목은 탐지:** 정답 상자를 넣으면 보행자 MOTA가 0.33 → 0.90입니다.
- **조건별 약점:** 비는 보행자(YOLO 0.12, 정답 상자 0.91), 밤은 승용차(0.17, 0.88)를 크게 떨어뜨립니다. 8-4에서 탐지 재현율로 확인합니다.
- **seq02\_clear:** 맑음 승용차의 영상별 MOTA가 음수까지 내려가는 것은 소방차 뒤를 따라가는 이 영상(승용차 정답 82개) 때문이고, 합산 점수에는 영향이 작습니다. 다시 찍지 않고 한계 사례로 씁니다.

### 8-1단계: max\_age를 평가용에서 확인 (약 2분)

7-1에서 조정용으로 고른 30이 평가용 8개에서도 맞는 값인지 확인만 합니다. 여기서 값을 다시 고르지는 않습니다. 결과는 maxage\_eval.csv로 따로 저장합니다.

```
python run_tracker.py --tracker sort --input yolo --max-age 10 --tag _age10
python run_tracker.py --tracker sort --input yolo --max-age 60 --tag _age60
python eval_mot.py --name maxage_eval sort_yolo_age10 sort_yolo sort_yolo_age60
```

- **보는 법:** 7-1처럼 10 → 30에서 IDF1이 오르고 60에서 비슷하면 "조정용에서 고른 값이 평가용에서도 맞았다"고 씁니다. 다르게 나와도 값은 바꾸지 않고 그 차이를 보고서에 적습니다.

**결과 (12/12 토 13:10, 평가용 8개 합산):**

| max\_age | 보행자 MOTA | 보행자 IDF1 | 보행자 IDSW | 승용차 MOTA | 승용차 IDF1 | 승용차 IDSW |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.329 | 0.438 | 84 | 0.598 | 0.720 | 23 |
| 30 (선택값) | 0.329 | 0.439 | 80 | 0.596 | 0.722 | 23 |
| 60 | 0.329 | 0.449 | 79 | 0.594 | 0.721 | 24 |

- **해석:** MOTA는 세 값이 같고, 보행자 IDF1만 60에서 0.01 높습니다. 조정용에서도 30과 60이 거의 같았으므로(보행자 0.374 대 0.374) 두 결과가 맞습니다. 값은 30을 유지하고, "max\_age는 30 이상에서 결과에 거의 영향이 없다"고 보고서에 씁니다.
- **주의:** 처음 실행 때 --name 없이 평가해 mot\_results.csv가 이 표로 덮어써졌습니다. 새 eval\_mot.py로 `python eval_mot.py --name maxage_eval sort_yolo_age10 sort_yolo sort_yolo_age60`을 다시 돌려 maxage\_eval.csv를 만들고, 8단계 평가 명령도 다시 돌려 mot\_results.csv를 되돌립니다.

### 8-2단계: ByteTrack·BoT-SORT도 조정해 다시 비교 (약 20분, GPU 사용)

8단계의 ByteTrack은 기본 설정이었고 내 SORT만 조정했으므로 비교가 공정하지 않습니다. ByteTrack에도 같은 기회를 줍니다. --high는 내 추적기의 det\_thr, --buffer는 max\_age에 해당합니다. BoT-SORT는 ByteTrack에 카메라 움직임 보정을 더한 ultralytics 내장 추적기입니다. 우리 카메라가 차에 달려 움직이므로 비교할 만합니다.

먼저 조정용 2개로 각각 4가지를 돌립니다. YOLO를 다시 돌리므로 한 줄에 1분 안팎입니다.

```
python run_bytetrack.py --cfg bytetrack --high 0.25 --buffer 30 --seqs tune --name bt_h25_b30
python run_bytetrack.py --cfg bytetrack --high 0.5 --buffer 30 --seqs tune --name bt_h50_b30
python run_bytetrack.py --cfg bytetrack --high 0.25 --buffer 60 --seqs tune --name bt_h25_b60
python run_bytetrack.py --cfg bytetrack --high 0.5 --buffer 60 --seqs tune --name bt_h50_b60
python run_bytetrack.py --cfg botsort --high 0.25 --buffer 30 --seqs tune --name bs_h25_b30
python run_bytetrack.py --cfg botsort --high 0.5 --buffer 30 --seqs tune --name bs_h50_b30
python run_bytetrack.py --cfg botsort --high 0.25 --buffer 60 --seqs tune --name bs_h25_b60
python run_bytetrack.py --cfg botsort --high 0.5 --buffer 60 --seqs tune --name bs_h50_b60
python eval_mot.py --tune --name tune_bytetrack bt_h25_b30 bt_h50_b30 bt_h25_b60 bt_h50_b60 bs_h25_b30 bs_h50_b30 bs_h25_b60 bs_h50_b60
```

**결과 (12/12 토 20:30, 조정용 2개, all 줄):**

| 설정 | 보행자 MOTA | 보행자 IDF1 | 보행자 IDSW | 승용차 MOTA | 승용차 IDF1 | 승용차 IDSW |
| --- | --- | --- | --- | --- | --- | --- |
| ByteTrack high 0.25, buffer 30 (기본값) | 0.184 | 0.368 | 14 | 0.475 | 0.565 | 15 |
| ByteTrack high 0.5, buffer 30 | 0.187 | 0.373 | 11 | 0.527 | 0.591 | 9 |
| ByteTrack high 0.25, buffer 60 | 0.183 | 0.368 | 15 | 0.473 | 0.565 | 15 |
| ByteTrack high 0.5, buffer 60 | 0.187 | 0.373 | 12 | 0.523 | 0.590 | 9 |
| BoT-SORT high 0.25, buffer 30 | 0.217 | 0.318 | 17 | 0.513 | 0.557 | 7 |
| BoT-SORT high 0.5, buffer 30 | 0.211 | 0.388 | 13 | 0.563 | 0.563 | 9 |
| BoT-SORT high 0.25, buffer 60 | 0.216 | 0.318 | 17 | 0.512 | 0.557 | 7 |
| BoT-SORT high 0.5, buffer 60 | 0.213 | 0.391 | 12 | 0.563 | 0.563 | 9 |
| (참고) 내 SORT, 7-1 선택값 | 0.201 | 0.374 | 16 | 0.541 | 0.626 | 12 |

- **선택:** ByteTrack은 high 0.5, buffer 30, BoT-SORT는 high 0.5, buffer 60입니다. 둘 다 high 0.5가 확실히 낫고, buffer는 거의 차이가 없어 IDF1이 조금이라도 높은 쪽을 골랐습니다.
- **high:** 기준을 0.25에서 0.5로 올리면 승용차 IDF1이 ByteTrack 0.565 → 0.591, BoT-SORT 보행자 IDF1이 0.318 → 0.391로 오릅니다. 확신이 낮은 탐지로 새 트랙을 만들지 않아 잘못된 트랙이 줄어든 것으로 봅니다.
- **조정용에서 미리 본 비교:** 조정한 ByteTrack은 보행자에서 내 SORT와 거의 같고(IDF1 0.373 대 0.374) 승용차에서는 낮습니다. BoT-SORT는 보행자 IDF1이 0.391로 가장 높아, 카메라 움직임 보정이 보행자에 도움이 될 수 있습니다. 확정은 평가용 8개 결과로 합니다.

ByteTrack과 BoT-SORT에서 각각 all IDF1이 가장 높은 조합으로 전체 영상을 돌립니다. 아래에는 위에서 고른 값을 넣어 두었습니다. 한 줄에 몇 분씩 걸립니다.

```
python run_bytetrack.py --cfg bytetrack --high 0.5 --buffer 30 --name bytetrack_tuned
python run_bytetrack.py --cfg botsort --high 0.5 --buffer 60 --name botsort_tuned
python eval_mot.py bytetrack_yolo bytetrack_tuned botsort_tuned sort_yolo iou_yolo sort_gt iou_gt
```

- **최종 표:** 마지막 줄은 --name 없이 돌려 mot\_results.csv를 7가지 방법이 모두 든 최종 표로 바꿉니다. 보고서의 본 결과 표는 이 파일입니다.
- **보는 법:** 조정한 ByteTrack이 내 SORT를 따라잡으면 "설정을 맞추면 비슷하다", 여전히 낮으면 "이 데이터에서는 내 SORT가 낫다"고 씁니다. BoT-SORT가 특히 좋아지면 카메라 움직임 보정의 효과일 수 있으니 데모로 확인합니다.

**최종 결과 (12/12 토 20:40, 평가용 8개, all 줄):**

| 방법 | 보행자 MOTA | 보행자 IDF1 | 보행자 IDSW | 승용차 MOTA | 승용차 IDF1 | 승용차 IDSW |
| --- | --- | --- | --- | --- | --- | --- |
| ByteTrack 기본값 | 0.313 | 0.405 | 87 | 0.529 | 0.689 | 27 |
| ByteTrack 조정 (0.5, 30) | 0.316 | 0.420 | 64 | 0.606 | 0.727 | 22 |
| BoT-SORT 조정 (0.5, 60) | **0.334** | **0.440** | **59** | **0.635** | **0.751** | **12** |
| 내 SORT | 0.329 | 0.439 | 80 | 0.596 | 0.722 | 23 |
| 내 IoU 추적기 | 0.310 | 0.381 | 124 | 0.597 | 0.722 | 28 |
| 내 SORT + 정답 상자 | 0.904 | 0.729 | 126 | 0.927 | 0.882 | 49 |
| 내 IoU + 정답 상자 | 0.891 | 0.686 | 256 | 0.943 | 0.910 | 46 |

- **조정의 효과:** ByteTrack을 조정하자 승용차 MOTA가 0.529 → 0.606, 보행자 ID 바뀜이 87 → 64로 좋아졌습니다. 8단계의 "SORT가 ByteTrack보다 낫다"는 기본 설정끼리 비교했기 때문이었습니다.
- **가장 좋은 방법은 조정한 BoT-SORT:** 두 클래스 모두 MOTA와 IDF1이 가장 높고, ID 바뀜이 가장 적습니다(승용차 23 → 12, 보행자 80 → 59, 내 SORT 대비). 카메라가 차에 달려 움직이므로 카메라 움직임 보정이 ID 유지에 도움이 된 것으로 봅니다.
- **내 SORT의 위치:** 보행자 MOTA·IDF1은 BoT-SORT와 거의 같습니다(0.329 대 0.334, 0.439 대 0.440). 차이는 주로 ID 바뀜과 승용차에서 납니다. 보고서에는 "단순한 SORT로 보행자 점수는 따라갔지만, ID 유지는 카메라 보정이 있는 BoT-SORT가 낫다"고 씁니다.
- **밤의 보행자는 예외:** 밤 보행자 MOTA는 내 SORT가 0.388로, BoT-SORT 0.363과 조정 ByteTrack 0.352보다 높습니다. 두 추적기는 0.5 이상의 탐지로만 새 트랙을 시작하는데, 어두우면 확신도가 낮아져 놓치는 것으로 보입니다. 8-4의 밤 재현율로 확인합니다.
- **비의 보행자:** 모든 방법이 0.12\~0.14로 낮습니다. 정답 상자를 넣으면 0.91이므로 원인은 탐지입니다.

### 8-3단계: YOLO26n 탐지로 추적하기 (약 10분, GPU 사용)

금요일 밤 비교에서 YOLO26n은 보행자 mAP50-95가 조금 높았습니다(0.203 vs 0.187). 탐지가 병목이므로, 더 나은 탐지기를 넣으면 추적 점수도 오르는지 봅니다. 추적기 설정은 v8n으로 고른 값을 그대로 씁니다.

```
python cache_detections.py runs/detect/carla_y26n_e100/weights/best.pt dets_y26
python run_tracker.py --tracker sort --det-dir dets_y26 --tag _y26
python eval_mot.py --name detector_track sort_yolo sort_yolo_y26
```

- **성공:** C:/autonomous/dets\_y26에 10개 파일이 생기고, sort\_yolo와 sort\_yolo\_y26의 표가 나옵니다.
- **보는 법:** 보행자 점수가 오르면 "탐지가 좋아진 만큼 추적도 좋아진다", 비슷하면 "mAP 차이가 작아 추적에는 드러나지 않았다"고 씁니다. 설정을 v8n 기준으로 고른 점은 보고서에 한 줄 밝힙니다.

**결과 (12/12 토 21:00, 평가용 8개, MOTA / IDF1 / ID 바뀜):**

| 조건 | 보행자 v8n | 보행자 26n | 승용차 v8n | 승용차 26n |
| --- | --- | --- | --- | --- |
| 맑음 | 0.399 / 0.489 / 39 | 0.468 / 0.456 / 40 | 0.638 / 0.727 / 8 | 0.605 / 0.693 / 7 |
| 비 | 0.119 / 0.213 / 14 | 0.051 / 0.296 / 13 | 0.766 / 0.840 / 11 | 0.793 / 0.836 / 9 |
| 밤 | 0.388 / 0.500 / 27 | 0.292 / 0.452 / 19 | 0.171 / 0.430 / 4 | -0.444 / 0.332 / 5 |
| 전체 | 0.329 / 0.439 / 80 | 0.308 / 0.420 / 72 | 0.596 / 0.722 / 23 | 0.469 / 0.663 / 21 |

- **결론:** YOLO26n으로 바꿔도 추적 점수는 오르지 않았습니다. 전체로 보면 보행자는 조금, 승용차는 크게 내려갔습니다. 검증 사진에서 보행자 mAP50-95가 조금 높았던 이점은 추적에서 드러나지 않았습니다.
- **밤 승용차:** 26n이 -0.444로 크게 떨어졌습니다. MOTA가 음수면 틀린 상자, 놓친 상자, ID 바뀜을 더한 수가 정답 수보다 많다는 뜻입니다. ID 바뀜은 5뿐이므로 틀린 상자나 놓친 상자가 원인이고, 어느 쪽인지는 8-4의 정밀도와 재현율로 봅니다.
- **비 보행자:** MOTA는 내려가고(0.119 → 0.051) IDF1은 올랐습니다(0.213 → 0.296). 사람을 더 많이 찾는 대신 틀린 상자도 늘었다고 봅니다(추정, 8-4로 확인).
- **맑음 보행자:** MOTA는 올랐지만(0.399 → 0.468) IDF1은 내려갔습니다. 조건마다 방향이 달라, 한쪽이 확실히 낫다고 하기 어렵습니다.
- **설정의 공정성:** 확신도 0.3 같은 추적기 설정은 v8n 기준으로 골랐습니다. YOLO26n은 NMS 없이 상자를 내는 구조라 확신도 분포가 다를 수 있습니다. 보고서에 이 점을 한 줄 밝히고, 8-4 결과를 보고 26n용 확신도를 조정용 영상으로 다시 고르는 추가 실험을 할지 정합니다.

### 8-4단계: 탐지 재현율 분석 (1분)

추적 전에 탐지만 따로 채점해, 8단계에서 본 "비에는 보행자, 밤에는 승용차가 약하다"가 탐지 탓인지 확인합니다. 조건별, 상자 높이별(작음 15\~40, 중간 40\~100, 큼 100픽셀 이상)로 정답 상자를 몇 % 찾았는지 셉니다. 기준은 추적과 같게 확신도 0.3, IoU 0.5, 높이 15픽셀입니다.

```
python det_recall.py dets dets_y26
```

- **성공:** 탐지기 2개 × 클래스 2개 × 조건 4개 표가 찍히고 results/det\_recall.csv가 생깁니다.
- **보는 법:** 비의 보행자 재현율, 밤의 승용차 재현율이 다른 조건보다 많이 낮으면 8단계의 해석이 맞습니다. 작은 상자의 재현율이 크게 낮으면 "멀리 있는 작은 물체를 놓친다"가 실패 원인 하나가 됩니다.

**결과 (12/12 토 21:05, 평가용 8개, 확신도 0.3, 정밀도 / 재현율 / 작은 상자 재현율):**

| 클래스·조건 | YOLOv8n | YOLO26n |
| --- | --- | --- |
| 보행자 맑음 | 0.75 / 0.59 / 0.46 | 0.84 / 0.58 / 0.44 |
| 보행자 비 | 0.73 / 0.24 / 0.09 | 0.60 / 0.26 / 0.10 |
| 보행자 밤 | 0.82 / 0.53 / 0.45 | 0.78 / 0.45 / 0.36 |
| 보행자 전체 | 0.77 / 0.49 / 0.37 | 0.78 / 0.46 / 0.33 |
| 승용차 맑음 | 0.88 / 0.76 / 0.69 | 0.85 / 0.73 / 0.65 |
| 승용차 비 | 0.91 / 0.86 / 0.60 | 0.93 / 0.87 / 0.59 |
| 승용차 밤 | 0.63 / 0.41 / 0.29 | 0.33 / 0.45 / 0.35 |
| 승용차 전체 | 0.85 / 0.73 / 0.56 | 0.74 / 0.73 / 0.55 |

- **작은 상자가 가장 큰 실패 원인:** 보행자 정답 13,794개 중 9,836개(71%)가 높이 40픽셀 미만이고, 이들의 재현율은 0.37입니다. 중간 상자는 0.79, 큰 상자는 0.86입니다.
- **비 보행자:** 재현율 0.24, 작은 상자는 0.09입니다. 정밀도는 0.73으로 다른 조건과 비슷하므로, 비에서는 틀린 상자보다 놓치는 것이 문제입니다. 8단계의 해석이 맞습니다.
- **밤 승용차:** 재현율 0.41(작은 상자 0.29), 정밀도 0.63으로 놓침과 틀린 상자가 함께 많습니다. 밤 승용차 정답 1,035개 중 862개가 작은 상자입니다.
- **밤 보행자:** 재현율 0.53으로 맑음(0.59)과 크게 다르지 않고 정밀도는 0.82로 가장 높습니다. 그래서 밤 보행자 추적 점수가 맑음과 비슷하게 나왔습니다.
- **8-3의 원인:** YOLO26n의 밤 승용차 정밀도는 0.33으로, 찾은 상자 셋 중 둘이 틀립니다. 8-3에서 밤 승용차 MOTA가 -0.444로 떨어진 원인은 틀린 상자입니다. 비 보행자도 정밀도가 0.73에서 0.60으로 내려가 8-3의 추정이 맞았고, 맑음 보행자는 정밀도가 0.84로 올라 MOTA가 올랐습니다.

### 추가 8-4b: 확신도 0.5로 다시 채점 (1분)

ByteTrack과 BoT-SORT는 확신도 0.5 이상인 탐지로만 새 트랙을 시작합니다(8-2에서 고른 값). 기준을 0.5로 올렸을 때 밤 보행자를 다른 조건보다 많이 잃는지 봐서, 8-2에서 밤 보행자만 내 SORT가 높았던 이유를 확인합니다. det\_recall.py에 --thr를 더했고, 결과는 results/det\_recall\_t50.csv에 따로 저장되어 그림용 det\_recall.csv는 그대로입니다.

```
python det_recall.py --thr 0.5 dets
```

- **보는 법:** 0.3일 때보다 밤 보행자 재현율이 맑음·비보다 많이 떨어지면 "밤에는 확신도가 낮게 나와 0.5 기준에서 사람을 더 잃는다"가 맞습니다. 비슷하게 떨어지면 다른 원인을 찾습니다.

**결과 (12/12 토 21:10, YOLOv8n, 확신도 0.3 → 0.5, 보행자 재현율):** 맑음 0.59 → 0.50(85% 남음), 비 0.24 → 0.19(79%), 밤 0.53 → 0.43(81%). 작은 상자는 맑음 0.46 → 0.34, 밤 0.45 → 0.33입니다. 정밀도는 보행자 전체 0.77 → 0.86으로 올랐습니다.

- **결론:** 기준을 올렸을 때 밤에만 특히 많이 잃지는 않습니다. 그래서 "밤에는 확신도가 낮게 나와 0.5 기준에서 사람을 더 잃는다"는 가설은 맞지 않습니다.
- **8-2의 밤 보행자 차이:** 카메라 보정이 없는 ByteTrack도 밤 보행자가 0.352로 내 SORT(0.388)보다 낮았으므로 카메라 보정 탓도 아닙니다. 원인은 밝히지 못했고, 보고서에 한계로 적습니다.
- **가장 많이 잃는 조건:** 비 보행자입니다(작은 상자 0.09 → 0.04).

### 추가 8-3b: YOLO26n용 확신도 다시 고르기 (5분)

8-3은 v8n 기준으로 고른 확신도 0.3을 YOLO26n에 그대로 썼습니다. 정밀도가 낮게 나왔으므로, 조정용 영상 2개로 26n에 맞는 확신도를 다시 골라 공정하게 비교합니다. 0.3 결과(sort\_yolo\_y26)는 8-3에서 이미 10개 모두 돌렸습니다.

```
python run_tracker.py --tracker sort --det-dir dets_y26 --det-thr 0.4 --tag _y26_t04
python run_tracker.py --tracker sort --det-dir dets_y26 --det-thr 0.5 --tag _y26_t05
python eval_mot.py --tune --name tune_y26_thr sort_yolo_y26 sort_yolo_y26_t04 sort_yolo_y26_t05
```

- **고르는 법:** 4단계와 같이 조정용 표의 all 줄 IDF1로 고르고, 비기면 MOTA를 봅니다. 고른 하나만 평가용으로 채점합니다(나머지를 평가용으로 보고 다시 고르면 시험 문제로 조정하는 셈입니다).
- **한계:** 조정용 영상은 맑음과 비뿐이라 밤의 틀린 상자 문제는 이 선택으로 잡히지 않을 수 있습니다. 조건별로 다른 기준을 쓰는 것은 평가용 결과를 보고 고르는 셈이라 하지 않고, 보고서에 한계로 적습니다.

**결과 (12/12 토 21:10, 조정용 2개, all 줄, MOTA / IDF1 / ID 바뀜):**

| 확신도 | 보행자 | 승용차 |
| --- | --- | --- |
| 0.3 | 0.345 / 0.360 / 25 | 0.578 / 0.593 / 11 |
| 0.4 | 0.319 / 0.338 / 24 | 0.592 / 0.615 / 9 |
| 0.5 | 0.298 / 0.333 / 15 | 0.582 / 0.583 / 10 |

- **고른 값: 0.3 유지.** 보행자 IDF1은 0.3, 승용차 IDF1은 0.4가 가장 높습니다. 두 클래스 평균 IDF1은 0.3과 0.4가 0.4765로 같아 규칙대로 MOTA를 봤고, 평균 MOTA는 0.3(0.462)이 0.4(0.456)보다 높습니다. 그래서 8-3의 sort\_yolo\_y26 결과가 그대로 최종이고, 평가용 채점은 더 하지 않습니다.
- **맑음 승용차:** 0.5에서 MOTA가 0.667로 가장 높아 틀린 상자를 줄이는 효과는 보입니다. 다만 조정용 맑음 승용차 정답이 147개뿐이라 숫자가 많이 흔들립니다.
- **보고서에 쓸 말:** YOLO26n에 맞춰 확신도를 다시 골라도 0.3이 뽑혀, 8-3의 비교는 설정 탓이 아닙니다. 밤의 틀린 상자 문제는 조정용 영상에 밤이 없어 다루지 못했다고 한계로 적습니다.

### 추가: YOLO26n과 탐지 비교 (금요일 밤 완료)

YOLO26은 Ultralytics가 2026년 1월에 낸 가장 새 모델입니다. 같은 데이터와 같은 조건으로 한 번 더 학습해 "최신 모델로 바꾸면 CARLA에서 얼마나 나아지나"를 숫자로 보여 줍니다. 보고서에서는 탐지 쪽의 추가 실험 한 줄이 됩니다.

- **언제:** 6단계(ByteTrack 기준선)가 끝난 12:45 직후, 새 터미널 창에서 시작합니다. 7·8단계 추적기 작업은 CPU만 쓰므로 그동안 GPU가 놀고 있습니다. v8n과 비슷하게 1\~1.5시간이면 끝날 것으로 봅니다(추정).
- **조건:** 0-2에서 ultralytics를 8.4.0 이상으로 맞춰 두었어야 합니다. 학습 중에는 cache\_detections.py나 run\_bytetrack.py처럼 GPU를 쓰는 코드를 함께 돌리지 않습니다.

```python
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
```

```
cd /d C:\autonomous
.venv\Scripts\activate
python train_yolo26.py
```

학습이 끝나면 두 모델을 같은 검증 사진(Town02)으로 채점합니다.

```python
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
```

```
python compare_detectors.py
```

- **성공:** 두 모델이 한 줄씩 mAP50, mAP50-95, 보행자·차 점수, 사진당 추론 시간(ms)과 함께 찍히고 results/detector\_compare.csv가 생깁니다.
- **보는 법:** YOLO26n의 mAP가 높으면 "최신 모델이 CARLA에서도 낫다", 비슷하면 "이 데이터에서는 모델보다 데이터가 더 중요했다"로 쓰면 됩니다. 어느 쪽이든 결과가 됩니다. 추론 시간(ms)은 같은 GPU에서 잰 값이라 비교할 수 있습니다.
- **본 실험은 그대로 v8n:** 추적 실험(6\~9단계)은 v8n의 탐지로 진행합니다. 탐지기를 바꿔 추적 점수까지 비교하는 것은 8-3단계에서 합니다.
- **'yolo26n.pt'를 못 찾는다는 오류:** ultralytics가 8.4.0보다 낮습니다. 0-2의 버전 확인으로 돌아갑니다. 단, v8n 학습이 이미 끝났다면 지금 올려도 비교는 할 수 있으니, 보고서에 두 버전을 적어 두세요.
- **CUDA out of memory:** 다른 창에서 GPU를 쓰는 코드가 돌고 있지 않은지 확인하고, 그래도 나면 batch를 8로 줄입니다. 그때는 보고서에 v8n과 batch가 다르다고 적습니다.

## 9단계: 데모 동영상

추적 결과를 사진 위에 그려 mp4로 만듭니다. 공지에서 이미지·동영상은 따로 첨부할 수 있다고 했으므로 이것이 첨부 영상이 됩니다.

```python
# demo_track.py : 추적 결과를 사진 위에 그려 mp4 동영상으로 만듭니다(보고서 첨부용).
#   python demo_track.py sort_yolo seq08_night
#   python demo_track.py sort_yolo seq04_clear 0,2   (보행자·승용차만 그림, 파일 이름 끝에 _c02)
import collections, glob, os, sys
import cv2

SEQ_ROOT = 'C:/autonomous/seqs'
RES_ROOT = 'C:/autonomous/results'
method = sys.argv[1] if len(sys.argv) > 1 else 'sort_yolo'
seq = sys.argv[2] if len(sys.argv) > 2 else 'seq02_clear'
# 그릴 클래스(쉼표로). 비우면 결과 파일에 있는 것을 모두 그림. BoT-SORT·ByteTrack 결과는 원래 0과 2만 있음
keep = {int(c) for c in sys.argv[3].split(',')} if len(sys.argv) > 3 else None
NAMES = ['Pedestrian', 'Rider', 'Car', 'Truck', 'Bus', 'Train', 'Motorcycle', 'Bicycle']

tracks = collections.defaultdict(list)
for line in open(os.path.join(RES_ROOT, method, f'{seq}.txt')):
    p = line.strip().split(',')
    cls = int(float(p[7]))
    if keep is None or cls in keep:
        tracks[int(p[0])].append((int(float(p[1])), *map(float, p[2:6]), cls))

frames = sorted(glob.glob(os.path.join(SEQ_ROOT, seq, 'img', '*.jpg')))
suffix = '_c' + ''.join(str(c) for c in sorted(keep)) if keep else ''
out_path = os.path.join(RES_ROOT, f'demo_{method}_{seq}{suffix}.mp4')
writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), 20, (800, 600))  # 20fps = CARLA 0.05초 간격
for i, path in enumerate(frames, start=1):
    img = cv2.imread(path)
    for tid, x, y, w, h, cls in tracks.get(i, []):
        color = ((tid * 37) % 255, (tid * 91) % 255, (tid * 151) % 255)  # ID마다 고정된 색
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, 2)
        cv2.putText(img, f"{NAMES[cls][:3]} {tid}", (int(x), int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.putText(img, f"{method} {seq} frame {i}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    writer.write(img)
writer.release()
print('saved', out_path)
```

먼저 영상별 보행자 ID 바뀜을 보고, sort\_yolo와 iou\_yolo의 차이가 가장 큰 영상을 고릅니다. 처음 계획의 seq02\_clear는 소방차 뒤를 따라가는 장면이라 보행자 예로 맞지 않습니다. 고른 영상 이름을 아래 "영상이름" 자리에 넣습니다.

```
python -c "import csv; r=[x for x in csv.DictReader(open('results/mot_results.csv')) if x['class']=='Pedestrian']; [print(s, *[x['method']+':'+x['IDSW'] for x in r if x['seq']==s]) for s in sorted({x['seq'] for x in r})]"
python demo_track.py sort_yolo 영상이름
python demo_track.py iou_yolo 영상이름
```

**결과 (12/12 토 21:15, 보행자 ID 바뀜, SORT / IoU 추적기):** seq02 9 / 12, seq03 22 / 34, seq04 8 / 23, seq06 11 / 16, seq07 3 / 10, seq08 2 / 5, seq09 8 / 9, seq10 17 / 15. 차이가 가장 큰 seq04\_clear(15개 차이)를 데모 영상으로 고릅니다. 9-1의 "영상이름"도 seq04\_clear입니다.

- **추가:** 최종 표에서 가장 좋은 조정한 BoT-SORT(seq04에서 6)로도 같은 영상을 만들어 세 추적기를 나란히 봅니다.
- **seq10\_night:** SORT(17)가 IoU 추적기(15)보다 많이 바뀐 유일한 영상입니다. 9-1에서 원인을 볼 후보로 둡니다.

```
python demo_track.py sort_yolo seq04_clear
python demo_track.py iou_yolo seq04_clear
python demo_track.py botsort_tuned seq04_clear
```

- **소방차 차이 (12/12 토 21:25):** 저장한 탐지에는 8개 클래스가 모두 있어 SORT·IoU 영상에는 소방차(Truck)에도 상자와 ID가 그려졌고, BoT-SORT는 run\_bytetrack.py가 보행자와 승용차만 남겨 그려지지 않았습니다. 점수는 셋 다 보행자·승용차만 세므로 영향이 없습니다. 세 영상을 같은 기준으로 맞추려고 demo\_track.py에 그릴 클래스를 고르는 세 번째 인자를 더했습니다. 파일 이름 끝에 \_c02가 붙어 앞서 만든 영상은 그대로 남습니다. 상자 위 글자도 클래스 앞 세 글자와 ID로 바뀌었습니다(예: Ped 12).

```
python demo_track.py sort_yolo seq04_clear 0,2
python demo_track.py iou_yolo seq04_clear 0,2
python demo_track.py botsort_tuned seq04_clear 0,2
```

- 같은 시퀀스를 두 추적기로 만들어 나란히 보면, IoU 추적기에서 사람이 겹치고 지나갈 때 ID 색이 바뀌는 장면을 찾기 쉽습니다. 그 장면의 프레임 번호가 실패 분석 그림 후보입니다.

### 9-1: ID가 바뀐 순간 그림 (실패 분석용)

데모 영상을 처음부터 보며 장면을 찾는 대신, ID가 바뀐 프레임을 바로 찾아 앞뒤를 나란히 그린 그림을 저장합니다. 노란 굵은 상자가 ID가 바뀐 그 물체의 정답입니다.

```
python switch_frames.py iou_yolo 영상이름
python switch_frames.py sort_yolo 영상이름
python switch_frames.py sort_yolo seq09_night 2
```

**이번에 쓴 명령 (12/12 토 21:16):** 9단계에서 고른 seq04\_clear를 넣고, SORT가 IoU 추적기보다 많이 바뀐 seq10\_night 보행자를 한 줄 더했습니다. 데모 영상 3개(sort\_yolo, iou\_yolo, botsort\_tuned의 seq04\_clear)는 results 폴더에 만들어졌습니다.

```
python switch_frames.py iou_yolo seq04_clear
python switch_frames.py sort_yolo seq04_clear
python switch_frames.py sort_yolo seq09_night 2
python switch_frames.py sort_yolo seq10_night
```

**결과 (12/12 토 21:20, 바뀌기 직전 마지막으로 맞게 잡은 뒤 몇 프레임 만에 바뀌었나):**

| 영상 | ID 바뀜 | 1\~2프레임 | 3\~9프레임 | 10프레임 이상 |
| --- | --- | --- | --- | --- |
| IoU 추적기 seq04 보행자 | 23 | 11 | 10 | 2 |
| SORT seq04 보행자 | 8 | 1 | 5 | 2 |
| SORT seq09 승용차 | 2 | 0 | 0 | 2 |
| SORT seq10 보행자 | 17 | 4 | 3 | 10 |

- **IoU 추적기의 실패(겹침):** seq04의 23번 중 11번이 1\~2프레임 만에 바뀌었습니다. 175\~178프레임에는 한 사람(정답 3589)의 ID가 매 프레임 바뀌었고, 200\~209프레임에는 정답 5637이 6번 바뀌었습니다. 같은 ID 번호(50, 52, 55)가 정답 3845, 22533, 5637 사이를 오가므로, 여러 사람이 모여 지나갈 때 ID를 서로 주고받은 것입니다. SORT는 이 구간에서 거의 바뀌지 않아, 칼만 필터의 위치 예측이 도움이 된 장면입니다.
- **SORT의 실패 1(엇갈림):** seq04 509\~540프레임에서 두 사람(정답 16389, 2821)이 엇갈리며 ID 151을 주고받았습니다(531, 532, 540프레임).
- **SORT의 실패 2(밤에 오래 놓침):** seq10의 17번 중 10번은 10프레임(0.5초) 이상 놓친 뒤 바뀌었습니다. 41, 49, 135, 378프레임처럼 max-age 30보다 길면 트랙이 지워져 새 ID가 붙습니다. 11\~22프레임처럼 max-age 안에서도 바뀐 경우는, 놓친 동안 예측 위치가 실제 위치에서 벗어나 다시 맞추지 못한 것으로 봅니다(추정). seq09 승용차 2번도 73, 271프레임 놓친 뒤라 같은 유형입니다.
- **SORT의 실패 3(나란히 걷기):** seq10 463\~502프레임에서 두 사람(정답 46859, 57355)이 ID 46과 50을 6번 주고받았습니다. 붙어서 걷는 두 사람의 상자가 겹친 경우로 봅니다.
- **그림 파일 이름:** 같은 프레임에서 둘이 바뀌면 그림이 덮어써지던 문제(seq10 38프레임)가 있어, switch\_frames.py가 이름 끝에 정답 ID를 붙이도록 고쳤습니다(예: ...\_f0038\_gt57867.jpg).

**보고서용 그림을 모두 저장하고, seq10에서 IoU 추적기와 비교하기:** 기본은 처음 3장만 저장하므로 장수를 늘립니다. 마지막 줄은 seq10에서 SORT(17)가 IoU 추적기(15)보다 많이 바뀐 이유를 보려는 것입니다.

```
python switch_frames.py iou_yolo seq04_clear 0 23
python switch_frames.py sort_yolo seq04_clear 0 8
python switch_frames.py sort_yolo seq10_night 0 17
python switch_frames.py iou_yolo seq10_night 0 15
```

- **보고서 그림 후보:** IoU 추적기 seq04 f0200\~f0206(겹쳐 지나갈 때 매 프레임 바뀜), SORT seq04 f0531·f0532(엇갈림), SORT seq10 f0144(밤에 135프레임 놓친 뒤 새 ID).

**seq10\_night 비교 결과 (12/12 토 21:30):** IoU 추적기 15번은 10프레임 이상 놓친 뒤 9번, 9프레임 이하 6번입니다(SORT는 10번, 7번).

- **오래 놓친 경우는 두 추적기가 같습니다:** 80, 144, 166, 269, 280, 523\~525프레임의 바뀜은 둘 다 같은 사람, 같은 간격(41, 135, 14, 49, 11, 378\~380프레임)으로 생겼습니다. 탐지기가 밤에 사람을 오래 놓친 탓이라 추적기를 바꿔도 나아지지 않습니다.
- **SORT가 더 많이 바뀐 이유:** 463\~502프레임에서 나란히 걷는 두 사람(정답 46859, 57355)의 ID를 SORT는 6번 주고받았고 IoU 추적기는 2번 바꿨습니다. 같은 방향으로 붙어 걷으면 두 트랙의 예측 상자가 거의 겹쳐, 상자 겹침만으로는 누가 누구인지 가리기 어렵습니다(추정). 마지막으로 잡은 상자를 그대로 쓰는 IoU 추적기가 이 경우에는 덜 흔들렸습니다.
- **보고서에 쓸 말:** "밤의 ID 바뀜은 대부분 탐지를 오래 놓친 탓이고, 나란히 걷는 사람처럼 위치만으로 구별하기 어려운 경우에는 외형 특징(예: DeepSORT의 ReID)이 필요하다"를 한계와 향후 과제로 씁니다.
- **데모 영상(최종 첨부용):** results 폴더의 demo\_sort\_yolo\_seq04\_clear\_c02.mp4, demo\_iou\_yolo\_seq04\_clear\_c02.mp4, demo\_botsort\_tuned\_seq04\_clear\_c02.mp4 세 개를 만들었습니다.

* **성공:** 바뀐 프레임 번호와 "ID a → b"가 찍히고, results/switches 폴더에 처음 3장의 그림이 저장됩니다. 마지막 줄은 밤 영상의 승용차(클래스 2)입니다. 더 보려면 맨 뒤에 장수를 붙입니다(예: python switch\_frames.py iou\_yolo seq03\_clear 0 10).
* **보는 법:** 왼쪽은 바뀌기 직전 그 물체를 맞게 잡은 마지막 프레임, 오른쪽은 바뀐 프레임입니다. 둘 사이가 수십 프레임이면 가림이나 놓친 탐지, 1\~2프레임이면 서로 겹쳐 지나간 경우가 많습니다.

### 9-2. 그림과 실패 분석

- **그림 한 번에 만들기:** 아래 make\_figures.py가 지금까지의 CSV로 그림 6장을 results/figs에 만듭니다. 아직 없는 CSV는 건너뛴다고 알려 줍니다.
- **결과 표:** 8-2 뒤의 최종 mot\_results\_summary.csv를 엑셀로 열어 방법·클래스·조건별 MOTA, IDF1, IDSW 표로 옮깁니다. 7-1·7-2 표는 설정 근거, maxage\_eval·detector\_track·det\_recall은 추가 실험 표입니다.
- **실패 분석:** 9-1의 그림에서 2\~3장을 골라 원인을 한 줄씩 적습니다(가림, 밤에 놓친 탐지, 작은 물체, 서로 겹침 등). 8-4의 재현율 숫자로 뒷받침합니다.
- **학습 전·후 탐지 사진:** 1-4(hello\_yolo)와 4단계 끝의 사진을 나란히 한 장 넣습니다.

```
python make_figures.py
```

| 그림 파일 | 내용 | 원본 CSV |
| --- | --- | --- |
| fig1\_mota\_by\_condition.png | 방법별·조건별 MOTA | mot\_results\_summary.csv |
| fig2\_idf1\_by\_condition.png | 방법별·조건별 IDF1 | mot\_results\_summary.csv |
| fig3\_tuning.png | 7-1 조정 (det\_thr × max\_age) | mot\_tune\_summary.csv |
| fig4\_maxage\_eval.png | 8-1 평가용 max\_age | maxage\_eval\_summary.csv |
| fig5\_detector\_track.png | 8-3 v8n vs YOLO26n 추적 | detector\_track\_summary.csv |
| fig6\_det\_recall.png | 8-4 조건별·크기별 재현율 | det\_recall.csv |

**결과 (12/12 토 밤):** make\_figures.py로 fig1\~fig6을 모두 저장했습니다. fig1·fig3·fig4·fig6을 확인했고 글자와 범례가 잘린 곳은 없습니다.

- **fig1 (조건별 MOTA):** 7개 방법 범례가 아래에 들어가 있고 보고서 본문 그림으로 쓰기 좋습니다.
- **fig3 (튜닝):** det-thr 0.3과 0.5 선이 뚜렷하게 갈려 선택 근거를 보여 줍니다.
- **fig4 (max-age):** 선이 거의 평평해서 max-age가 결과를 바꾸지 않는다는 점이 보입니다.
- **fig6 (탐지 재현율):** 범례는 오른쪽 칸에만 있지만 두 칸 모두에 해당합니다. 작은 상자 재현율이 낮다는 실패 원인을 보여 줍니다.

5쪽 안에 넣을 그림 추천: fig1(본문 결과), fig6(실패 원인), 9-1의 ID 바뀜 장면 1\~2장(iou\_yolo seq04 f0200 부근, sort\_yolo seq04 f0531\~f0532). fig3은 작게 넣거나 표로 대신합니다. fig2·fig4·fig5는 표 한 줄로 대신하거나 빼도 됩니다.

**fig2·fig5 확인 (21:40):** fig2는 정상입니다. fig5에서는 YOLO26n 승용차 밤 막대(MOTA −0.444)가 보이지 않았습니다. 두 칸이 y축을 같이 쓰는데 첫 칸(보행자)에서 범위를 0\~1로 먼저 고정해, 둘째 칸의 음수 막대가 잘린 것입니다. make\_figures.py를 고쳐 모든 막대를 그린 뒤 가장 작은 값에 맞춰 범위를 한 번만 정하게 했습니다. 새 zip에서 make\_figures.py를 꺼내 다시 실행하면 fig5에 0 아래로 내려간 막대가 보입니다. fig1·fig2도 같은 함수라 함께 다시 만들어지며, 음수가 없으면 모양은 그대로입니다.

```
tar -xf .\termproject_scripts_N.zip -C C:\autonomous make_figures.py
python make_figures.py
```

### 5\~9단계에서 흔한 오류

- **No module named 'collect\_od':** collect\_sequences.py와 collect\_od.py가 같은 폴더에 있어야 합니다.
- **No module named 'motmetrics':** `pip install motmetrics`.
- **np.asfarray 관련 오류:** motmetrics가 NumPy 2와 맞지 않아 생기는 오류입니다. 이 문서의 eval\_mot.py는 그 함수를 쓰지 않으니, 다른 코드를 섞지 않았는지 확인하세요.
- **FileNotFoundError: dets/seq01...:** cache\_detections.py를 먼저 돌려야 합니다.
- **ByteTrack에서 lap 관련 오류:** `pip install lap`으로 설치합니다(ultralytics가 처음 track을 부를 때 자동 설치를 시도하기도 합니다).
- **점수가 모두 0이나 음수:** 결과 파일의 프레임 번호가 1부터 시작하는지, 클래스 번호가 0(보행자)·2(차)인지 확인합니다. 정답과 결과의 형식이 같아야 짝이 맞습니다.

## 10단계: 논문 근거로 고른 개선 실험

**왜 하나:** 보행자 MOTA 오류(67%) 가운데 ID 바뀜은 80건, 정답 13,794개의 0.6%뿐이고 나머지는 거의 놓친 상자입니다. 보행자 정답의 71%가 높이 40px 미만이고 그 재현율은 .37입니다. 그래서 탐지(작은 물체)를 먼저, 추적(놓친 뒤 ID 유지)을 다음에 고칩니다.

| 실패 원인 | 논문 | 하는 일 | 논문 결과 |
| --- | --- | --- | --- |
| 작은 보행자 놓침 | SAHI (Akyon 외, 2022) | 영상을 겹치게 잘라 각각 탐지 후 합침 | 재학습 없이 AP +5\~7%, 미세조정까지 +13\~15% (항공 영상) |
| 작은 보행자 놓침 | TPH-YOLOv5 (Zhu 외, 2021) | 4픽셀 간격 P2 탐지 층 추가 | VisDrone mAP +2.15, 연산 약 18% 증가 |
| 11\~22프레임 놓친 뒤 ID 바뀜 | OC-SORT (Cao 외, CVPR 2023) | 다시 찾으면 그 사이를 관측으로 재갱신(ORU), 마지막 관측으로 한 번 더 매칭(OCR) | 외형 없이 CPU 700fps 이상 |

뺀 것: ByteTrack의 낮은 확신도 매칭(이미 시험해 SORT보다 낫지 않음), UCMCTrack(구현이 큼), ReID(외형 학습 데이터 없음, 향후 과제).

**고르는 규칙(지금까지와 같음):** 조정용 2개(seq01·seq05)의 SORT 추적 결과로 고릅니다. 보행자·승용차 IDF1 평균이 높은 것, 같으면 MOTA. 평가용 8개는 고른 다음에만 돌립니다.

### 10-1. P2 모델 학습 시작 (창 1, 밤새)

새 zip에서 세 파일을 꺼낸 뒤 학습을 시작합니다. P2 설정은 사전학습 가중치가 없어서, 설정으로 만든 뒤 yolov8n.pt에서 모양이 맞는 층만 가져옵니다. 나머지 설정은 train\_yolo.py와 똑같습니다.

```
tar -xf .\termproject_scripts_N.zip -C C:\autonomous cache_detections_plus.py train_yolo_p2.py det_recall.py
python train_yolo_p2.py
```

결과: runs\\detect\\carla\_y8n\_p2\_e100\\weights\\best.pt. 기존(약 1.5시간)보다 오래 걸릴 수 있습니다.

### 10-2. 재학습 없는 추론 비교 (창 2, 학습과 동시에)

해상도 960·1280과 슬라이스(2×2, 20% 겹침, 전체 영상 탐지와 합침)를 조정용 2개에만 돌립니다. 합칠 때는 SAHI 기본값(IoS 0.5, 상자 합치기)을 따르되, 같은 조각 안의 상자끼리는 합치지 않게 해 나란히 선 두 사람이 한 상자가 되지 않게 했습니다.

```
python cache_detections_plus.py --imgsz 960 --out dets_i960 --seqs tune
python cache_detections_plus.py --imgsz 1280 --out dets_i1280 --seqs tune
python cache_detections_plus.py --slice --out dets_slice --seqs tune
python det_recall.py --tune dets dets_i960 dets_i1280 dets_slice
```

det\_recall.py에 --tune을 새로 넣었습니다. 결과는 results\\det\_recall\_tune.csv로 따로 저장되어, 그림용 det\_recall.csv는 그대로입니다.

### 10-3. 조정용으로 추적해서 고르기

```
python run_tracker.py --det-dir dets_i960 --tag _i960 --seqs tune
python run_tracker.py --det-dir dets_i1280 --tag _i1280 --seqs tune
python run_tracker.py --det-dir dets_slice --tag _slice --seqs tune
python eval_mot.py --tune --name detvar_tune sort_yolo sort_yolo_i960 sort_yolo_i1280 sort_yolo_slice
```

sort\_yolo는 기존 결과(10개 모두 있음)라 다시 돌리지 않습니다.

**10-3 결과 (토 22:26, 조정용 2개, 전체 행):** 고르는 규칙(보행자·승용차 IDF1 평균)대로 **해상도 960**을 골랐습니다.

| 탐지 입력 | 보행자 MOTA / IDF1 | 승용차 MOTA / IDF1 | IDF1 평균 |
| --- | --- | --- | --- |
| 640 (기존) | .201 / .374 | .541 / .626 | .500 |
| **960** | **.463 / .485** | .557 / .569 | **.527** |
| 1280 | .421 / .359 | .474 / .493 | .426 |
| 2×2 슬라이스 | .238 / .404 | .273 / .525 | .465 |

- 960은 보행자 MOTA를 두 배 넘게 올렸고, 승용차 IDF1은 조금 내려갔습니다. 평가용에서 다시 확인합니다.
- 1280과 슬라이스는 학습 해상도(640)보다 물체가 훨씬 크게 보여 오탐이 늘어난 것으로 보입니다(맑음 승용차 MOTA 슬라이스 -2.36). det\_recall 정밀도로 확인합니다.
- 960에서 확신도 분포가 달라졌을 수 있어, det-thr를 0.2·0.3·0.4·0.5로 조정용에서 다시 고릅니다(기존 640은 0.3을 조정해서 골랐으므로 공정한 비교를 위해).

```
python det_recall.py --tune dets dets_i960 dets_i1280 dets_slice
python run_tracker.py --det-dir dets_i960 --tag _i960_t20 --det-thr 0.2 --seqs tune
python run_tracker.py --det-dir dets_i960 --tag _i960_t40 --det-thr 0.4 --seqs tune
python run_tracker.py --det-dir dets_i960 --tag _i960_t50 --det-thr 0.5 --seqs tune
python eval_mot.py --tune --name i960_thr_tune sort_yolo_i960_t20 sort_yolo_i960 sort_yolo_i960_t40 sort_yolo_i960_t50
```

평가용 탐지 캐시는 결과를 보지 않는 단계라 지금 미리 만들어 둡니다(4가지 모두, 절제 표용).

```
python cache_detections_plus.py --imgsz 960 --out dets_i960
python cache_detections_plus.py --imgsz 1280 --out dets_i1280
python cache_detections_plus.py --slice --out dets_slice
```

**탐지 채점과 det-thr 재조정 결과 (토 23:08, 조정용 2개, 확신도 0.3):**

| 탐지 입력 | 보행자 정밀도 / 재현율 / 작은 상자 재현율 | 승용차 정밀도 / 재현율 |
| --- | --- | --- |
| 640 | .65 / .49 / .31 | .75 / .78 |
| **960** | **.85 / .57 / .43** | .79 / .74 |
| 1280 | .81 / .56 / .44 | .78 / .65 |
| 슬라이스 | .61 / .61 / .46 | .58 / .79 |

- 960은 보행자 정밀도와 재현율을 함께 올렸습니다.
- 1280은 비 오는 날 중간·큰 물체를 놓쳤습니다(승용차 큰 상자 재현율 1.00 → .75). 학습 해상도 640보다 물체가 너무 커진 탓으로 보입니다. 앞에서 "오탐이 늘었다"고 짐작한 것은 1280에는 맞지 않았습니다.
- 슬라이스는 재현율이 가장 높지만 오탐이 늘었습니다(맑은 날 승용차 정밀도 .21).
- 960의 det-thr는 IDF1 평균이 0.2 .507, **0.3 .527**, 0.4 .453, 0.5 .493이라 0.3을 그대로 씁니다.

평가용 8개로 네 가지를 모두 채점합니다. det\_recall.py에 `--name`을 추가해 그림용 det\_recall.csv를 덮어쓰지 않게 했습니다(새 zip에서 꺼내기).

```
tar -xf .\termproject_scripts_N.zip -C C:\autonomous det_recall.py
python run_tracker.py --det-dir dets_i960 --tag _i960
python run_tracker.py --det-dir dets_i1280 --tag _i1280
python run_tracker.py --det-dir dets_slice --tag _slice
python eval_mot.py --name detvar_eval sort_yolo sort_yolo_i960 sort_yolo_i1280 sort_yolo_slice
python det_recall.py --name det_recall_detvar dets dets_i960 dets_i1280 dets_slice
```

**평가용 8개 결과 (토 23:15, 전체 행, MOTA / IDF1 / IDSW):**

| 방법 | 보행자 | 승용차 |
| --- | --- | --- |
| SORT + 640 (기존) | .329 / .439 / 80 | .596 / .722 / 23 |
| **SORT + 960** | **.373 / .457** / 88 | **.620** / .705 / 28 |
| SORT + 1280 | .383 / .455 / 97 | .531 / .591 / 30 |
| SORT + 슬라이스 | .329 / .453 / 104 | .577 / .687 / 32 |
| 조정한 BoT-SORT + 640 (8-2) | .334 / .440 / 59 | .635 / .751 / 12 |

- 조정용에서 고른 960이 평가용에서도 MOTA를 올렸습니다(보행자 +.044, 승용차 +.024). IDF1 평균은 같습니다(.581).
- 탐지 채점(평가용): 보행자 작은 상자 재현율 .37 → .46, 큰 상자 재현율 .86 → .75(1280은 .43). 해상도를 키우면 작은 물체는 잘 찾지만 학습 크기보다 커진 큰 물체는 놓칩니다.
- 비 오는 날 작은 보행자 재현율은 .09 → .11로 거의 그대로입니다. 해상도로는 풀리지 않습니다.

**10-5. 추가 실험: 크기별로 나눠 합치기와 공정한 비교 (토 23:20)**

- 근거: SNIP(Singh·Davis, CVPR 2018)은 탐지기가 학습 때 본 크기에 가까운 물체에서 가장 잘 동작하므로, 여러 해상도로 탐지한 뒤 해상도마다 알맞은 크기의 상자만 쓰자고 제안했습니다. 위 결과(작은 상자는 960, 큰 상자는 640이 나음)와 맞습니다.
- 방법: `merge_dets.py`가 기준 높이보다 작은 상자는 960 탐지에서, 크거나 같은 상자는 640 탐지에서 가져오고, 경계에서 겹친 상자는 NMS(IoU 0.5)로 하나만 남깁니다. 재추론은 없습니다.
- 기준 높이 후보는 det\_recall의 크기 구간 경계인 40·60·100으로 미리 정하고, 조정용 2개로 고릅니다.
- 공정한 비교: SORT만 960을 쓰면 BoT-SORT와 탐지 입력이 달라집니다. 그래서 조정한 BoT-SORT(high 0.5, buffer 60)도 960으로 돌립니다(`run_bytetrack.py`에 `--imgsz` 추가).

```
tar -xf .\termproject_scripts.zip -C C:\autonomous merge_dets.py run_bytetrack.py
python merge_dets.py --split 40 --out dets_ms40
python merge_dets.py --split 60 --out dets_ms60
python merge_dets.py --split 100 --out dets_ms100
python det_recall.py --tune --name det_recall_ms dets dets_i960 dets_ms40 dets_ms60 dets_ms100
python run_tracker.py --det-dir dets_ms40 --tag _ms40 --seqs tune
python run_tracker.py --det-dir dets_ms60 --tag _ms60 --seqs tune
python run_tracker.py --det-dir dets_ms100 --tag _ms100 --seqs tune
python eval_mot.py --tune --name ms_tune sort_yolo sort_yolo_i960 sort_yolo_ms40 sort_yolo_ms60 sort_yolo_ms100
python run_bytetrack.py --cfg botsort --high 0.5 --buffer 60 --imgsz 960 --name botsort_tuned_i960
```

**10-5 조정용 결과 (토 23:25, IDF1 평균):** 960 .527, 기준 40 .472, **기준 60 .533**, 기준 100 .527. 규칙대로 **기준 60**(60픽셀보다 작은 상자는 960, 큰 상자는 640)을 고릅니다. 기준 40이 나쁜 것은 40\~60픽셀 상자를 640에서 가져오면 다시 놓치기 때문으로 보입니다. 조정용에는 큰 보행자가 132개뿐이라, 큰 물체에서 얻는 이득은 평가용에서 더 잘 드러날 것으로 봅니다.

```
python run_tracker.py --det-dir dets_ms60 --tag _ms60
python eval_mot.py --name final_eval sort_yolo sort_yolo_i960 sort_yolo_ms60 botsort_tuned botsort_tuned_i960
python det_recall.py --name det_recall_ms_eval dets dets_i960 dets_ms60
```

**10-5 평가용 결과 (토 23:27, 전체 행 MOTA / IDF1 / IDSW):**

| 방법 | 보행자 | 승용차 |
| --- | --- | --- |
| 내 SORT + 640 | .329 / .439 / 80 | .596 / .722 / 23 |
| 내 SORT + 960 | .373 / .457 / 88 | .620 / .705 / 28 |
| 내 SORT + 기준 60 (선택) | .372 / .467 / 90 | .597 / .700 / 27 |
| BoT-SORT + 640 | .334 / .440 / 59 | .635 / .751 / 12 |
| **BoT-SORT + 960** | **.387 / .477** / 82 | **.651** / .742 / 17 |

- 960은 두 추적기를 모두 올렸습니다(보행자 MOTA 내 SORT +.044, BoT-SORT +.053). 이번 실험의 핵심 기여는 탐지 쪽 개선이고, 추적기 종류와 상관없이 효과가 있습니다.
- 조정용에서 고른 기준 60은 예상대로 큰 보행자 재현율을 .75에서 .86으로 되돌렸습니다. 그러나 큰 보행자는 정답의 2.7%뿐이라 MOTA는 960과 같고, 밤 승용차 MOTA는 .228에서 .116으로 떨어졌습니다(정밀도 .69 → .57). 평가용에서는 960과 차이가 없습니다.
- 같은 960 탐지를 쓰면 BoT-SORT가 내 SORT보다 앞섭니다. 앞에서 내 SORT가 보행자에서 앞선 것은 탐지 입력이 달랐기 때문입니다.

**10-7에서 960 탐지를 쓴 이유 (규칙과 다른 점):** 규칙으로는 기준 60을 골랐지만, 10-7의 추적기 실험은 960 탐지 위에서 했습니다. 조정용 차이가 .005(.533 대 .527)로 작고, 기준 60은 640과 960으로 두 번 추론해야 하며, 평가용에서도 960과 차이가 없었기 때문입니다. 마지막 이유는 평가용을 본 뒤의 판단이라 규칙에서 벗어나므로, 보고서에 이 점을 그대로 적습니다.

**10-6. BoT-SORT가 앞서는 이유 확인: 카메라 움직임 보정 끄기**

- 근거: 640에서 같은 설정(high 0.5, buffer 60)의 ByteTrack과 BoT-SORT 차이는 카메라 움직임 보정(GMC)과 칼만 상태 정의뿐인데, BoT-SORT가 보행자 MOTA +.018, 승용차 +.029, 승용차 IDSW 22 → 12로 앞섰습니다. 카메라가 자율주행으로 움직이는 차에 달려 있어 보정이 효과를 냈을 가능성이 큽니다.
- BoT-SORT 960에서 보정만 끄고 비교합니다. 무엇을 내 SORT에 넣을지는 조정용 결과로 정하고, 평가용은 보고서에 씁니다.

```
tar -xf .\termproject_scripts.zip -C C:\autonomous run_bytetrack.py
python run_bytetrack.py --cfg botsort --high 0.5 --buffer 60 --imgsz 960 --gmc none --name botsort_tuned_i960_nogmc
python eval_mot.py --tune --name gmc_tune sort_yolo_i960 botsort_tuned_i960 botsort_tuned_i960_nogmc
python eval_mot.py --name gmc_eval sort_yolo_i960 botsort_tuned_i960 botsort_tuned_i960_nogmc
```

**10-6 결과 (토 23:33, BoT-SORT 960 보정 켬 / 끔):** 조정용 보행자 MOTA .475 / .450, 비 오는 날 보행자 .365 / .306, IDF1 평균 .539 / .534. 보정을 끄면 내 SORT 960(.527, 보행자 MOTA .463)과 거의 같아집니다. 평가용 보행자 MOTA / IDF1 / IDSW는 .387 / .477 / 82에서 .371 / .471 / 74로, 내 SORT 960(.373 / .457 / 88)과 같은 수준이 됩니다. 승용차는 .651에서 .646으로 조금만 떨어졌습니다.

- 결론: 같은 탐지를 넣었을 때 BoT-SORT가 앞서는 이유의 대부분은 카메라 움직임 보정입니다. 그래서 10-7에서 이 보정을 내 SORT에 직접 넣습니다.

### 10-4. 일요일 오전: P2 평가와 OC-SORT

P2 학습이 끝나면 같은 방식으로 조정용 비교에 넣고, 고른 방법만 평가용 8개로 평가합니다. 이어서 직접 만든 SORT에 OC-SORT의 ORU·OCR을 넣어 같은 규칙으로 고르고 평가합니다. 명령은 결과를 본 뒤 여기에 이어서 적습니다.

**P2 학습 결과 (토 23:21, 0.93시간):** Town02 검증 mAP50 .386 / mAP50-95 .232, 보행자 mAP50 .376. 기존 YOLOv8n(.400 / .246, 보행자 .37)과 비슷하거나 조금 낮고, 계산량은 16.8 GFLOPs로 약 두 배입니다. 검증 점수만으로는 나아졌다고 보기 어려워, 추적 점수로 조정용에서 비교합니다. 960 입력과도 같이 봅니다.

```
python cache_detections_plus.py --weights runs/detect/carla_y8n_p2_e100/weights/best.pt --out dets_p2 --seqs tune
python cache_detections_plus.py --weights runs/detect/carla_y8n_p2_e100/weights/best.pt --imgsz 960 --out dets_p2_i960 --seqs tune
python det_recall.py --tune --name det_recall_p2 dets dets_i960 dets_p2 dets_p2_i960
python run_tracker.py --det-dir dets_p2 --tag _p2 --seqs tune
python run_tracker.py --det-dir dets_p2_i960 --tag _p2_i960 --seqs tune
python eval_mot.py --tune --name p2_tune sort_yolo sort_yolo_i960 sort_yolo_p2 sort_yolo_p2_i960
```

**P2 조정용 결과 (토 23:24, 전체 행 MOTA / IDF1):** 640 보행자 .201 / .374·승용차 .541 / .626 (IDF1 평균 .500), 960 .463 / .485·.557 / .569 (**.527**), P2 .309 / .391·.616 / .610 (.501), P2 + 960 .428 / .423·.625 / .625 (.524). 규칙대로 960을 그대로 씁니다. 차이는 .003으로 작지만, P2는 계산량이 두 배이고 이 과제의 중심인 보행자 점수가 더 낮습니다. P2는 승용차 오탐을 줄였습니다(맑은 날 승용차 MOTA -.21 → .54). 보고서 비교표를 위해 P2 두 가지도 평가용에서 채점하되, 고른 방법은 960입니다.

```
python cache_detections_plus.py --weights runs/detect/carla_y8n_p2_e100/weights/best.pt --out dets_p2
python cache_detections_plus.py --weights runs/detect/carla_y8n_p2_e100/weights/best.pt --imgsz 960 --out dets_p2_i960
python run_tracker.py --det-dir dets_p2 --tag _p2
python run_tracker.py --det-dir dets_p2_i960 --tag _p2_i960
python eval_mot.py --name p2_eval sort_yolo sort_yolo_i960 sort_yolo_p2 sort_yolo_p2_i960
python det_recall.py --name det_recall_p2_eval dets dets_i960 dets_p2 dets_p2_i960
```

**P2 평가용 결과 (토 23:31, 전체 행 MOTA / IDF1 / IDSW):** P2 보행자 .299 / .449 / 76·승용차 .556 / .682 / 22, P2 + 960 보행자 .370 / .501 / 92·승용차 .566 / .692 / 28. 640(.329 / .439, .596 / .722)과 960(.373 / .457, .620 / .705)보다 MOTA가 낮습니다. 작은 보행자 재현율도 P2 .35로 640(.37)과 같거나 낮아, P2 층이 이번 데이터의 작은 보행자를 더 찾지 못했습니다. 밤 승용차 정밀도는 .63에서 .54로 떨어졌습니다. 조정용에서 P2가 승용차에 좋았던 점은 평가용에서 다시 나타나지 않았고, 규칙으로 960을 고른 것이 맞았습니다.

- 짐작(확인 안 함): P2 층은 사전학습 가중치 없이 처음부터 배웠고, 우리 작은 상자(높이 15\~40픽셀)는 VisDrone 물체보다 커서 기존 8픽셀 칸으로도 어느 정도 잡히는 것으로 보입니다.

### 10-7. 일요일 오전: 내 SORT에 논문 방법 4개 넣기

10-6에서 보정이 BoT-SORT 우위의 원인으로 확인되어, 내 SORT에 아래 네 가지를 켜고 끌 수 있게 넣었습니다. 기본값은 모두 꺼짐이고, 끈 상태의 결과는 이전 sort\_tracker.py와 똑같습니다(가짜 데이터로 확인).

- **카메라 움직임 보정 (--gmc, BoT-SORT):** gmc.py가 프레임마다 특징점을 광학 흐름으로 따라가 RANSAC으로 화면 이동 행렬을 구하고, 예측 상자를 그만큼 옮깁니다. 계산 결과는 gmc 폴더에 저장되어 두 번째부터는 다시 계산하지 않습니다.
- **상자 크기 비례 칼만 잡음 (--noise scaled, DeepSORT·BoT-SORT):** 고정 잡음 대신 상자 너비·높이에 비례(위치 1/20, 속도 1/160)하게 바꿉니다. 작은 보행자와 큰 승용차를 같은 잡음으로 다루는 문제를 줄입니다.
- **ORU (--oru, OC-SORT):** 놓쳤다가 다시 찾으면, 마지막 관측과 지금 관측을 직선으로 이은 가상 관측으로 칼만을 다시 갱신해 놓친 동안 쌓인 속도 오차를 지웁니다.
- **OCR (--ocr, OC-SORT):** 첫 매칭에서 짝을 못 찾은 트랙을 예측 상자 대신 마지막으로 본 상자로 한 번 더 매칭합니다. 가림 직후 ID 바뀜을 줄이는 방법입니다.

고르는 방법은 지금까지와 같습니다. 조정용 2개에서 16조합(켜고 끄기 2^4)을 모두 돌려 IDF1 평균으로 고르고, 같으면 MOTA로 고릅니다. 고른 조합만 평가용에서 채점합니다. base 행은 기존 sort\_yolo\_i960과 같아야 합니다(IDF1 평균 .527, 보행자 MOTA .463).

```
tar -xf .\termproject_scripts.zip -C C:\autonomous sort_tracker.py run_tracker.py gmc.py tune_options.py
python tune_options.py
python tune_options.py --eval <고른 조합 이름>
```

**10-7 조정용 결과 (토 23:42, IDF1 평균):** base .527(기존 960과 같음, 확인), 카메라 보정 + ORU + OCR **.549**(선택), 카메라 보정 + OCR .546, 카메라 보정 + 크기 비례 잡음 + OCR .531. 하나만 켜면 OCR .526, ORU .527, 카메라 보정 .496, 크기 비례 잡음 .497로 base보다 낫지 않습니다.

- 카메라 보정은 혼자 쓰면 비 오는 날 승용차 IDF1이 .607에서 .536으로 떨어지지만, OCR과 같이 쓰면 .650으로 오릅니다. 보정한 예측이 빗나간 트랙을 OCR이 마지막으로 본 상자로 다시 잡아 주는 것으로 보입니다(짐작).
- 크기 비례 잡음은 승용차는 조금 좋아지지만 맑은 날 보행자 IDF1을 .568에서 .470으로 떨어뜨려 쓰지 않습니다. 작은 보행자 상자에서 잡음이 너무 작아져 매칭 범위가 좁아진 것으로 보입니다(짐작).
- 이득 .022는 대부분 비 영상에서 나왔습니다(보행자 IDF1 .340 → .363, 승용차 .607 → .650).

평가용에서는 고른 조합과, 보고서 절제 표를 위해 그 구성 요소와 크기 비례 잡음도 같이 채점합니다. 평가용 결과는 고르는 데 쓰지 않습니다.

```
tar -xf .\termproject_scripts.zip -C C:\autonomous tune_options.py
python tune_options.py --eval gmc-oru-ocr,gmc-ocr,gmc,oru,ocr,scaled
```

**10-7 평가용 결과 (토 23:45, 전체 행 MOTA / IDF1 / IDSW):**

| 방법 | 보행자 | 승용차 |
| --- | --- | --- |
| 내 SORT 960 (base) | .373 / .457 / 88 | .620 / .705 / 28 |
| + 보정 + ORU + OCR (선택) | .384 / .481 / 96 | .623 / .737 / 22 |
| + 보정 + OCR | .385 / .482 / 94 | .624 / .738 / 23 |
| + 보정 | .383 / .469 / 101 | .627 / .721 / 21 |
| + OCR | .372 / .466 / 94 | .618 / .728 / 26 |
| + ORU | .372 / .456 / 94 | .620 / .705 / 29 |
| + 크기 비례 잡음 | .373 / .455 / 101 | .627 / .714 / 28 |
| BoT-SORT 960 (참고) | .387 / .477 / 82 | .651 / .742 / 17 |

- 고른 조합은 평가용에서도 base보다 좋아, 보행자 IDF1 +.024, 승용차 IDF1 +.032, 승용차 ID 바뀜 28 → 22입니다. 보행자 IDF1은 BoT-SORT 960과 같아졌고, 승용차 MOTA는 아직 낮습니다.
- 효과는 카메라 보정과 OCR에서 나오고, ORU는 평가용에서 거의 차이가 없습니다. 보정은 MOTA를, OCR은 IDF1을 주로 올립니다.
- 비 오는 날 보행자 IDF1은 .307에서 .285로 떨어졌습니다. 조정용 비 영상과 다른 결과로, 비 보행자는 탐지 재현율이 낮아(작은 보행자 약 .1) 추적기로 메우기 어렵습니다.
- 처음(640, 기본 SORT) .329 / .439와 비교하면 보행자 MOTA +.055, IDF1 +.042입니다. 실험 단계는 여기서 끝내고 보고서로 넘어갑니다.

## 11단계: 보고서 초안과 검토

보고서 초안은 Claude 문서 [텀프로젝트 보고서 초안](https://claude.ai/artifact/EYe2n4FkdUiB3LKmA83Khu)에 있습니다(8개 절, 표 5개, 그림 자리 2곳, 참고문헌 8개). 공지 항목 기준으로 검토한 결과는 아래와 같습니다.

**공지 기준 검토 (일 00:05):**

| 공지 항목 | 지금 상태 | 할 일 |
| --- | --- | --- |
| CARLA 데이터 획득 (필수) | 충분함: 동기 모드로 직접 수집, instance 카메라로 정답 자동 생성 | 없음 |
| 문제 정의 | 명확함: 작은 보행자 71%, 비·밤, 카메라 움직임을 숫자로 제시 | 없음 |
| 인식 알고리즘 설명 | 충실하지만 글로만 되어 있음 | 탐지 → 예측 → 매칭 → 갱신 흐름도 1개 (선택) |
| 수업 적용 | 연결은 맞지만 얕음, "온라인 추적" 칸은 채우기용으로 보임 | 수업에서 온 것(13주 칼만·IoU+헝가리안, 12주 YOLO·instance 라벨)과 논문에서 온 것(카메라 보정·OCR)을 나눠 쓰기 |
| 성능 개선 | 보행자 MOTA +.055 중 +.044는 960 추론, 추적기 개선은 MOTA +.011·IDF1 +.024, BoT-SORT 수준, 비 보행자 IDF1 하락 | 개선된 영상 수 세기, 960 재학습 (제안) |
| A4 5쪽 이내 PDF | 넘음 (표 7개, 그림 2장을 넣으면 약 7쪽으로 짐작) | 표 합치기·줄이기 |

> **참고:** 아래 "남은 일"은 일요일 계획을 바꾸기 전의 기록입니다. 실제로는 12\~18단계로 이어서 진행했습니다.

**남은 일 (순서대로):**

1. 보고서 5쪽으로 고치기: 효과 없던 방법 표를 표 2·3에 합치고, 표 1·4를 줄이고, 수업 적용 표를 두 줄 글로 바꿉니다. 5절의 "960이 조정용에서 가장 높았다"는 문장을 10-5와 10-7 앞의 설명대로 고칩니다.
2. 평가용 8개 영상 가운데 최종 방법이 기본 SORT 960보다 좋아진 영상 수를 셉니다. 차이가 .01\~.03이라 통계 검정 대신 쓰는 근거입니다. 명령은 정한 뒤 여기에 적습니다.
3. (제안, Jinn 결정 대기) YOLOv8n을 입력 960으로 다시 학습합니다. 근거는 FixRes(Touvron 외, NeurIPS 2019): 학습과 추론 해상도가 다르면 물체 크기 분포가 어긋나 정확도가 떨어집니다. 1280 추론에서 큰 보행자 재현율이 .86에서 .43으로 떨어진 것이 같은 현상입니다. 학습은 1\~2시간으로 짐작하고(P2 학습이 약 1시간), 좋아지지 않아도 보고합니다. 이때 960 탐지 + 추적기 전체 처리 속도(fps)도 재서 "실시간" 근거로 씁니다.
4. 그림 넣기: 5절에 fig1과 데모 한 장면(seq04\_clear), 6절에 fig6과 ID 바뀜 장면(IoU seq04 f0200\~f0206 또는 SORT seq04 f0531\~f0532). fig1은 개선 전 결과로 만든 그림이라, make\_figures에 960과 최종 조합을 넣어 다시 그릴지 정합니다.
5. PDF로 내보내 5쪽 이하인지 확인하고, 데모 영상과 함께 12/14(월) 23:59까지 제출합니다.

## 12\~18단계 들어가기 전에: 재학습·표적 데이터·새 시험 계획

11단계까지의 초안을 검토한 결과, 개선 폭의 대부분이 960 추론에서 나왔고 평가용 8개를 여러 번 보고 골랐다는 두 가지 약점이 있었습니다. 12\~18단계는 두 외부 검토(첫 검토안, v2)를 우리 파일과 대조해 고친 계획이며, 고친 곳은 각 단계에 이유를 적었습니다.

### 목표와 방향

**최종 목표:** 공지의 "수업 내용의 적용 및 본인의 노력을 통한 성능 개선"을, 설정을 고를 때 쓰지 않은 새 시험 영상에서 숫자로 보여 주는 것입니다. 지금 초안은 두 가지가 약합니다. 개선 폭(보행자 MOTA +.055)의 대부분(+.044)이 960 추론에서 나왔고, 평가용 8개를 여러 번 보고 골랐습니다. 오늘은 이 두 가지를 바로잡습니다.

**풀려는 문제 (연구 질문):** 실패 분석에서 확인한 병목은 두 가지입니다. 비 오는 날 작은 보행자를 못 찾고(재현율 .24), 밤에는 승용차 오탐이 많습니다. 그래서 다음 두 가지를 묻습니다.

1. 학습도 960 해상도로 하면(미세조정) 작은 보행자를 더 찾는가?
2. CARLA에서 비·밤 조건을 정해 찍고, 그중 어려운 프레임을 골라 학습에 넣으면(표적 샘플링) 비 보행자와 밤 승용차가 나아지는가?

마지막으로 두 개선이 추적 점수(MOTA·IDF1)로 이어지는지도 봅니다.

**본인 노력으로 내세울 것 3가지**

1. **학습 해상도 미세조정과 대조군 설계:** 학습 없음 640·960(A0·A1), 640 추가 학습(B0), 960 추가 학습(B1)을 나란히 둬서, "학습을 더 한 효과"와 "해상도 효과"를 나눕니다. 수업 12-2·12-3 YOLO 학습의 응용입니다.
2. **조건 통제 수집과 표적 샘플링 규칙(직접 설계):** 수업 12-3의 instance 카메라 자동 라벨을 써서 비·밤 영상을 찍고, 10프레임마다 어려운 프레임을 고르는 규칙을 만듭니다. 같은 수의 무작위 선택(C2)과 비교합니다.
3. **내 SORT에 저신뢰도 복구와 모호성 차단 추가 (조건부):** ByteTrack의 두 번째 매칭을 변형해, 이미 확인된 트랙에만 확신도 0.1\~0.3 탐지를 잇고, 후보가 애매하면 거절합니다. 12-1 점검에서 효과 가능성이 있을 때만 합니다.

**미리 정한 판정 기준 (예상치가 아님):** 새 시험용에서 A1(어제 최종 입력) 대비 비 작은 보행자 재현율 +.10 이상, 밤 승용차 정밀도 +.05 이상, 6칸(보행자·승용차 × 맑음·비·밤) IDF1 평균 상승을 목표로 봅니다. 맑은 날 승용차 MOTA나 밤 승용차 정밀도가 A1보다 .03 넘게 떨어지면 그 후보는 고르지 않습니다. 목표에 못 미쳐도 결과를 그대로 보고하고 원인을 씁니다.

**정직한 평가 규칙:** 기존 10개 영상은 이제 "개발용"(실패 분석과 지난 수치 재현)으로만 부릅니다. 고르는 것은 새 조정용 3개로만 하고, 설정을 frozen.json으로 고정한 뒤 새 시험용 6개를 한 번만 채점합니다. v2.py가 frozen.json이 없으면 시험용 실행을 막습니다.

### 시간표 (추정)

학습 시간은 어제 YOLO26n이 640에서 epoch당 약 30초였던 기록으로 짐작한 값입니다. 13단계 스모크 결과를 보고 다시 계산합니다. CARLA와 학습은 동시에 돌리지 않습니다(GPU 메모리 부족, 둘 다 느려짐).

| 시간 | 할 일 | 쓰는 것 |
| --- | --- | --- |
| 01:15\~01:30 | 12-0 준비, 13단계 스모크(1 epoch) | GPU |
| 01:30\~02:40 | 13단계 B0·B1 학습. 그동안 12-1 점검 | GPU + CPU |
| 02:40\~04:40 | 14단계 CARLA 수집 21개(조정 3, 시험 6, 학습 클립 12) | CARLA |
| 04:40\~05:10 | 학습 데이터 만들기·라벨 확인, 조정용 탐지 캐시 A0·A1·B0·B1 | CPU + GPU 짧게 |
| 05:10\~06:50 | C1·C2 학습. 그동안 조정용 추적·채점, 16단계 복구 시험 | GPU + CPU |
| 06:50\~07:40 | 15·16단계 C1·C2 캐시, 고르기, 고정 | GPU 짧게 |
| 07:40\~08:40 | 17단계 시험용 1회, BoT-SORT 비교, 속도, 부호 검정 | GPU |
| 08:40\~13:00 | 18단계 보고서 5쪽 다시 쓰기, 그림 |  |
| 13:00\~15:00 | 보고서·가이드 점검, PDF 만들기 |  |
| 15:00\~23:59 | 여유 (다시 실행·수정) |  |

시간이 모자라면 줄이는 순서: C2(균등 대조군) → 16단계 → Town01 시험 영상 3개. C2를 빼면 "표적 샘플링이 무작위보다 낫다"는 주장은 하지 않습니다.

### 폴더 구조 (새로 생기는 것)

```text
C:\autonomous\                 기존 그대로 (seqs, dets*, results, runs, dataset)
  tp_paths.py, v2.py ...       새 스크립트 (zip에 같이 들어 있음)
  upgrade_v2\
    runs\                      B0·B1·C1·C2 학습 결과
    seqs\ dets\ gmc\ results\  새 조정용 3개와 그 탐지·결과
    test\seqs\ dets\ gmc\ results\   새 시험용 6개 (고정 전에는 열지 않음)
    train_clips\               학습용 클립 12개
    dataset_targeted\ dataset_uniform\  고른 학습 사진 (jpg+txt, 기존 dataset/train과 같은 방식)
    check\                     12-1 점검 그림
    frozen.json                17단계에서 고정한 설정
```

**v2 검토와 다르게 한 점:** v2는 기존 스크립트를 복사한 뒤 경로 글자를 바꾸는 방식(prepare\_tools\_v2)인데, 놓친 경로가 있으면 조용히 기존 데이터를 읽는 위험이 있습니다. 그래서 기존 스크립트 7개(run\_tracker, eval\_mot, cache\_detections\_plus, det\_recall, gmc, run\_bytetrack, tune\_options)가 폴더 위치를 tp\_paths.py 한 곳에서 읽게만 바꿨습니다. 그냥 실행하면 기존 폴더 그대로이고, `python v2.py tune ...`으로 실행하면 새 조정용, `python v2.py test ...`면 새 시험용을 씁니다. 새 데이터로 돌 때는 첫 줄에 `[데이터: 새 조정용]`이 찍힙니다. run\_bytetrack에는 `--weights`만 추가했습니다(새 모델로 BoT-SORT 비교용).

## 12단계: 준비와 점검

**12-0 준비 (CARLA 꺼진 상태)**

```bat
cd C:\autonomous
.venv\Scripts\activate
tar -xf .\termproject_scripts.zip -C C:\autonomous
mkdir upgrade_v2
python -m pip freeze > upgrade_v2\requirements_snapshot.txt
```

이번에는 zip 전체를 풀어 덮어씁니다. 기존 스크립트 내용은 위 7개의 경로 줄만 바뀌었고 계산은 그대로입니다. 바로 다음 13단계 스모크 학습을 시작하고, 학습이 도는 동안 새 터미널을 열어 12-1을 합니다.

**12-1 점검 (학습 중에 새 터미널에서, CPU만 씀)**

새 터미널에서도 먼저 `cd C:\autonomous`와 `.venv\Scripts\activate`를 합니다.

| 순서 | 명령 | 보는 것 | 판단 |
| --- | --- | --- | --- |
| 1 | `python eval_mot.py --name check_same sort_yolo_i960_gmc-oru-ocr` | 보행자 .384/.481, 승용차 .623/.737이 그대로인지 | 같으면 경로 수정이 기존 결과를 바꾸지 않은 것 |
| 2 | `python check_v2.py weather` | 학습 사진의 날씨별 수, 작은 보행자 수 | 비·밤 사진이 적으면 14단계 근거가 됨 |
| 3 | `python check_v2.py headlight` | upgrade\_v2\\check의 학습용 밤 사진과 평가용 밤 영상 | 학습 수집(collect\_od)은 전조등을 켜지 않고 평가 영상은 켬. 차이가 보이면 밤 오탐의 원인 가설이 됨 |
| 4 | `python check_v2.py lowconf` | 확신도 0.1\~0.3 탐지로 더 찾을 수 있는 정답 비율 | 보행자 추가 비율이 2% 미만이면 16단계는 하지 않음 |
| 5 | `python check_v2.py nightfp` | 밤 승용차 오탐 종류(다른 차종, 평가 제외 작은 차, 중복, 위치 오차, 배경) | 배경 비율이 높으면 밤 데이터 보강이 맞는 방향 |

**v2와 다르게 한 점:** v2는 비 보행자 정답 30\~50건과 밤 오탐 30\~50건을 눈으로 분류하라고 했는데, 시간이 오래 걸리고 사람마다 기준이 흔들립니다. 그래서 nightfp가 정답과 겹치는 정도로 자동 분류하고, 배경 오탐 12장만 잘라 저장해 눈으로 확인합니다. 기존 정답은 지우거나 바꾸지 않습니다.

**12-1 결과 (일 01:39)**

| 점검 | 결과 | 판단 |
| --- | --- | --- |
| check\_same | 보행자 .384/.481, 승용차 .623/.737 | 어제와 같음. 경로 수정은 결과를 바꾸지 않음 |
| weather | 학습 사진 맑음·흐림 42%, 비 28%, 밤 30%. 비 작은 보행자 999개 | 비·밤 사진이 수로 부족하지는 않음. 14단계는 "양"이 아니라 "맵·전조등·작은 보행자 비중" 가설로 시험하고, C2(균등)가 "그냥 더 많은 데이터" 효과를 가르는 대조군으로 중요해짐 |
| lowconf | 보행자 추가 5.1%(맑음 5.6, 비 4.1, 밤 5.4), 승용차 3.0%. 낮은 구간 탐지 중 정탐은 보행자 30%, 승용차 11% | 2% 기준을 넘어 16단계 진행. 낮은 구간 탐지의 70%가 오탐이라 T2(모호성 차단)가 중요 |
| nightfp | 밤 승용차 정밀도 .69, 오탐 170개 = 다른 차종 33%, 위치 오차 28%, 배경 28%, 작은 차 7%, 사람 4% (01:44 사람 종류를 추가해 다시 분류. 사진으로 본 배경 오탐은 소화전, 어두운 물체 가장자리, 사람 머리만 잡은 상자 등) | 배경 오탐은 1/3 이하이고, 어두운 사람을 차로 부르는 경우는 4%로 작음. 트럭·버스를 승용차로 잘못 부르는 것과 상자 위치 오차가 비슷하게 큼. 15단계에서 후보마다 nightfp를 다시 돌려 어느 종류가 줄었는지 봄 |
| 비 보행자 | 정답 4,209개 중 확신도 0.3 이상으로 찾은 것 1,297개(31%) | 가장 큰 약점. 14단계 표적 점수(비 작은 보행자 3배)가 맞는 방향 |

판정 규칙(12-2)은 결과를 보고 바꾸지 않습니다. 추가한 것은 15단계에서 후보마다 lowconf·nightfp를 같이 돌리는 진단뿐입니다.

**12-2 미리 정한 규칙 (결과를 보기 전에 고정)**

- **탐지 후보:** A0(기존, 640 추론), A1(기존, 960 추론), B0, B1, C1, C2(시간이 되면). B0\~C2는 모두 960으로 추론합니다.
- **추적 설정:** 어제 고른 내 SORT 그대로(카메라 보정 + ORU + OCR, det-thr 0.3, max-age 30, min-hits 3, IoU 0.3). 탐지기만 바꿔서 비교합니다.
- **고르는 기준:** 새 조정용에서 6칸 IDF1 평균(macro)이 가장 높은 후보. 차이가 .005 이하이면 비 작은 보행자 재현율이 높은 쪽, 그다음 빠른 쪽.
- **제외 기준:** 맑은 날 승용차 MOTA나 밤 승용차 정밀도가 A1보다 .03 넘게 낮으면 고르지 않음.
- **16단계 채택 기준:** 고른 탐지기에서 복구(T1·T2)가 6칸 IDF1 평균을 .005 넘게 올릴 때만 채택.
- **보고:** 기존 방식(영상을 합친 MOTA·IDF1)도 같이 보고합니다. 조정용 3개는 날씨마다 1개뿐이라 표본이 작다는 점을 한계로 씁니다.

## 13단계: 960 미세조정 (B0·B1, CARLA 불필요)

| ID | 시작 가중치 | 데이터 | 추가 학습 | 학습 해상도 | 추론 해상도 | 보는 효과 |
| --- | --- | --- | --: | --: | --: | --- |
| A0 | 기존 best.pt | 기존 | 0 | 640 | 640 | 시작점 |
| A1 | 기존 best.pt | 기존 | 0 | 640 | 960 | 어제 최종 입력 |
| B0 | 기존 best.pt | 기존 | 30 epoch | 640 | 960 | A1→B0: 학습을 더 한 효과 |
| B1 | 기존 best.pt | 기존 | 30 epoch | 960 | 960 | B0→B1: 학습 해상도 효과 |
| C1 | 기존 best.pt | 기존 + 표적 1,080장 | 30 epoch | 960 | 960 | B1→C1: 데이터 보강 효과 |
| C2 | 기존 best.pt | 기존 + 균등 1,080장 | 30 epoch | 960 | 960 | C2→C1: 표적 샘플링 효과 |

모두 같은 시작 가중치, AdamW lr0 0.001, batch 8, seed 0, 30 epoch를 씁니다. B1·C1·C2는 B1을 이어 학습하지 않고 각각 기존 best.pt에서 따로 시작합니다.

```bat
python train_v2.py B1 --smoke
python train_v2.py B0 B1
```

- **스모크 확인:** `CUDA:0`, train 3,820장·val 600장, loss가 숫자로 줄어드는지, GPU 메모리(`GPU_mem`), epoch 하나의 시간. 이 시간을 알려 주시면 시간표를 다시 계산합니다.
- **스모크 결과 (일 01:37):** CUDA:0, train 3,820장·val 600장, GPU\_mem 2.31G, 960 학습 56초 + 검증 23초 = epoch당 약 80초. 예상: B1 30 epoch 약 40분, B0(640) 약 18분, 합쳐 약 1시간(02:40쯤 끝). C1·C2는 학습 사진이 4,900장이라 각각 약 48분. 1 epoch 뒤 mAP50 .364는 워밍업 직후라 기존 .400보다 낮은 것이 정상이고, 비교는 30 epoch 뒤 last.pt로 합니다. ultralytics 업데이트 안내는 무시합니다(버전 고정).
- **메모리 부족(OOM)이면:** `--batch 4`로 바꾸고 B0·B1·C1·C2 모두 같은 batch로 맞춥니다. Windows 데이터로더 오류면 `--workers 2` 또는 `0`.
- **v2와 다르게 한 점:** 비교에는 best.pt 대신 **last.pt**를 씁니다. best.pt는 학습 중 검증 점수로 고르는데, B0는 640, B1은 960으로 검증해서 고르는 기준이 서로 다릅니다. 30 epoch로 고정하고 마지막 가중치를 쓰면 이 차이가 없어집니다.
- **근거:** SNIP(Singh & Davis, CVPR 2018)은 학습과 추론의 물체 크기가 다르면 탐지가 나빠짐을, FixRes(Touvron 외, NeurIPS 2019)는 시험 해상도로 미세조정하면 그 차이가 줄어듦을 보였습니다. 우리 실험에서는 960 추론만으로 보행자 MOTA가 올랐고 1280은 오히려 떨어졌는데, 모델이 640에 맞춰 학습됐기 때문일 수 있습니다. 이 가설을 B1로 시험합니다.

**13단계 결과 (일 02:31, 검증 600장, mAP50 / mAP50-95)**

| 가중치 · 검증 해상도 | 전체 | 보행자 | 승용차 |
| --- | --- | --- | --- |
| 기존 best.pt · 640 (A0) | .400 / .246 | .372 / .187 | .609 / .479 |
| 기존 best.pt · 960 (A1) | .391 / .236 | .418 / .212 | .613 / .445 |
| B0 last.pt · 640 | .360 / .233 | .342 / .172 | .608 / .472 |
| B1 last.pt · 960 | .409 / .267 | .445 / .245 | .629 / .500 |

- 960으로 추론만 키우면(A1) 보행자는 오르지만(.372→.418) 승용차 mAP50-95는 떨어짐(.479→.445). 학습과 추론 해상도가 다르면 물체 크기가 달라 보이는 문제(FixRes)와 맞는 모습.
- 960으로 학습까지 하면(B1) 둘 다 회복: A1 대비 보행자 +.027, 승용차 mAP50-95 +.055. 960 재학습의 효과가 검증 데이터에서 확인됨.
- 640 재학습(B0)은 나아지지 않음. last.pt 정밀도가 .519로 best.pt(.647)보다 낮아 마지막 epoch 흔들림이 큼. 같은 해상도로 더 돌리는 것만으로는 효과가 없다는 대조군 결과.
- B1도 last.pt(.409)가 best.pt(.422)보다 조금 낮지만, 미리 정한 규칙대로 last.pt로 비교함. 검증 600장은 Town02 정지 사진이라 최종 선택은 15단계 조정용 영상 추적 점수로 함.

## 14단계: 새 영상 수집과 표적 데이터 (CARLA 켜고)

B0·B1 학습이 끝난 뒤 CARLA를 켭니다.

```bat
python collect_v2.py tune --only seq11 --show
python collect_v2.py all
```

- 첫 줄은 조정용 맑음 1개만 화면을 보며 찍어 확인합니다. 괜찮으면 둘째 줄로 나머지를 모두 찍습니다(이미 찍은 것은 건너뜀).
- **찍는 것:** 조정용 3개(Town02 맑음·비·밤, seed 101\~103), 시험용 6개(Town02·Town01 × 맑음·비·밤, seed 201\~206), 학습용 클립 12개(Town03·Town05·Town10HD × 비·밤 × 2, seed 301\~312, 900프레임). 날씨·전조등·카메라·정답 규칙은 collect\_sequences.py의 record()를 그대로 부르므로 기존 평가 영상과 같습니다. 학습용 밤 클립도 전조등을 켜므로 12-1의 전조등 차이가 함께 해결됩니다.
- **중간에 멈추면:** `python collect_v2.py all`을 다시 실행하면 끝난 영상은 건너뛰고, 덜 찍힌 폴더는 `_incomplete`로 이름을 바꾼 뒤 다시 찍습니다. 맵 로딩 오류가 반복되면 `--only 이름`으로 하나씩 찍습니다.
- 시험용 폴더(upgrade\_v2\\test)는 17단계 전까지 열어 보지 않습니다. 영상이 마음에 안 들어도 다시 찍지 않고, 프레임 누락 같은 기술적 실패만 다시 찍습니다.

```bat
python build_dataset_v2.py
python check_labels.py C:/autonomous/upgrade_v2/dataset_targeted
```

- build\_dataset\_v2는 클립마다 10프레임 구간에서 1장씩, 짝수 구간은 점수가 가장 높은 프레임, 홀수 구간은 무작위로 고릅니다(표적). 균등은 모든 구간에서 무작위입니다. 점수는 비 = 3×작은 보행자(15\~40px) + 보행자, 밤 = 2×승용차 + 작은 보행자입니다.
- **확인:** 출력 표에서 targeted의 비 small\_ped와 밤 car가 uniform보다 분명히 많아야 합니다. 거의 같으면 샘플링이 의미가 없으니 알려 주세요. check\_labels로 30장을 눈으로 봅니다.
- 그다음 CARLA를 끄고 학습합니다.

**14단계 결과와 보강 (일 09:00\~09:10)**

- 수집 21개 완료. 밤사이 CARLA가 6번 꺼짐(대부분 맵을 불러오는 순간, seq23은 570장째). 반복 명령으로 다시 찍었고, 끊긴 폴더는 upgrade\_v2\_incomplete로 옮김(시험 채점이 폴더 안 영상을 모두 읽기 때문).
- 구간별 규칙(block) 결과: 사진 수는 표적·균등 모두 비 540, 밤 540. 그런데 표적이 균등보다 비 작은 보행자 +11%(1,109 대 995), 밤 승용차 +2%(808 대 790)뿐. 10프레임 안의 이웃 프레임이 거의 같아서 효과가 없음.
- 보강: 클립 전체에서 점수 순으로 고르는 규칙(topk, 고른 프레임끼리 5프레임 이상 간격, 나머지 무작위)을 추가. 근거: 작은 물체가 든 사진을 더 자주 학습하면 작은 물체 성능이 오름(Kisantal 외, 2019).
- 미리 정한 비율 선택 기준: 비 작은 보행자와 밤 승용차가 둘 다 균등보다 25% 이상 많은 가장 작은 비율(0.5 → 0.67 → 1.0). 1.0에서도 안 되면 1.0을 쓰고 한계로 보고. 균등(C2)은 그대로.

```bat
python train_v2.py C2
python build_dataset_v2.py --rule topk --dry-run
ren upgrade_v2\dataset_targeted dataset_targeted_block
python build_dataset_v2.py --rule topk --frac <고른 비율>
python check_labels.py C:/autonomous/upgrade_v2/dataset_targeted
python train_v2.py C1
```

비율별 결과(일 09:11, 균등 대비): 비 작은 보행자 / 밤 승용차 = 기존 구간 규칙 +11% / +2%, 0.5 +30% / +20%, 0.67 +37% / +25.2%, 1.0 +51% / +33%. 기준에 맞는 가장 작은 비율인 **0.67**을 C1에 씀(사진의 3분의 1은 무작위로 남음).

```bat
python train_v2.py C1 C2
```

**C2 학습 결과 (12/13 09:39, 30 epoch 0.54시간, 검증 Town02 600장, 960)**: all mAP50 .512 / mAP50-95 .330, Pedestrian .456 / .255, Car .632 / .481. 같은 검증에서 B1 last는 Pedestrian .445 / .245, Car .629 / .500이었음. 새 3개 도시(Town03·05·10HD) 영상을 더한 효과로 보행자와 트럭·버스 등이 올랐고, 승용차 mAP50-95는 약간 낮음. 마지막 epoch 줄과 best.pt 검증 값이 같아 last.pt를 그대로 씀. 최종 판단은 15단계 추적 점수로 함.

```bat
:: 창 1: C1 학습 (약 35분)
python train_v2.py C1
:: 창 2: C1 학습과 같이 돌려도 됨. C2 조정용 캐시와 last.pt 검증
python v2.py tune cache_detections_plus.py --weights upgrade_v2/runs/C2_i960_e30_b8_s0/weights/last.pt --imgsz 960 --out dets_C2
yolo val model=upgrade_v2/runs/C2_i960_e30_b8_s0/weights/last.pt data=data.yaml imgsz=960 batch=8
```

**C2 last.pt 별도 검증 (09:44, 960, batch 8)**: all .511 / .331, Pedestrian .456 / .257, Car .633 / .496. B1 last(Pedestrian .445 / .245, Car .629 / .500)와 비교하면 보행자는 조금 높고 승용차는 같은 수준. 학습 중 마지막 epoch 줄의 Car .481과 다른 것은 학습 중 검증과 별도 검증의 설정 차이 때문이며, 보고서 표는 B0·B1과 같은 방식인 별도 검증 값을 씀. dets\_C2 캐시(조정용 3개 × 600) 완료. C 드라이브 여유 공간 138GB(09:44).

## 15단계: 새 조정용에서 탐지기 고르기

C1·C2 학습이 시작되기 전에 GPU를 잠깐 써서 A0·A1·B0·B1의 조정용 탐지 캐시를 만듭니다(각 1\~2분).

```bat
python v2.py tune cache_detections_plus.py --weights runs/detect/carla_y8n_e100/weights/best.pt --imgsz 640 --out dets_A0
python v2.py tune cache_detections_plus.py --weights runs/detect/carla_y8n_e100/weights/best.pt --imgsz 960 --out dets_A1
python v2.py tune cache_detections_plus.py --weights upgrade_v2/runs/B0_i640_e30_b8_s0/weights/last.pt --imgsz 960 --out dets_B0
python v2.py tune cache_detections_plus.py --weights upgrade_v2/runs/B1_i960_e30_b8_s0/weights/last.pt --imgsz 960 --out dets_B1
```

C1·C2가 끝나면 같은 방식으로 dets\_C1, dets\_C2를 만듭니다. 그다음 `select_v2.py`가 후보마다 내 SORT(어제 설정)를 돌리고, 6칸 IDF1 평균·조건별 점수·비 작은 보행자 재현율·밤 승용차 정밀도를 한 표로 보여 주고 12-2 규칙대로 하나를 고릅니다. 탐지 캐시는 upgrade\_v2\\dets 아래에 생깁니다.

```bat
python v2.py tune select_v2.py detectors
python v2.py tune select_v2.py diag
```

- **detectors:** 캐시가 있는 후보만 비교합니다(C1·C2 전이면 A0·A1·B0·B1만). A1 캐시는 꼭 있어야 합니다(제외 기준). 선택은 upgrade\_v2\\results\\select\_v2.json에 저장되고, C1·C2 캐시를 만든 뒤 다시 실행하면 6개로 다시 고릅니다. 표의 "동점권"은 1등과 .005 이하 차이인 후보입니다.
- **diag:** 후보마다 lowconf·nightfp를 새 조정용에서 다시 냅니다. 고르는 데는 쓰지 않고, 어떤 오류(비 작은 보행자 놓침, 밤 차종 혼동·위치 오차·배경)가 줄었는지 보고서 분석에 씁니다.
- **스크립트 확인(일 01:55):** 가짜 데이터로 detectors·diag·recovery를 끝까지 돌려 표·선택·저장이 되는 것을 확인했습니다.

**잠정 결과 (12/13 09:32, C1·C2 학습 전, 후보 A0 A1 B0 B1)**

| 후보 | P맑음 | P비 | P밤 | C맑음 | C비 | C밤 | macro IDF1 | 비 작은 보행자 재현율 | 밤 승용차 정밀도 | 맑음 승용차 MOTA | 판정 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | .548 | .363 | .325 | .775 | .851 | .154 | .503 | .184 | .109 | .713 | 제외(밤 정밀도) |
| A1 | .597 | .364 | .377 | .761 | .855 | .242 | .533 | .266 | .192 | .735 | 잠정 선택 |
| B0 | .585 | .341 | .408 | .762 | .855 | .201 | .525 | .240 | .142 | .723 | 제외(밤 정밀도) |
| B1 | .608 | .382 | .437 | .806 | .869 | .201 | .550 | .202 | .145 | .822 | 제외(밤 정밀도) |

- B1은 macro IDF1이 가장 높지만(.550, A1보다 +.017) 밤 승용차 정밀도가 A1보다 .047 낮아 미리 정한 제외 기준(.03)에 걸림. 규칙은 결과를 보고 바꾸지 않음.
- B1은 비 작은 보행자 재현율도 A1보다 낮음(.202 대 .266). 960 학습만으로는 두 목표 지표가 오르지 않았고, 이 두 약점을 겨냥한 것이 C1(topk 0.67 표적 데이터)임.
- 확정 선택은 C1·C2 캐시를 만든 뒤 6개 후보로 다시 돌림. 회복(16단계)은 확정된 탐지기에 맞춰야 하므로 그 뒤에 함.

**15단계 확정 결과 (일 10:51, 6개 후보, 새 조정용 3개)**

| 후보 | macro IDF1 | 비 작은 보행자 재현율 | 밤 승용차 정밀도 | 판정 |
| --- | --- | --- | --- | --- |
| A1 | .533 | 기준 | .192 | 선택 |
| B1 | .550 |  | .145 | 제외(밤 정밀도) |
| C1 | .557 (최고) | .272 | .161 | 제외(A1보다 .031 낮음, 기준 .03) |
| C2 | .546 | .285 | .095 | 제외(밤 정밀도) |

- C1 last.pt 검증: 보행자 mAP50 .475, 승용차 mAP50-95 .509(전 후보 최고).
- nightfp\_ids: C1의 밤 승용차 오탐 중 다른 클래스 혼동은 모두 정답 ID 340194(CARLA가 Truck으로 분류한 폭스바겐 T2 승합차) 한 대에서 나옴(159프레임). 배경 오탐은 254개로 A1과 같음. C1 제외는 이 승합차 하나 때문.
- Jinn 결정(일 10:54): 기본 M3는 규칙대로 A1, C1은 시험용을 열기 전에 참고 비교 행(M3x)으로 고정. `python freeze_v2.py --explore C1`.

**C2 추가 (09:45)**: P맑음 .610, P비 .459, P밤 .362, C맑음 .822, C비 .883, C밤 .143, macro .546, 비 작은 보행자 재현율 .285, 밤 승용차 정밀도 .095, 맑음 승용차 MOTA .805, 보행자 IDSW/1000TP 9.2 → 제외(밤 승용차 정밀도). 비 보행자 IDF1은 A1보다 +.095로 크게 올랐지만 밤 승용차 정밀도는 절반으로 떨어짐. 미세조정한 후보(B0 .142, B1 .145, C2 .095)가 모두 A1(.192)보다 밤 승용차 정밀도가 낮아, 어느 오류가 늘었는지 diag(nightfp)로 확인함.

**diag 결과 (09:48, 조정용 밤 영상 seq13)**: 밤 승용차 오탐 수와 종류

| 후보 | 탐지 | 오탐 | 정밀도 | 다른 차종 | 배경 | 위치 오차 |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | 671 | 598 | .11 | 385 (64%) | 193 (32%) | 7 |
| A1 | 412 | 333 | .19 | 58 (17%) | 255 (77%) | 13 |
| B0 | 611 | 524 | .14 | 47 (9%) | 438 (84%) | 20 |
| B1 | 689 | 589 | .15 | 23 (4%) | 496 (84%) | 51 |
| C2 | 884 | 800 | .10 | 527 (66%) | 240 (30%) | 14 |

- 밤 정답 승용차 상자는 258개뿐이라, 오탐 수백 개가 정밀도를 좌우함. 다른 차종 오탐은 C2가 527개로 크게 늘었고, 배경 오탐은 B1(496)보다 C2(240)가 절반으로 줄었음. 전조등이 있는 밤 데이터를 넣으니 불빛 오탐은 줄고, 대신 트럭·버스를 승용차로 부르는 일이 늘었다는 해석(짐작).
- 저신뢰도(0.1\~0.3) 탐지로 더 찾을 수 있는 정답은 보행자 6\~9%, 승용차 1\~3%. 보행자 쪽은 16단계 복구 효과가 있을 수 있고, 승용차 쪽은 낮은 구간 탐지의 대부분이 오탐(정탐 1\~4%)이라 모호성 차단이 중요함.
- 다른 차종 오탐이 물체 몇 개에서 나오는지 보려고 nightfp\_ids.py를 추가함(같은 규칙, 정답 ID별로 셈, 상위 물체 사진 저장):

```bat
python v2.py tune nightfp_ids.py dets_A1 dets_B1 dets_C2
```

**nightfp\_ids 결과 (09:51)**: 밤 조정용 영상의 정답 승용차는 **2대**(상자 258개)뿐이고, 다른 차종 오탐은 세 후보 모두 **트럭 한 대(정답 ID 340194)**에서만 나옴. A1은 이 트럭을 58프레임(평균 높이 80px), B1은 23프레임, C2는 527프레임(평균 높이 179px, 확신도 .76) 승용차로 부름. 배경 오탐은 화면 가운데에 몰려 있고 높이 중앙값이 A1·C2 24px, B1 104px.

- 즉 조정용의 '밤 승용차 정밀도'는 사실상 트럭 한 대와 배경 오탐 몇 종류로 정해짐. 선택 규칙은 미리 정한 대로 두고, 보고서 한계에 이 사실을 적음. 시험용에는 밤 영상이 2개(Town02·Town01) 있어 더 넓은 근거로 다시 봄.
- B1의 큰 배경 오탐(104px)이 무엇인지 확인하려고 잘라 저장함(정답 없는 주차 차량인지, 불빛인지):

```bat
python v2.py tune check_v2.py nightfp --dets dets_B1 --crops 6
```

**사진 확인 (09:53)**

- 정답 ID 340194 '트럭'은 폭스바겐 T2 승합차(미니버스)임. CARLA가 이 차를 Truck으로 분류함. 가까이서 뒤를 보면 승용차와 구분이 애매해서, C2가 이 차를 승용차로 부른 것은 환각이라기보다 차종 경계의 라벨 문제에 가까움.
- B1의 밤 배경 오탐(seq13)은 정답 없는 주차 차량이 아니었음. 건물 앞 벽돌 계단(큰 상자), 어두운 그림자, 소화전이었음. 960 미세조정이 밤에 전조등에 비친 구조물을 승용차로 부르는 일을 늘렸고, 전조등 있는 밤 데이터를 넣은 C2에서 절반으로 줄었음.
- 보고서 한계에 적을 것: 조정용 밤 정밀도는 승용차 2대와 승합차 1대로 정해짐. 차종 경계(승합차=트럭)가 지표를 크게 바꿈.

## 16단계: 저신뢰도 복구와 모호성 차단 (조건부, CPU)

12-1의 lowconf 결과가 2% 이상일 때만 합니다. 고른 탐지기에서 세 가지를 비교합니다.

- **T0:** 지금 그대로(확신도 0.3 이상만).
- **T1:** 첫 매칭(높은 확신도, OCR 포함)에서 짝을 못 찾은 확인된 트랙에만 확신도 0.1\~0.3 탐지를 IoU로 한 번 더 잇습니다. 낮은 탐지는 새 트랙을 만들지 않습니다.
- **T2:** T1에 모호성 차단을 더합니다. 한 트랙에 후보가 둘 이상이고 가장 높은 IoU와 두 번째의 차이가 0.1보다 작으면 잇지 않습니다(사람이 붙어 걷는 장면에서 ID가 바뀌는 것을 막기 위함).

run\_tracker.py에 `--low-thr`, `--margin` 옵션으로 넣었습니다(일 01:50). 옵션을 안 주면 기존과 결과 파일이 글자 하나까지 같은 것을 확인했습니다(기본 SORT, 최종 SORT 둘 다). 12-1 lowconf가 5.1%라 16단계를 합니다. 첫 검토안의 보간과 v8s 모델 키우기(R3)는 이번에 하지 않습니다. 보간은 오프라인 후처리라 실시간 추적과 성격이 다르고, R3는 학습 시간이 깁니다.

```bat
python v2.py tune select_v2.py recovery
```

- T0·T1·T2를 같은 표로 보여 주고, T1·T2 가운데 나은 쪽이 6칸 IDF1 평균을 T0보다 .005 넘게 올릴 때만 채택해 select\_v2.json에 적습니다. 채택하지 않으면 복구 없음(T0)으로 고정합니다.

**16단계 결과 (일 11:00\~11:09, 탐지기 A1, 새 조정용 3개)**

| 복구 | P맑음 | P비 | P밤 | C맑음 | C비 | C밤 | macro | P MOTA | C MOTA | 판정 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T0 | .597 | .364 | .377 | .761 | .855 | .242 | .533 | .360 | .429 | 기준 |
| T1 | .612 | .436 | .427 | .757 | .855 | .138 | .538 | .387 | .050 | 제외 |
| T2 | .611 | .435 | .427 | .765 | .855 | .139 | .539 | .388 | .056 | 제외 |
| T1P | .612 | .436 | .427 | .761 | .855 | .242 | .555 | .387 | .429 | 채택 |
| T2P | .611 | .435 | .427 | .761 | .855 | .242 | .555 | .388 | .429 | 통과 |

- 처음 규칙으로는 T2(macro +.006)가 채택됐지만, 승용차 전체 MOTA가 .429에서 .056으로 무너짐. 원인: 승용차 저신뢰도 상자는 대부분 오탐(12-1 진단, 정탐 0\~20%)이라 가짜 승용차 트랙을 오래 살려 둠.
- **보충 규칙(일 11:07, 시험용을 열기 전, Jinn 승인):** 보행자에만 복구하는 T1P·T2P(`--low-classes 0`)를 후보에 추가. 보행자·승용차 전체 MOTA가 T0보다 .03 넘게 떨어지는 복구는 제외(탐지기 제외 규칙과 같은 기준). 근거: ByteTrack의 두 번째 매칭은 가려진 보행자(MOT17)를 위한 방법이고, 12-1 진단에서 저신뢰도 정탐 비율이 보행자 28\~71%, 승용차 0\~20%.
- 매칭은 같은 클래스끼리만 하므로 T1P·T2P의 승용차 결과는 T0와 똑같음. T1P 채택(macro +.023, 보행자 IDSW 40→34). 보고서에는 T1·T2 결과와 규칙 보충을 함께 밝힘.

## 17단계: 고정, 시험용 1회, 속도

```bat
python freeze_v2.py --explore C1
python v2.py test final_v2.py
python v2.py tune bench_v2.py
```

- **freeze\_v2.py:** 15·16단계에서 고른 탐지기·추적 설정을 upgrade\_v2\\frozen.json에 적습니다. 이 파일이 생긴 뒤에만 시험용을 돌릴 수 있습니다.
- **final\_v2.py:** 시험용 6개에서 아래 방법을 한 번에 돌리고 채점합니다. 고정 뒤에는 설정을 바꾸지 않습니다.
  1. A0 + 기본 SORT (토요일 시작점)
  2. A1 + 어제 최종 SORT (지금 초안의 최종)
  3. 고른 탐지기 + 최종 SORT (+ 복구, 채택했다면)
  4. BoT-SORT, 고른 모델과 같은 가중치·960 해상도 (어제 조정한 high 0.5, buffer 60)
- 탐지 점수(조건·크기별 재현율, 정밀도), 맞춘 상자 1,000개당 ID 바뀜, 영상별로 3이 2보다 나은지 센 부호 검정도 같이 냅니다. 영상이 6개뿐이라 6개 모두 나아져야 p≈.03이 된다는 한계도 보고서에 씁니다.
- **bench\_v2.py:** 3080 Ti에서 탐지(640, 960)와 추적기의 프레임당 시간과 fps를 잽니다. "실시간 구동"에 해당하는지 보여 주는 숫자입니다.
- freeze\_v2·final\_v2·bench\_v2는 zip에 들어 있습니다(일 01:55, 가짜 데이터로 끝까지 실행 확인). final\_v2는 채점 보고서가 이미 있으면 다시 계산하지 않고 저장된 결과만 보여 줍니다. 고정 뒤 스크립트나 가중치가 바뀌면 멈춥니다(버그 수정이면 --allow-changed로 실행하고 보고서에 적음). bench\_v2는 CARLA와 학습을 끄고 실행합니다.

**17단계 결과 (일 11:17, 시험용 한 번 채점, frozen.json: A1 + T1P, 참고 M3x = C1)**

| 방법 | P맑음 | P비 | P밤 | C맑음 | C비 | C밤 | macro | Town01(비·밤) | fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 A0 + 기본 SORT | .566 | .328 | .515 | .373 | .686 | .913 | .563 | .515 | 86 |
| M2 A1 + 개선 SORT | .698 | .369 | .448 | .629 | .791 | .712 | .608 | .415 | 43 |
| M3 M2 + 보행자 복구 | .700 | .420 | .469 | .629 | .791 | .712 | .620 | .429 | 43 |
| M4 BoT-SORT | .693 | .369 | .453 | .655 | .828 | .715 | .619 | .433 | 54 |
| M3x 참고 C1 | .734 | .456 | .579 | .733 | .789 | .900 | .699 | .604 | 43 |

- seq24(맑음·Town01)는 높이 15px 이상 보행자·승용차 정답이 0개라 모든 지표에서 빠짐. 시험용은 실제로 5개, 부호 검정도 5개(모두 이기면 p = .062).
- M3는 5개 영상 모두 M2보다 높음(+.001\~+.028). M3x는 5개 모두 M2·M3보다 높음.
- Town01 밤 영상에서 A1 기반(M2·M3)은 정답 승용차 500개 중 465개를 놓침(IDF1 .123). C1은 .902. FixRes 하락이 가장 크게 나타난 곳.
- 탐지 목표: A1은 그대로라 미달. C1은 비 작은 보행자 재현율 +.128로 달성, 밤 승용차 정밀도 −.016으로 미달.
- 속도(seq11, 300프레임): M3 23.3ms(43fps), GMC 10.2ms가 가장 큼.

## 18단계: 보고서 5쪽 다시 쓰기

결과가 나온 뒤 한 번에 다시 썼습니다. 처음 계획한 쪽 구성은 아래와 같습니다.

| 쪽 | 내용 |
| --- | --- |
| 1 | 문제 정의, CARLA 데이터(학습 사진, 개발용 10개, 새 조정용 3개, 새 시험용 6개) |
| 2 | 방법: YOLOv8n 탐지 → 내 SORT(칼만·헝가리안, 수업 13-1·13-2) + 카메라 보정·OCR, 960 미세조정, 표적 샘플링, 복구. 그림 1장 |
| 3 | 결과: 시험용 비교 표 + BoT-SORT 비교, 탐지 재현율·정밀도, fps |
| 4 | 분석: 12-1 점검 결과, 효과가 없었던 방법(P2, 슬라이스, 1280, 크기별 합치기, 크기 비례 잡음), ID 바뀜 |
| 5 | 수업 적용 표, 한계 |

초안에서 고친 문장 3개:

1. "960이 조정용에서 IDF1 평균 .527로 가장 높았고" → 실제로는 크기별 합치기(ms60)가 .533로 더 높았고, 차이 .005와 추론 두 번 비용 때문에 960을 썼다고 씀.
2. "평가용은 마지막에 한 번 채점" → 기존 8개는 개발 평가로 여러 번 봤고, 한 번만 채점한 것은 새 시험용이라고 씀.
3. BoT-SORT 비교의 "같은 탐지" → "같은 가중치와 입력 해상도"(BoT-SORT는 탐지를 다시 실행하기 때문).

**18단계 결과 (일 11:25\~11:50, 최종본)**

- 파일: termproject\_report.docx와 termproject\_report.pdf. 처음에는 본문 5쪽 + 부록 1쪽(참고문헌)이었고, 아래 추가 수정에서 참고문헌까지 전체 5쪽으로 줄였습니다.
- 표 5개(표 1 데이터, 표 2 개발 단계, 표 3 후보 탐지기, 표 4 시험용 최종 비교, 표 5 수업 적용)와 그림 2개(그림 1 처리 순서, 그림 2 시험용 비교)에 번호와 제목을 붙이고, 본문에서 "표 4와 그림 2와 같다"처럼 가리킴.
- 본문 인용은 "SORT [1]", "FixRes [6]"처럼 문헌 이름 뒤에 번호를 붙임. 수업 자료는 [20].
- Jinn 검토 반영: 글머리 기호(네모점) 없애기, 5쪽을 빈약하지 않게 채우기, 참고문헌을 부록 한 쪽으로 분리, 인용 번호가 본문에 보이게, 표·그림 제목 달기.
- 만든 방법: 보고서 md를 pandoc으로 docx로 바꾸고, python-docx로 글꼴(맑은 고딕)·줄 간격·표 테두리를 정리한 뒤 LibreOffice로 PDF를 만듦. Word에서 열면 글꼴 차이로 줄바꿈이 조금 달라질 수 있어, 제출 전에 Word에서 PDF로 저장해 쪽수를 확인함.
**18단계 추가 수정 (일 12:40\~13:00, 외부 검토 두 건 반영)**

- 전체 5쪽: 참고문헌을 두 칸 표(10줄)로 줄여 5쪽 끝에 넣었습니다. 본문 줄 간격 13pt, 다른 절과 겹치는 문장 몇 개를 뺐습니다.
- 표현 완화: FixRes는 "제시한 해상도 불일치와 일치하는 결과", 카메라 보정은 "차이의 주된 요인"으로 썼습니다. 2절 제목은 "실시간 처리 가능성"이고, 43 fps는 CARLA를 끈 상태에서 저장된 영상으로 잰 값이라고 밝혔습니다.
- 그림 2를 막대그래프에서 실제 추적 화면(M1·M3·M3x, 정답과 비교한 색)으로 바꿨습니다. 그래프는 표 4와 내용이 같기 때문입니다.
- BoT-SORT(M4)가 54 fps로 더 빠르다는 점, 결론의 M3x 문장을 넣었습니다. AI 활용 표시는 과제 제출 본문에 적으므로 보고서에는 넣지 않았습니다.
## 12\~18단계에서 흔한 문제

- **`[데이터: 새 조정용]`이 안 찍힘:** `python v2.py tune` 없이 실행한 것입니다. 기존 폴더 결과가 새로 생겼을 수 있으니 결과 폴더 이름을 확인하세요.
- **"frozen.json이 없습니다":** 정상입니다. 시험용은 17단계에서 고정한 뒤에만 돕니다.
- **"이미 있는 결과입니다":** train\_v2는 같은 이름의 학습을 덮어쓰지 않습니다. 실패한 학습이면 upgrade\_v2\\runs의 그 폴더 이름을 바꾸고 다시 실행합니다.
- **CARLA가 수집 중 멈춤:** CARLA를 다시 켜고 `python collect_v2.py all`을 다시 실행합니다.

## 19단계: 제출 마무리

공지 조건은 "A4 5장 이내, PDF 포맷으로 제출, 이미지/동영상 별도 첨부 가능"입니다. 보고서 PDF가 필수이고 동영상은 선택 첨부입니다.

### 19-1. 보고서 그림 2 만들기와 PDF 확인

그림 2(실제 추적 화면)는 PC에 있는 시험 영상 사진과 추적 결과로 만듭니다. CARLA·GPU는 필요 없고 몇 초면 끝납니다.

```bat
cd C:\autonomous
.venv\Scripts\activate
tar -xf C:\autonomous\termproject_scripts.zip -C C:\autonomous
python make_fig_frames.py
```

- 결과: C:\autonomous\submission\fig_frames.png. 위 줄은 비·Town02 보행자, 아래 줄은 밤·Town01 승용차이고, 왼쪽부터 M1·M3·M3x입니다.
- 색: 초록은 정답과 IoU 0.5 이상으로 맞은 상자, 빨강은 오탐, 노랑은 놓친 정답입니다. 채점과 같게 높이 15px 이상만 봅니다. 맞은 상자는 위치가 맞았다는 뜻이고, ID가 유지됐는지는 따로 IDF1로 봅니다.
- 장면은 50\~580 프레임 중에서 자동으로 고릅니다. 비는 M1→M3→M3x로 맞은 보행자가 늘어나는 장면, 밤은 M3만 놓치고 M1·M3x는 맞힌 승용차가 크게 보이는 장면입니다(처음 판은 개수만 봐서 멀리 있는 작은 차 한 대와 채점하지 않는 버스가 나온 장면이 골라졌습니다).
- 후보를 눈으로 보고 고르려면 `python make_fig_frames.py --candidates`를 실행합니다. 행마다 후보 6개(30프레임 이상 떨어진 장면)를 세 칸씩 모은 fig\_candidates\_rain.png와 fig\_candidates\_night.png가 생깁니다. 고른 번호로 `python make_fig_frames.py --rain-frame 548 --night-frame N`처럼 다시 만듭니다.
- 밤 줄은 정답 승용차 주변을 오른쪽 아래에 확대해 붙입니다(Town01 밤 영상의 정답 승용차는 왼쪽에 주차된 차 한 대라 작게 보이기 때문). 빼려면 `--no-zoom`을 붙입니다. 최종 그림은 `--rain-frame 548 --night-frame 526`으로 만들었습니다(버스가 멀어 화면을 덜 가리는 장면).
- 그림을 넣은 termproject\_report.docx를 Word에서 열어 전체 5쪽인지 확인하고, 파일 → 다른 이름으로 저장 → PDF로 저장합니다.

### 19-2. 제출용 동영상 만들기 (3분 30초·2분·1분, CARLA·GPU 불필요, 약 10분)

make\_video.py는 17단계에서 한 번 채점한 시험용 영상 5개(seq24는 정답이 없어 뺌)의 저장된 추적 결과를 사진 위에 그립니다. 1920×1080 화면에 M1(시작점)·M3(선택한 방법)·M3x(참고 비교)를 세 칸으로 나란히 두고, 영상마다 그 영상의 보행자·승용차 IDF1과 ID 바뀜 수를 아래에 적습니다. 구성은 제목 → 문제 → 그림 1(처리 순서) → 시험 영상 5개 → 정답과 비교한 장면(fig\_frames.png) → IDF1 그래프(0\~1 축) → 결과 요약 → 결론과 한계입니다.

```bat
python make_fig_frames.py
python make_video.py --length all --preview
python make_video.py --length all --name "이름 학번"
```

`--length`로 길이를 고릅니다. `all`은 세 편을 한 번에 만듭니다.

| 길이 | 파일 이름 | 길이 | 용도 |
|---|---|---|---|
| `full` | termproject\_demo.mp4 | 약 3분 30초, 영상마다 600프레임 | 교수님 메일 첨부(24MB 이하) |
| `2min` | termproject\_demo\_2min.mp4 | 약 2분, 영상마다 280프레임 | 짧은 제출본 |
| `github` | termproject\_demo\_github.mp4 | 약 1분, 영상마다 180프레임, 제목·그래프·요약만 | 깃허브 README(9.5MB 이하, 이름·학번 없음) |

- `--preview`는 영상마다 40프레임만 써서 1분 안에 모양을 확인합니다(파일 이름 끝에 \_preview).
- 결과는 C:\autonomous\submission에 저장되고, 편마다 장면 6개를 모은 \_sheet.png가 함께 생깁니다.
- `--name`은 full·2min에만 들어갑니다. github 편은 공개 저장소용이라 이름을 넣지 않습니다.
- 2분·1분 편은 시험 영상의 가운데 구간을 씁니다. 다른 구간을 보려면 `--start 200`처럼 시작 프레임을 줍니다.
- 상자는 채점과 같게 보행자·승용차 중 높이 15px 이상만 그립니다. 자차 보닛에 붙던 작은 승용차 상자(높이 약 6px)는 채점에서 빠지므로 영상에서도 그리지 않습니다. 평가 대상인 오탐은 그대로 보입니다.
- 결과 그래프는 0\~1 축으로 그리고 모든 막대에 값을 적었습니다(M3 .620 대 M4 .619의 차이 .001도 표시). 왼쪽은 6칸 IDF1 평균, 오른쪽은 Town01 밤 승용차 IDF1(M1 .889 → M3 .123 → M3x .902)입니다.
- M3x는 참고 비교라는 점을 화면 아래에 계속 적었습니다. 선택한 방법은 그대로 M3입니다.
- 크기 한도를 넘으면 화질(crf)을 2씩 낮춰 자동으로 다시 저장합니다. 그래도 크면 `--frames 400`처럼 줄입니다.
- imageio-ffmpeg가 없으면 mp4v로 저장됩니다. 깃허브와 메일용으로는 H.264가 필요하므로 `python -m pip install imageio-ffmpeg`를 먼저 실행합니다.

### 19-3. 제출

- 마감: 12/14(월) 23:59.
- 보고서 PDF를 제출하고, 동영상은 별도 첨부합니다. 메일로 보낼 때는 파일 크기(보통 25MB)를 확인합니다.

### 19-4. 깃허브에 올리기

별도 문서 github\_upload\_guide.md(깃허브 업로드 안내)에 단계별로 정리했습니다. 깃허브에 올리는 폴더는 C:\\autonomous 밖의 **C:\\termproject\_repo** 하나뿐입니다. make\_repo.py가 C:\\autonomous에서 스크립트·설정·작은 결과 표(와 선택한 가중치)만 그 폴더로 복사하고, 이름을 뺀 깃허브용 보고서·가이드(파일 이름 끝 \_jinnchoi)와 그림은 github\_docs\_jinnchoi.zip을 그 폴더에 직접 풀어 넣습니다. 제출용 보고서(C:\\autonomous\\submission)는 올라가지 않습니다.

```bat
mkdir C:\termproject_repo
tar -xf C:\termproject_repo\github_docs_jinnchoi.zip -C C:\termproject_repo
del C:\termproject_repo\github_docs_jinnchoi.zip
cd C:\autonomous
python make_repo.py --with-weights --dry-run
python make_repo.py --with-weights
```

1분 영상(이름 없음)은 README에 끌어다 놓아 재생되게 합니다(github\_upload\_guide.md 7단계). 깃허브 무료 계정은 동영상 한 개당 10MB까지 받습니다. 영상 주소를 넣은 뒤에는 make\_repo.py를 다시 돌려도 README를 덮어쓰지 않습니다. 이름이 들어간 3분 30초판은 올리지 않습니다.
