# CARLA 기반 보행자·차량 다중 객체 추적

CARLA 0.9.16에서 직접 찍은 주행 영상으로 YOLOv8n 탐지기를 학습하고, 직접 구현한 SORT 추적기에 카메라 움직임 보정(GMC), OCR, 보행자 저신뢰도 복구를 더해 보행자와 승용차를 프레임마다 같은 번호로 따라가는 프로젝트입니다. 자율주행 AI 인식기술 기말고사 대체 프로젝트(2026년 2학기)로 진행했습니다.

## 결과 요약

설정은 조정용 영상으로만 고르고 `results/frozen.json`으로 고정한 뒤, 새 시험용 영상을 한 번만 채점했습니다(motmetrics, IoU 0.5).

| 방법 | 내용 | IDF1 평균 (6칸) | 속도 |
| --- | --- | --: | --: |
| M1 | 시작점: YOLOv8n 640 + 기본 SORT | .563 | 86 fps |
| M2 | 960 추론 + 개선 SORT (GMC·ORU·OCR) | .608 | 43 fps |
| **M3 (선택한 방법)** | M2 + 보행자 저신뢰도 복구 | **.620** | 43 fps |
| M4 | BoT-SORT (같은 가중치, 960) | .619 | 54 fps |
| M3x (참고) | 표적 데이터로 미세조정한 탐지기 C1 + M3 추적기 | .699 | 43 fps |

6칸은 조건 3개(맑음·비·밤) × 클래스 2개(보행자·승용차)입니다. 한계: Town01 밤 영상에서 960 추론만 한 탐지기가 승용차를 많이 놓칩니다(자세한 내용은 [보고서 PDF](docs/termproject_report_jinnchoi.pdf)).

## 데모 영상 (1분)

https://github.com/user-attachments/assets/8610a6c2-4c9a-4be1-a3df-cabc5a664bcd

M1(시작점) · M3(선택한 방법) · M3x(참고 비교)를 같은 시험 영상에서 나란히 보여 줍니다. 채점과 같게 높이 15px 이상 상자만 그렸습니다.

![정답과 비교한 장면: 초록 맞음, 빨강 오탐, 노랑 놓친 정답](docs/figs/fig_frames.png)

![처리 순서](docs/figs/fig_pipe.png)

## 처리 순서

1. CARLA에서 RGB·instance 카메라로 사진과 정답(물체 ID, 상자)을 함께 저장합니다.
2. YOLOv8n을 CARLA 사진으로 학습합니다(640 학습, 960 추론).
3. 영상마다 탐지 결과를 캐시하고, SORT(칼만 필터 + 헝가리안 매칭)로 번호를 붙입니다.
4. 조정용 영상에서 옵션을 고르고 고정한 뒤, 시험용 영상을 한 번 채점합니다.

## 폴더 구조

```
scripts/         실행 스크립트 (모두 C:/autonomous 기준 경로)
  data.yaml      YOLO 학습 설정
  sort_tracker.py  직접 구현한 SORT (GMC·ORU·OCR·저신뢰도 복구 옵션)
  run_tracker.py   캐시한 탐지로 추적 실행
  eval_mot.py      MOTA·IDF1 채점
  final_v2.py      고정한 설정으로 시험용 한 번 채점
  make_video.py    제출용 비교 동영상
results/         작은 결과 표 (csv, json)와 그림
docs/            보고서(termproject_report_jinnchoi.pdf·md), 단계별 실행 가이드(termproject_guide_jinnchoi.md)
weights/         학습한 가중치 (선택)
```

## 실행 방법

1. Python 3.11 가상환경을 만들고 `pip install -r requirements.txt`로 설치합니다(PyTorch는 GPU에 맞게 먼저 설치). 실험에 쓴 정확한 버전은 `requirements_snapshot.txt`(pip freeze 결과)에 있습니다.
2. 스크립트를 `C:\autonomous`에 두고 그 폴더에서 실행합니다. 경로가 `C:/autonomous`로 정해져 있으니 다른 위치에서는 `scripts/tp_paths.py`의 `BASE`를 바꿉니다.
3. 데이터 수집부터 보고서까지의 전체 명령은 [`docs/termproject_guide_jinnchoi.md`](docs/termproject_guide_jinnchoi.md)에 0~19단계로 정리했습니다.

데이터(사진·영상)와 학습 중간 결과는 용량이 커서 올리지 않았습니다. 가이드의 수집 단계를 실행하면 같은 구성으로 다시 만들 수 있습니다.

## 참고

- CARLA: Dosovitskiy et al., CoRL 2017
- SORT: Bewley et al., ICIP 2016 / OC-SORT: Cao et al., CVPR 2023 / BoT-SORT: Aharon et al., 2022
- Ultralytics YOLOv8
