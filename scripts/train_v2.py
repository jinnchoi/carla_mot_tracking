# train_v2.py : 13·14단계. 기존 best.pt(100 epoch, 640)에서 30 epoch 미세조정합니다. 처음부터 다시 학습하지 않습니다.
#   python train_v2.py B1 --smoke      1 epoch만 (경로·메모리·epoch 시간 확인, 비교에는 안 씀)
#   python train_v2.py B0 B1           두 개를 차례로 (하나가 실패하면 멈춤)
#   python train_v2.py C1 C2           14단계 새 데이터가 만들어진 뒤
# B0: 기존 데이터, 학습 640 / B1: 기존 데이터, 학습 960 / C1: + 표적 샘플, 960 / C2: + 균등 샘플(같은 수), 960
# 모든 실험이 같은 시작 가중치·optimizer·LR·batch·epoch·seed를 씁니다(바뀌는 것은 해상도 또는 데이터 하나뿐).
# 결과: C:/autonomous/upgrade_v2/runs/<이름>/weights/last.pt  (비교에는 last.pt를 씀, 이유는 가이드 13단계)
import argparse, os, subprocess, sys
from pathlib import Path

ROOT = Path('C:/autonomous')
WORK = ROOT / 'upgrade_v2'
BASE = ROOT / 'runs/detect/carla_y8n_e100/weights/best.pt'
CONFIG = {
    'B0': (640, ROOT / 'data.yaml'),
    'B1': (960, ROOT / 'data.yaml'),
    'C1': (960, WORK / 'data_targeted.yaml'),
    'C2': (960, WORK / 'data_uniform.yaml'),
}


def run_name(exp, a):
    return f'{exp}_i{CONFIG[exp][0]}_e{a.epochs}_b{a.batch}_s{a.seed}' + ('_smoke' if a.smoke else '')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('exps', nargs='+', choices=list(CONFIG))
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)       # Windows 오류가 나면 2 또는 0
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()

    if len(a.exps) > 1:                                    # 여러 개면 하나씩 따로 실행(서로 영향 없게)
        for exp in a.exps:
            cmd = [sys.executable, __file__, exp, '--epochs', str(a.epochs), '--batch', str(a.batch),
                   '--workers', str(a.workers), '--seed', str(a.seed)] + (['--smoke'] if a.smoke else [])
            print('>>', ' '.join(cmd[1:]), flush=True)
            if subprocess.call(cmd) != 0:
                sys.exit(f'{exp} 학습이 실패해서 멈춥니다.')
        sys.exit(0)

    exp = a.exps[0]
    size, data = CONFIG[exp]
    assert BASE.is_file(), f'시작 가중치가 없습니다: {BASE}'
    assert data.is_file(), f'데이터 설정이 없습니다: {data} (C1·C2는 build_dataset_v2.py 뒤에)'
    name = run_name(exp, a)
    if (WORK / 'runs' / name).exists():
        sys.exit(f'이미 있는 결과입니다: {WORK / "runs" / name}  (덮어쓰지 않음. 지우거나 --seed를 바꿔서)')

    from ultralytics import YOLO
    model = YOLO(str(BASE))
    model.train(
        data=str(data), imgsz=size, epochs=1 if a.smoke else a.epochs,
        batch=a.batch, workers=a.workers, device=0, amp=True,
        optimizer='AdamW', lr0=0.001, lrf=0.1, weight_decay=0.0005,
        warmup_epochs=1.0, patience=0, seed=a.seed, deterministic=True,
        close_mosaic=0 if a.smoke else 5,
        project=str(WORK / 'runs'), name=name, exist_ok=False,
    )
    print('끝:', WORK / 'runs' / name / 'weights' / 'last.pt')
