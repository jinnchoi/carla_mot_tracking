# collect_v2.py : 14·15단계 새 영상 수집 (CARLA를 켜고 실행). collect_sequences.py의 record()를 그대로 부릅니다.
#   python collect_v2.py tune     새 조정용 3개: Town02 맑음·비·밤, seed 101~103, 600프레임 → upgrade_v2/seqs
#   python collect_v2.py test     새 시험용 6개: Town02·Town01 × 맑음·비·밤, seed 201~206 → upgrade_v2/test/seqs
#   python collect_v2.py train    학습용 클립 12개: Town03·Town05·Town10HD × 비·밤 × 2, seed 301~312, 900프레임
#   python collect_v2.py all      위 세 가지를 차례로 (조정용 → 시험용 → 학습용)
#   --only seq12  처럼 이름 앞부분으로 하나만 (중간에 멈췄을 때 다시 찍기)
# 날씨 조건·전조등·카메라·정답 규칙은 기존 평가 영상과 똑같습니다(record() 그대로). 바뀌는 것은 맵·seed·사람/차 수뿐.
# 시험용은 찍기만 하고, 설정을 고정(frozen.json)하기 전에는 열어 보거나 채점하지 않습니다.
import argparse, os, shutil, sys
from types import SimpleNamespace

import carla
from collect_sequences import record

WORK = 'C:/autonomous/upgrade_v2'
OUT = {'tune': WORK + '/seqs', 'test': WORK + '/test/seqs', 'train': WORK + '/train_clips'}


def plan(stage):
    """(이름, 맵, 날씨, seed, 프레임, 차 수, 사람 수)"""
    if stage == 'tune':
        for i, cond in enumerate(('clear', 'rain', 'night'), 1):
            yield f'seq{10 + i}_{cond}_tune', 'Town02', cond, 100 + i, 600, 40, 120
    elif stage == 'test':
        i = 0
        for town in ('Town02', 'Town01'):
            for cond in ('clear', 'rain', 'night'):
                i += 1
                yield f'seq{20 + i}_{cond}_{town}', town, cond, 200 + i, 600, 40, 120
    else:
        seed = 300
        for town in ('Town03', 'Town05', 'Town10HD'):
            for cond in ('rain', 'night'):
                for _ in range(2):
                    seed += 1
                    # 비: 작은 보행자를 늘리려고 사람 180, 밤: 차를 늘리려고 차 60 (요청 수, 실제 생성 수는 record가 출력)
                    yield (f'{town}_{cond}_s{seed}', town, cond, seed, 900,
                           40 if cond == 'rain' else 60, 180 if cond == 'rain' else 120)


def map_name(available, town):
    # 기존에 쓴 이름을 우선: Town02_Opt(평가 영상), Town03·Town05·Town10HD_Opt(학습 사진)
    pref = {'Town02': ['Town02_Opt', 'Town02'], 'Town01': ['Town01_Opt', 'Town01'],
            'Town03': ['Town03', 'Town03_Opt'], 'Town05': ['Town05', 'Town05_Opt'],
            'Town10HD': ['Town10HD_Opt', 'Town10HD']}[town]
    for n in pref:
        if n in available:
            return n
    raise SystemExit(f'{town} 맵이 없습니다. 있는 맵: {sorted(available)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['tune', 'test', 'train', 'all'])
    ap.add_argument('--only', default='')
    ap.add_argument('--show', action='store_true')
    a = ap.parse_args()
    client = carla.Client('127.0.0.1', 2000)
    client.set_timeout(60.0)
    available = {m.split('/')[-1] for m in client.get_available_maps()}
    stages = ['tune', 'test', 'train'] if a.stage == 'all' else [a.stage]
    for stage in stages:
        os.makedirs(OUT[stage], exist_ok=True)
        for name, town, cond, seed, frames, veh, walk in plan(stage):
            if a.only and not name.startswith(a.only):
                continue
            dest = os.path.join(OUT[stage], name)
            if os.path.isdir(dest):
                n = len([f for f in os.listdir(os.path.join(dest, 'img')) if f.endswith('.jpg')]) \
                    if os.path.isdir(os.path.join(dest, 'img')) else 0
                if n == frames and os.path.isfile(os.path.join(dest, 'gt.txt')):
                    print(f'이미 있음, 건너뜀: {name} ({n}프레임)')
                    continue
                bad = dest + '_incomplete'
                shutil.rmtree(bad, ignore_errors=True)
                os.rename(dest, bad)                 # 중간에 멈춘 폴더는 지우지 않고 이름만 바꿔 둠
                print(f'중간에 멈춘 폴더를 {bad} 로 옮기고 다시 찍습니다')
            args = SimpleNamespace(map=map_name(available, town), out=OUT[stage], frames=frames,
                                   vehicles=veh, walkers=walk, show=a.show)
            print(f'=== [{stage}] {name}: {args.map} {cond} seed {seed}, {frames}프레임, 차 {veh} 사람 {walk} ===',
                  flush=True)
            record(client, name, cond, seed, args)
            n = len(os.listdir(os.path.join(dest, 'img')))
            if n != frames:
                sys.exit(f'{name}: 프레임이 {n}장뿐입니다. --only {name} 으로 다시 찍으세요.')
    print('수집 끝')
