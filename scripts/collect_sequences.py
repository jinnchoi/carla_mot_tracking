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
