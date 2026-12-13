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
        saved, tick, t0 = 0, 0, time.time()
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
