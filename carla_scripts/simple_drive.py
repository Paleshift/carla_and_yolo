#!/usr/bin/env python
##### Made by Paleshift #####
##### 연구 단계: CARLA 구동 확인 #####

# 실험 PC에서 CARLA 구동을 처음 확인한 스크립트
# 차량 생성, 자동주행, 추적 카메라, 속도와 위치 출력, 종료 시 정리 순으로 진행
# conda activate carla && python simple_drive.py --help

##### 기본 라이브러리 #####
import argparse
import math
import random
import socket
import time

##### 외부 라이브러리 #####
import carla

##########

##### 자동주행 확인 #####

def free_port():  # 비어 있는 TCP 포트 번호 확보
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def parse_args():  # 실행 인자 정의
    parser = argparse.ArgumentParser(
        description="Spawn a car in CARLA, drive it on autopilot, and follow it with the camera.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="localhost", help="CARLA server IP address")
    parser.add_argument("-p", "--port", type=int, default=2000, help="CARLA server port")
    parser.add_argument("-d", "--duration", type=float, default=30, help="seconds to drive")
    parser.add_argument("-v", "--vehicle", default="vehicle.tesla.model3",
                        help="vehicle blueprint id (see --list-vehicles)")
    parser.add_argument("-c", "--color", default="255,0,0", help="car colour as R,G,B")
    parser.add_argument("--tm-port", type=int, default=0,
                        help="Traffic Manager port (0 = pick a free port automatically, "
                             "so other scripts using 8000 cannot break this one)")
    parser.add_argument("--list-vehicles", action="store_true",
                        help="print all available vehicle ids and exit")
    return parser.parse_args()


def main():  # 차량 한 대를 생성해 자동주행
    args = parse_args()

    # 1단계: 접속
    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.get_world()
    library = world.get_blueprint_library()

    if args.list_vehicles:
        for bp in sorted(library.filter("vehicle.*"), key=lambda b: b.id):
            print(bp.id)
        return

    print(f"Connected. Map: {world.get_map().name}")

    # 2단계: 차량 생성
    blueprint = library.find(args.vehicle)
    if blueprint.has_attribute("color"):
        blueprint.set_attribute("color", args.color)
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)

    vehicle = None
    for sp in spawn_points:  # 빈자리를 찾을 때까지 시도
        vehicle = world.try_spawn_actor(blueprint, sp)
        if vehicle:
            break
    if vehicle is None:
        raise RuntimeError("Could not find a free spawn point")
    print(f"Spawned {vehicle.type_id} (id={vehicle.id})")

    try:
        # 3단계: Traffic Manager로 자동주행
        # 다른 스크립트와 8000번 포트를 공유하면 그 스크립트가 끝날 때
        # 내 차도 멈추므로 전용 포트 사용
        tm_port = args.tm_port or free_port()
        tm = client.get_trafficmanager(tm_port)
        vehicle.set_autopilot(True, tm.get_port())
        print(f"Autopilot on (Traffic Manager port {tm.get_port()})")

        # 4단계: 카메라가 차 뒤쪽 위에서 따라감
        spectator = world.get_spectator()
        start = time.time()
        last_print = 0.0
        while time.time() - start < args.duration:
            t = vehicle.get_transform()
            back = t.get_forward_vector() * -8.0
            cam_loc = t.location + carla.Location(x=back.x, y=back.y, z=4.0)
            spectator.set_transform(
                carla.Transform(cam_loc, carla.Rotation(pitch=-15, yaw=t.rotation.yaw))
            )

            # 5단계: 1초마다 상태 출력
            elapsed = time.time() - start
            if elapsed - last_print >= 1.0:
                v = vehicle.get_velocity()
                speed = 3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2)  # km/h
                loc = t.location
                print(f"[{elapsed:4.0f}s] speed {speed:5.1f} km/h | x={loc.x:7.1f} y={loc.y:7.1f}")
                last_print = elapsed

            world.wait_for_tick()
    finally:
        vehicle.destroy()
        print("Vehicle destroyed. Done.")


if __name__ == "__main__":
    main()
