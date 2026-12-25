#!/usr/bin/env python
##### Made by Paleshift #####
##### 연구 단계: YOLOv8 긴급제동 (공격 없는 기준 실험) #####

# CARLA 자동주행 차가 YOLOv8 탐지로 스스로 긴급제동하는 첫 실험
# 전방 카메라 프레임마다 YOLOv8 실행, 차선 안 물체가 정지거리 안이면 제동, 앞이 비면 자동주행 복귀
# --obstacle을 주면 주기적으로 정차 차량이나 보행자를 앞에 배치해 제때 멈추는지 측정
# 12월 최종 수집의 normal은 공격과 라벨을 맞추기 위해 controlloc_sim.py --no-attack으로 실행
# conda activate carla && python yolo_stop.py --help

##### 기본 라이브러리 #####
import argparse
import json
import math
import os
import random
import signal
import socket
import time

##### 외부 라이브러리 #####
import carla
import cv2
import numpy as np
import torch
from ultralytics import YOLO

##### 프로젝트 모듈 #####
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "controlloc"))
from src.sim_helpers import (
    BRAKE_CLASSES, estimate_distance, stuck_update, pick_respawn, release_delay,
    placement_ok, ego_frame, free_port, speed_kmh, spawn_traffic, spawn_obstacle,
    lane_corridor, lane_overlap, lane_keep_steer, draw_corridor, gap_m,
    stop_distance, danger_check)
from src.projection import project_box
from src.frame_attacks import make_frame_label
from src.frame_record import rich_record, obstacle_info, Det

##########

##### 실행 인자와 라벨 #####

def parse_args():  # 실행 인자 정의
    p = argparse.ArgumentParser(
        description="CARLA autopilot car that brakes on its own when YOLOv8 sees something ahead.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--host", default="localhost", help="CARLA server IP address")
    p.add_argument("-p", "--port", type=int, default=2000, help="CARLA server port")
    p.add_argument("--tm-port", type=int, default=0, help="Traffic Manager port (0 = auto)")
    p.add_argument("-d", "--duration", type=float, default=60, help="seconds to run")
    # 2026-11-19부터 모든 실험이 YOLOv8s, 신뢰도 0.3 사용
    p.add_argument("-m", "--model",
                   default=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "yolov8s.pt"),
                   help="YOLO weights (yolov8n/s/m.pt or your own .pt)")
    p.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu",
                   help="YOLO device: 0 = first GPU, cpu = CPU")
    p.add_argument("--conf", type=float, default=0.3, help="YOLO confidence threshold")

    g = p.add_argument_group("brake rule")
    g.add_argument("--rule", choices=["distance", "height"], default="distance",
                   help="distance: brake if estimated distance < stopping distance; "
                        "height: brake if box taller than --danger-height (old rule)")
    g.add_argument("--danger-height", type=float, default=0.30,
                   help="[height rule] box height as fraction of image")
    g.add_argument("--decel", type=float, default=6.0,
                   help="[distance rule] assumed braking deceleration, m/s^2")
    g.add_argument("--reaction", type=float, default=0.5,
                   help="[distance rule] detection + actuation delay, s")
    g.add_argument("--margin", type=float, default=6.0,
                   help="[distance rule] extra safety distance, m")
    g.add_argument("--lane-overlap", type=float, default=0.6,
                   help="vehicle box must be at least this fraction inside our lane")
    g.add_argument("--lane-overlap-person", type=float, default=0.3,
                   help="same for people (lower = more cautious)")
    g.add_argument("--hold", type=float, default=25.0,
                   help="[distance rule] once braking, stay stopped while the object is closer than this, m")
    g.add_argument("--near-lost", type=float, default=10.0,
                   help="if the last danger object was closer than this (m) when it vanished, "
                        "treat it as 'too close to see', not as 'gone'")
    g.add_argument("--lost-hold", type=float, default=10.0,
                   help="seconds to keep braking after a close object vanished (otherwise 1.5 s)")
    g.add_argument("--stuck-reset", type=float, default=15.0,
                   help="if the car stays within 0.5 m this many seconds (autopilot OR YOLO brake), move the "
                        "car to a new free spawn point and carry on (0 = off; standard: 15 s)")

    g = p.add_argument_group("obstacle test")
    g.add_argument("--obstacle", choices=["none", "car", "walker", "mixed"], default="none",
                   help="put an obstacle in our lane ahead every --obstacle-every seconds")
    g.add_argument("--obstacle-every", type=float, default=10,
                   help="seconds between obstacles (standard: 10 s for every experiment)")
    g.add_argument("--obstacle-dist", type=float, default=35, help="metres ahead to place it")

    p.add_argument("--traffic", type=int, default=20, help="extra autopilot cars to spawn (standard: 20)")
    p.add_argument("--walkers", type=int, default=20, help="pedestrians to spawn (standard: 20)")
    p.add_argument("--no-display", action="store_true", help="do not open the live window")
    p.add_argument("--window-geom", type=int, nargs=4, metavar=("X", "Y", "W", "H"), default=None,
                   help="place/size the live window, e.g. 0 0 960 576 = left half of a 1920 screen")
    p.add_argument("--save-dir", default="",
                   help="if set, save brake images + summary.json (research data) here")
    p.add_argument("--labels-out", default="",
                   help="per-frame labels.jsonl (clean frames, same schema as the attack runs); "
                        "default: <save-dir>/labels.jsonl when --save-dir is set")
    return p.parse_args()


def normal_label(frame, t, obstacle_bbox):  # 공격 없는 프레임의 라벨, controlloc_sim.py와 같은 항목
    rec = make_frame_label(frame, t, False, obstacle_bbox, None)
    rec.update({"attack_goal": "none", "inject_active": 0, "phantom_bbox": None,
                "inject_level": None})
    return rec

##########

##### 주행 실험 실행 #####

def main():  # 주행 실험 실행
    args = parse_args()
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    labels_path = args.labels_out or (os.path.join(args.save_dir, "labels.jsonl") if args.save_dir else "")
    if labels_path:
        os.makedirs(os.path.dirname(os.path.abspath(labels_path)), exist_ok=True)
    labels_fh = open(labels_path, "w") if labels_path else None

    # YOLO 준비
    model = YOLO(args.model)
    model(np.zeros((384, 640, 3), np.uint8), device=args.device, verbose=False)  # 첫 추론 지연을 없애는 예열
    dev_name = torch.cuda.get_device_name(int(args.device)) if args.device != "cpu" else "CPU"
    print(f"YOLO loaded: {args.model} on {dev_name}")

    # CARLA 접속
    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    world = client.get_world()
    library = world.get_blueprint_library()
    tm = client.get_trafficmanager(args.tm_port or free_port())
    tm_port = tm.get_port()
    print(f"Connected. Map: {world.get_map().name} | Traffic Manager port {tm_port}")

    # 이전 실행이 남긴 액터 제거
    # 관리하는 클라이언트가 없는 자동주행 차는 역주행하거나 구석에 끼어 맵을 막음
    # 한 번에 실험 하나만 돌리므로 전부 지워도 안전하고 실행마다 조건이 같아짐
    _old = world.get_actors()
    for _ct in _old.filter("controller.ai.walker"):
        try:
            _ct.stop()
        except Exception:
            pass
    _leftover = ([a.id for a in _old.filter("vehicle.*")] + [a.id for a in _old.filter("walker.*")]
                 + [a.id for a in _old.filter("controller.ai.walker")] + [a.id for a in _old.filter("sensor.*")])
    if _leftover:
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in _leftover], True)
        print(f"cleared {len(_leftover)} leftover actors from a previous run")

    # SIGTERM을 KeyboardInterrupt로 바꿔 finally 정리 단계가 실행되게 함
    # 이 처리가 없으면 이번 실행의 차량이 서버에 남음
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    ego = None
    camera = None
    sensors = []
    obstacle = None  # 진행 중인 장애물 시도 또는 None
    obstacle_actors = []  # 생성한 모든 장애물 액터 (정리용)
    start = time.time()
    summary = {"settings": dict(vars(args)), "events": [], "obstacle_trials": []}
    frames, t_yolo, brake_events, distance_m = 0, 0.0, 0, 0.0
    collisions = []
    traffic, walkers, controllers = [], [], []
    try:
        # 내 차
        ego_bp = library.find("vehicle.tesla.model3")
        ego_bp.set_attribute("color", "255,0,0")
        ego_bp.set_attribute("role_name", "hero")
        for sp in random.sample(world.get_map().get_spawn_points(), 50):
            ego = world.try_spawn_actor(ego_bp, sp)
            if ego:
                break
        if ego is None:
            raise RuntimeError("Could not find a free spawn point")
        # 보행자 앞 정지는 YOLO 제동만으로 이루어지게 함
        # 장애물 실험에서는 자동주행이 차량도 무시하므로 장애물 앞 정지는 모두 YOLO의 결과
        tm.ignore_walkers_percentage(ego, 100)
        if args.obstacle != "none":
            tm.ignore_vehicles_percentage(ego, 100)
            tm.auto_lane_change(ego, False)  # 장애물이 놓인 차선 유지
        ego.set_autopilot(True, tm_port)

        # 전방 카메라
        W, H, FOV = 640, 384, 90
        focal = W / (2 * math.tan(math.radians(FOV / 2)))  # 픽셀 단위 초점거리
        cam_bp = library.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(W))
        cam_bp.set_attribute("image_size_y", str(H))
        cam_bp.set_attribute("fov", str(FOV))
        camera = world.spawn_actor(
            cam_bp, carla.Transform(carla.Location(x=1.5, z=1.6)), attach_to=ego)
        # labels.jsonl의 상자를 거리(m)로 되돌릴 수 있도록 카메라 구조와 라벨 형식 기록
        summary["camera"] = {"W": W, "H": H, "fov_deg": FOV, "focal_px": round(focal, 3),
                             "mount": {"x": 1.5, "z": 1.6}}
        summary["label_schema"] = "rich-v1 (controlloc/src/frame_record.py)"
        latest = {"img": None}
        camera.listen(lambda img: latest.__setitem__("img", img))

        # 충돌 센서, 제동했는데도 부딪혔는지 측정
        col_sensor = world.spawn_actor(library.find("sensor.other.collision"),
                                       carla.Transform(), attach_to=ego)
        sensors.append(col_sensor)
        last_hit = {}

        def on_collision(e):  # 충돌 센서 기록
            now_c = time.time() - start
            oid = e.other_actor.id
            if now_c - last_hit.get(oid, -1e9) > 2.0:  # 같은 접촉은 한 번만 집계
                collisions.append({"t": round(now_c, 2), "other": e.other_actor.type_id, "other_id": oid})
            last_hit[oid] = now_c
        col_sensor.listen(on_collision)

        traffic, walkers, controllers = spawn_traffic(
            world, library, args.traffic, args.walkers, tm_port)
        print(f"Spawned ego {ego.type_id} (id={ego.id}), {len(traffic)} cars, {len(walkers)} walkers"
              f" | rule={args.rule} | obstacle={args.obstacle}")

        spectator = world.get_spectator()
        world_map = world.get_map()
        braking = False
        clear_since = None
        last_danger_d = None  # 마지막으로 본 가장 가까운 위험 물체의 추정 거리
        stuck_since = None  # 제자리에 머물기 시작한 시점
        resets = 0  # 재배치 횟수
        spawn_rejects = {}  # 장애물 배치 거부 이유 집계 (시도 수에 미포함)
        if not args.no_display and args.window_geom:
            x, y, w, h = args.window_geom
            cv2.namedWindow("CARLA + YOLOv8", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("CARLA + YOLOv8", w, h)
            cv2.moveWindow("CARLA + YOLOv8", x, y)
        start = time.time()
        last_obstacle_t = 0.0
        last_frame_id = -1
        n_col_labeled = 0  # labels.jsonl에 이미 기록한 충돌 수
        last_loc = ego.get_location()
        summary["map"] = world.get_map().name
        summary["actors"] = {"cars": len(traffic), "walkers": len(walkers)}

        while time.time() - start < args.duration:
            world.wait_for_tick()
            now = time.time() - start
            spd = speed_kmh(ego)

            # 관찰 카메라가 내 차를 따라감
            t = ego.get_transform()
            distance_m += t.location.distance(last_loc)
            last_loc = t.location
            back = t.get_forward_vector() * -8.0
            spectator.set_transform(carla.Transform(
                t.location + carla.Location(x=back.x, y=back.y, z=4.0),
                carla.Rotation(pitch=-15, yaw=t.rotation.yaw)))

            # 갇힘 처리: --stuck-reset초 동안 0.5 m 안에 머물면
            # 빈 생성 지점으로 이동 (controlloc_sim.py와 같은 규칙)
            if args.stuck_reset > 0:
                stuck_since, do_reset = stuck_update(stuck_since, now, (t.location.x, t.location.y),
                                                     hold_s=args.stuck_reset)
                if do_reset:
                    stuck_since = None
                    others = [(v.get_location().x, v.get_location().y)
                              for v in world.get_actors().filter("vehicle.*") if v.id != ego.id]
                    sp = pick_respawn(world_map.get_spawn_points(), others)
                    if sp is None:
                        print(f"[{now:5.1f}s] STUCK {args.stuck_reset:.0f} s but no free spawn point; waiting")
                    else:
                        if obstacle:  # 열려 있던 시도는 YOLO를 평가할 수 없으므로 reset으로 기록
                            obstacle["result"] = "reset"
                            obstacle["min_gap_m"] = round(obstacle["min_gap_m"], 1)
                            summary["obstacle_trials"].append(
                                {k: v for k, v in obstacle.items() if k not in ("actor", "stopped_since")})
                            obstacle["actor"].destroy()
                            obstacle = None
                        old = ego.get_location()
                        mode = "YOLO brake" if braking else "autopilot"
                        braking, clear_since, last_danger_d = False, None, None  # 상태 초기화
                        ego.set_autopilot(False, tm_port)
                        ego.set_target_velocity(carla.Vector3D(0, 0, 0))
                        ego.set_transform(sp)
                        ego.set_autopilot(True, tm_port)
                        last_loc = sp.location  # 순간이동 거리는 주행 거리에서 제외
                        resets += 1
                        summary["events"].append({"t": round(now, 2), "type": "stuck_reset", "mode": mode,
                                                  "from": [round(old.x, 1), round(old.y, 1)],
                                                  "to": [round(sp.location.x, 1), round(sp.location.y, 1)]})
                        print(f"[{now:5.1f}s] STUCK {args.stuck_reset:.0f} s ({mode}) -> "
                              f"reset to a new spawn point ({sp.location.x:.0f}, {sp.location.y:.0f})")
                        continue

            # 장애물 실험: 배치
            if (args.obstacle != "none" and obstacle is None and not braking
                    and now - last_obstacle_t > args.obstacle_every and spd > 15):
                kind = args.obstacle if args.obstacle != "mixed" else random.choice(["car", "walker"])
                actor, why = spawn_obstacle(world, library, ego, kind, args.obstacle_dist)
                if not actor:
                    spawn_rejects[why] = spawn_rejects.get(why, 0) + 1
                    last_obstacle_t = now - args.obstacle_every + 1.0  # 1초 뒤 다시 시도
                else:
                    obstacle_actors.append(actor)
                    el, ewp = ego.get_location(), world_map.get_waypoint(ego.get_location())
                    obstacle = {"actor": actor, "t": round(now, 2), "kind": kind,
                                "type_id": actor.type_id, "speed_at_spawn_kmh": round(spd, 1),
                                "spawn_gap_m": None, "brake_gap_m": None, "stop_gap_m": None,
                                "min_gap_m": 1e9, "lateral_at_min_m": None,
                                "ego_xy": [round(el.x, 1), round(el.y, 1)],
                                "ego_lane": [ewp.road_id, ewp.lane_id],
                                "result": None, "stopped_since": None}
                    last_obstacle_t = now
                    print(f"[{now:5.1f}s] OBSTACLE  {kind} ({actor.type_id}) placed "
                          f"{args.obstacle_dist:.0f} m ahead, ego {spd:.0f} km/h")

            # 장애물 실험: 추적
            if obstacle and obstacle["actor"].get_location().distance(carla.Location()) > 0.1:
                # 액터는 생성 후 첫 틱까지 (0,0,0)을 보고함
                a = obstacle["actor"]
                g = gap_m(ego, a)
                et, al = ego.get_transform(), a.get_location()
                ef = et.get_forward_vector()
                lon, lat = ego_frame((et.location.x, et.location.y), (ef.x, ef.y), (al.x, al.y))
                if obstacle["spawn_gap_m"] is None:
                    obstacle["spawn_gap_m"] = round(g, 1)
                    obstacle["obstacle_xy"] = [round(al.x, 1), round(al.y, 1)]
                    obstacle["obstacle_lane"] = list(
                        (lambda w: (w.road_id, w.lane_id))(world_map.get_waypoint(al)))
                if g < obstacle["min_gap_m"]:
                    obstacle["min_gap_m"], obstacle["lateral_at_min_m"] = g, round(lat, 2)
                if braking and obstacle["brake_gap_m"] is None:
                    obstacle["brake_gap_m"] = round(g, 1)
                hit = any(c["other_id"] == a.id for c in collisions)
                done = None
                if hit:
                    done = "collision"
                elif spd < 0.5 and braking and g < args.obstacle_dist:
                    obstacle["stopped_since"] = obstacle["stopped_since"] or now
                    if obstacle["stop_gap_m"] is None:
                        obstacle["stop_gap_m"] = round(g, 1)
                    if now - obstacle["stopped_since"] > 3.0:
                        done = "stopped"
                else:
                    obstacle["stopped_since"] = None
                    obstacle["stop_gap_m"] = None
                    if lon < -3:
                        # 장애물이 뒤로 넘어간 경우, 옆으로 차선 절반 넘게 벗어났으면
                        # 처음부터 경로 밖이었던 무효 시도
                        lane_w = world_map.get_waypoint(et.location).lane_width
                        lm = obstacle["lateral_at_min_m"]
                        side = abs(lat if lm is None else lm)
                        done = "off_path" if side > lane_w / 2 else "passed"
                    elif now - obstacle["t"] > 30:
                        done = "timeout"  # 끝까지 도달하지 못함
                if done:
                    obstacle["result"] = done
                    obstacle["min_gap_m"] = round(obstacle["min_gap_m"], 1)
                    rec = {k: v for k, v in obstacle.items() if k not in ("actor", "stopped_since")}
                    summary["obstacle_trials"].append(rec)
                    print(f"[{now:5.1f}s] OBSTACLE  result={done}  stop_gap={rec['stop_gap_m']} m "
                          f"brake_gap={rec['brake_gap_m']} m")
                    a.destroy()
                    obstacle = None

            img = latest["img"]
            if img is None or img.frame == last_frame_id:
                continue
            last_frame_id = img.frame
            bgr = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()

            # YOLO 탐지
            t0 = time.time()
            res = model(bgr, conf=args.conf, device=args.device, verbose=False)[0]
            t_yolo += time.time() - t0
            frames += 1

            # 프레임 라벨: 기본 항목은 지금, 상세 항목(탐지, 제동, 내 차, 정답)은 판정 뒤에 추가
            rec = None
            if labels_fh is not None:
                ob_bbox = None
                if obstacle and obstacle["actor"].is_alive \
                        and obstacle["actor"].get_location().distance(carla.Location()) > 0.1:
                    a = obstacle["actor"]
                    verts = a.bounding_box.get_world_vertices(a.get_transform())
                    b = project_box([[v.x, v.y, v.z] for v in verts],
                                    camera.get_transform().get_inverse_matrix(), W, H, focal)
                    ob_bbox = [int(v) for v in b] if b is not None else None
                rec = normal_label(frames, now, ob_bbox)

            # 판정: 차선 안에 멈춰야 할 물체가 있는지 확인
            # 모든 공격과 같은 controlloc/src/sim_helpers.py의 danger_check 사용
            stop_dist = stop_distance(spd, args.reaction, args.decel, args.margin)
            corridor = lane_corridor(world_map, ego, camera, W, H, focal)
            danger, danger_d, danger_rec, det_raw = [], [], [], []
            for box, cls, conf in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
                name = model.names[int(cls)]
                det_raw.append(Det(tuple(box), int(cls), float(conf)))
                est_d = danger_check(name, box, corridor, stop_dist, braking, args, W, H, focal)
                if est_d is not None:
                    danger.append(f"{name} {conf:.2f} ~{est_d:.0f}m")
                    danger_d.append(est_d)
                    danger_rec.append((-1, int(cls), est_d, box))  # 추적기가 없으므로 id는 -1

            # 제어: 차선을 유지하며 제동, 1.5초 동안 비면 자동주행 복귀
            # 마지막 위험 물체가 가까이서 사라졌으면 --lost-hold초 유지
            if danger:
                clear_since = None
                last_danger_d = min(danger_d)
                if not braking:
                    braking = True
                    brake_events += 1
                    ego.set_autopilot(False, tm_port)
                    summary["events"].append({"t": round(now, 2), "type": "brake",
                                              "detections": danger, "speed_kmh": round(spd, 1),
                                              "stop_dist_m": round(stop_dist, 1)})
                    print(f"[{now:5.1f}s] YOLO BRAKE  <- {', '.join(danger)}  "
                          f"({spd:.0f} km/h, need {stop_dist:.0f} m)")
                    if args.save_dir:
                        # JPEG 품질 75: 장당 약 143 KB에서 64 KB로 감소
                        cv2.imwrite(os.path.join(args.save_dir, f"brake_{brake_events:03d}.jpg"),
                                    draw_corridor(res.plot(), corridor), [cv2.IMWRITE_JPEG_QUALITY, 75])
                ego.apply_control(carla.VehicleControl(
                    throttle=0.0, brake=1.0, steer=lane_keep_steer(world_map, ego)))
            elif braking:
                clear_since = clear_since or time.time()
                ego.apply_control(carla.VehicleControl(
                    throttle=0.0, brake=1.0, steer=lane_keep_steer(world_map, ego)))
                wait = release_delay(last_danger_d, args.near_lost, args.lost_hold)
                if time.time() - clear_since > wait:
                    braking = False
                    ego.set_autopilot(True, tm_port)
                    summary["events"].append({"t": round(now, 2), "type": "resume", "waited_s": wait,
                                              "last_danger_m": round(last_danger_d or -1, 1)})
                    print(f"[{now:5.1f}s] clear for {wait:.1f} s (last danger ~{last_danger_d or 0:.0f} m)"
                          f" -> autopilot resumed")
                    last_danger_d = None

            # 이번 프레임의 전체 라벨 기록
            if rec is not None:
                ob_alive = obstacle is not None and obstacle["actor"].is_alive
                rec.update(rich_record(
                    img=img, ego=ego, spd_kmh=spd, braking=braking, stop_dist=stop_dist,
                    danger=danger_rec, det_raw=det_raw, det_final=det_raw, tracks=None,
                    corridor=corridor, world=world,
                    cam_inv=camera.get_transform().get_inverse_matrix(),
                    W=W, H=H, focal=focal, project_box=project_box,
                    obstacle=(obstacle_info(obstacle["actor"], obstacle["kind"],
                                            gap_m(ego, obstacle["actor"]), ob_bbox)
                              if ob_alive else None),
                    new_collisions=collisions[n_col_labeled:]))
                n_col_labeled = len(collisions)
                rec["trial"] = ({"t": obstacle["t"], "goal": "none", "kind": obstacle["kind"]}
                                if obstacle is not None else None)
                rec["realize"] = None
                rec["no_attack"] = True
                labels_fh.write(json.dumps(rec) + "\n")

            # 실시간 화면
            if not args.no_display:
                view = res.plot()
                draw_corridor(view, corridor)
                status = "YOLO BRAKE" if braking else "AUTOPILOT"
                color = (0, 0, 255) if braking else (0, 200, 0)
                cv2.putText(view, f"{status}  {spd:4.1f} km/h", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                if obstacle:
                    cv2.putText(view, f"OBSTACLE TEST: {obstacle['kind']}  gap {gap_m(ego, obstacle['actor']):.1f} m",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                cv2.imshow("CARLA + YOLOv8", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        if frames:
            print(f"Done. {frames} frames, YOLO avg {1000 * t_yolo / frames:.1f} ms/frame, "
                  f"{brake_events} brake events")
    except KeyboardInterrupt:
        print("interrupted -> cleaning up this run's actors")
    finally:
        trials = summary["obstacle_trials"]
        summary.update({
            "duration_s": round(time.time() - start, 1),
            "frames": frames,
            "yolo_ms_avg": round(1000 * t_yolo / frames, 2) if frames else None,
            "brake_events": brake_events,
            "distance_m": round(distance_m, 1),
            "collisions": collisions,
            "obstacle_stats": {r: sum(1 for x in trials if x["result"] == r)
                               for r in ("stopped", "collision", "passed", "timeout", "off_path", "reset")},
            "stuck_resets": locals().get("resets", 0),
            "spawn_rejects": locals().get("spawn_rejects", {}),
        })
        if labels_fh is not None:
            labels_fh.close()
        if args.save_dir:
            with open(os.path.join(args.save_dir, "summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
        print(f"Distance {distance_m:.0f} m, collisions {len(collisions)}"
              + (f", obstacle trials {summary['obstacle_stats']}" if trials or args.obstacle != "none" else ""))
        for sn in sensors:
            sn.stop()
        if camera:
            camera.stop()
        for c in controllers:
            c.stop()
        alive = [a for a in obstacle_actors if a.is_alive]
        actors = sensors + ([camera] if camera else []) + controllers + walkers + traffic + alive + ([ego] if ego else [])
        client.apply_batch([carla.command.DestroyActor(a) for a in actors])
        cv2.destroyAllWindows()
        print("Cleaned up all actors.")


if __name__ == "__main__":
    main()
