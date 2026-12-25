##### Made by Paleshift #####
##### 연구 단계: 패치 학습용 프레임 촬영 #####

# 거리별 EoT 패치 학습에 쓸 정상 프레임 촬영
# 앞에 세운 차 또는 보행자를 향해 제동 없이 다가가며 목표 거리마다 프레임과 정답 상자를 저장
# <저장 폴더>/<종류>/d<거리>.png와 manifest.json 생성, generate_patch_v8.py --manifest-frames의 입력
# python capture_eot_frames.py --kind car --out-dir eot_frames --distances 32 25 18 12

##### 기본 라이브러리 #####
import argparse
import json
import math
import os
import random
import sys
import time

##### 외부 라이브러리 #####
try:
    import carla
except ImportError:  # CARLA가 없는 환경에서도 보조 함수는 불러올 수 있게 함
    carla = None
import cv2
import numpy as np

##### 프로젝트 모듈 #####
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.sim_helpers import free_port, spawn_obstacle, gap_m, speed_kmh
from src.projection import project_box

##########

##### 촬영 함수 #####

def capture_manifest_entry(source, kind, distance_m, obstacle_box):  # generate_patch_v8.py가 읽는 형식의 기록 하나
    return {"source": source, "kind": kind, "distance_m": distance_m,
            "obstacle_box": [int(v) for v in obstacle_box]}


def obstacle_gt_box(obstacle, camera, W, H, focal):  # 장애물 3차원 상자를 화면에 투영한 정답 상자
    verts = obstacle.bounding_box.get_world_vertices(obstacle.get_transform())
    box = project_box([[v.x, v.y, v.z] for v in verts],
                      camera.get_transform().get_inverse_matrix(), W, H, focal)
    if box is None:
        return None
    return [int(round(v)) for v in box]


def main(argv=None):  # 촬영 실행
    ap = argparse.ArgumentParser(description="Capture clean frames of one obstacle at several distances for distance-EoT patches", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--out-dir", default="eot_frames")
    ap.add_argument("--distances", type=float, nargs="+", default=[32, 25, 18, 12])
    ap.add_argument("--tol", type=float, default=1.5, help="distance match tolerance (m)")
    ap.add_argument("--kind", "--obstacle-kind", dest="kind", choices=["car", "walker"], default="car")
    ap.add_argument("--spawn-dist", type=float, default=40.0)
    ap.add_argument("--max-seconds", type=float, default=90.0)
    ap.add_argument("--attempts", type=int, default=6, help="re-spawn tries if a capture set fails")
    args = ap.parse_args(argv)

    out_dir = os.path.join(args.out_dir, args.kind)
    os.makedirs(out_dir, exist_ok=True)
    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    world = client.get_world()
    world_map = world.get_map()
    library = world.get_blueprint_library()
    tm = client.get_trafficmanager(free_port())
    tm_port = tm.get_port()
    W, H, FOV = 640, 384, 90
    focal = W / (2 * math.tan(math.radians(FOV / 2)))

    manifest = []
    for attempt in range(args.attempts):
        if len(manifest) == len(args.distances):
            break
        manifest = []
        actors = []
        try:
            ego_bp = library.find("vehicle.tesla.model3")
            ego_bp.set_attribute("role_name", "hero")
            ego = None
            for sp in random.sample(world_map.get_spawn_points(), 50):
                ego = world.try_spawn_actor(ego_bp, sp)
                if ego:
                    break
            if ego is None:
                continue
            actors.append(ego)
            tm.ignore_vehicles_percentage(ego, 100)
            tm.ignore_walkers_percentage(ego, 100)
            tm.auto_lane_change(ego, False)
            ego.set_autopilot(True, tm_port)

            cam_bp = library.find("sensor.camera.rgb")
            cam_bp.set_attribute("image_size_x", str(W))
            cam_bp.set_attribute("image_size_y", str(H))
            cam_bp.set_attribute("fov", str(FOV))
            camera = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.5, z=1.6)), attach_to=ego)
            actors.append(camera)
            latest = {"img": None}
            camera.listen(lambda im: latest.__setitem__("img", im))

            # 내 차가 속도를 낸 뒤 장애물 배치
            t0 = time.time()
            while speed_kmh(ego) < 15 and time.time() - t0 < 20:
                world.wait_for_tick()
            obstacle, _reason = spawn_obstacle(world, library, ego, args.kind, args.spawn_dist)
            if obstacle is None:
                continue
            actors.append(obstacle)

            captured = set()
            start = time.time()
            last_frame = -1
            while time.time() - start < args.max_seconds and len(captured) < len(args.distances):
                world.wait_for_tick()
                img = latest["img"]
                if img is None or img.frame == last_frame:
                    continue
                last_frame = img.frame
                g = gap_m(ego, obstacle)
                if g < min(args.distances) - args.tol:
                    break  # 가장 가까운 목표 거리를 지났거나 곧 부딪힘
                for d in args.distances:
                    if d in captured or abs(g - d) > args.tol:
                        continue
                    bgr = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()
                    box = obstacle_gt_box(obstacle, camera, W, H, focal)
                    if box is None:
                        continue
                    fn = os.path.join(out_dir, f"d{int(round(d))}.png")
                    cv2.imwrite(fn, bgr)
                    manifest.append(capture_manifest_entry(fn, args.kind, round(g, 1), box))
                    captured.add(d)
                    print(f"captured d~{d} m (gap {g:.1f}) obstacle_box={box}")
            if len(manifest) == len(args.distances):
                break
            print(f"attempt {attempt+1}: captured {len(manifest)}/{len(args.distances)}, retrying")
        finally:
            for a in actors:
                try:
                    a.destroy()
                except Exception:
                    pass

    manifest.sort(key=lambda e: -e["distance_m"])  # 먼 거리부터 정렬
    out = os.path.join(out_dir, "manifest.json")
    with open(out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nwrote {out} with {len(manifest)} frames: {[e['distance_m'] for e in manifest]}")
    return manifest


if __name__ == "__main__":
    main()
