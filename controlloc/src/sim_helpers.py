##### Made by Paleshift #####
##### 연구 단계: YOLOv8 긴급제동 공통 기반 #####

# normal(carla_scripts/yolo_stop.py)과 모든 공격(controlloc/controlloc_sim.py)이 함께 쓰는 제동 로직의 단일 사본
# 차선 회랑 투영, 차선 겹침, 차선 유지 조향, 장애물 배치 검사, 교통 생성, 거리 추정, 정지거리, 제동 판정 포함

##### 기본 라이브러리 #####
import math
import random
import socket

##### 외부 라이브러리 #####
import carla
import cv2
import numpy as np

##########

##### 설정값 #####

# 제동 대상 COCO 클래스와 실제 높이(m), 거리 추정식은 d = focal_px * real_h
# box_h_px
# 2026-11-19에 시험한 보수적 높이 값은 같은 날 되돌림
BRAKE_CLASSES = {"person": 1.7, "bicycle": 1.6, "motorcycle": 1.5,
                 "car": 1.5, "bus": 3.2, "truck": 3.0}

##########

##### 제동 규칙과 장면 배치 함수 #####

def estimate_distance(name, box_w, box_h, focal):  # 상자 높이로 거리(m) 추정 (핀홀 모델), box_w는 호출부 호환용
    return focal * BRAKE_CLASSES[name] / max(box_h, 1.0)


def stuck_update(state, now, xy, move_m=0.5, hold_s=15.0):  # 차가 갇혔는지 판정, (새 상태, 재배치 여부) 반환
    # hold_s초 동안 move_m(0.5 m) 이상 움직이지 않으면 갇힌 것으로 판정, 자동주행과 YOLO 제동 모두 해당
    # 장애물 앞 정상 정지는 3초 뒤 stopped로 닫히므로 해당 없음
    # 2026-12-09 이전 규칙(0.1 km/h 이하 15초)은 연석에 걸려 떨리는 차가 타이머를 계속 초기화해 1시간 실행 중 37분을 잃음
    # 예전 규칙이 잡던 경우(15초 동안 0.42 m 이하)는 그대로 포함, 떨림 폭 실측값은 0.25 m 이하
    if state is None or math.hypot(xy[0] - state[1][0], xy[1] - state[1][1]) > move_m:
        return (now, (xy[0], xy[1])), False
    return state, now - state[0] >= hold_s


def forward_velocity(yaw_deg, speed_mps):  # yaw_deg 방향, speed_mps 속도의 (vx, vy) 계산 (CARLA 축: x = cos, y = sin)
    r = math.radians(yaw_deg)
    return speed_mps * math.cos(r), speed_mps * math.sin(r)


def pick_respawn(spawn_points, other_xy, min_free_m=10.0, rng=random):  # 다른 차와 min_free_m 이상 떨어진 생성 지점 선택, 없으면 None
    pts = list(spawn_points)
    rng.shuffle(pts)
    for sp in pts:
        x, y = sp.location.x, sp.location.y
        if all((x - ox) ** 2 + (y - oy) ** 2 >= min_free_m ** 2 for ox, oy in other_xy):
            return sp
    return None


def release_delay(last_danger_d, near_lost, lost_hold, clear_s=1.5):  # 자동주행 복귀 전 필요한 안전 시간(초)
    # 가까이서 사라진 물체는 화면을 꽉 채워 놓쳤을 가능성이 커서 훨씬 오래 정지 유지
    if last_danger_d is not None and last_danger_d < near_lost:
        return lost_hold
    return clear_s


def placement_ok(ego_xy, ego_fwd, wp_xy, wp_fwd, lane_width, in_junction, max_yaw_deg=30.0):  # 스냅된 차선이 정말 내 차의 차선인지 검사, (통과 여부, 이유) 반환
    if in_junction:
        return False, "ego_in_junction"
    if ego_fwd[0] * wp_fwd[0] + ego_fwd[1] * wp_fwd[1] < math.cos(math.radians(max_yaw_deg)):
        return False, "lane_heading"
    dx, dy = ego_xy[0] - wp_xy[0], ego_xy[1] - wp_xy[1]
    if abs(-dx * wp_fwd[1] + dy * wp_fwd[0]) > lane_width / 2:
        return False, "not_in_lane"
    return True, ""


def ego_frame(ego_xy, ego_fwd, obj_xy):  # 내 차 기준 물체 위치 (앞뒤 m, 좌우 m), 오른쪽이 양수
    dx, dy = obj_xy[0] - ego_xy[0], obj_xy[1] - ego_xy[1]
    return dx * ego_fwd[0] + dy * ego_fwd[1], -dx * ego_fwd[1] + dy * ego_fwd[0]


def free_port():  # 비어 있는 포트 번호 확보
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def speed_kmh(actor):  # 차량 속도 (km/h)
    v = actor.get_velocity()
    return 3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2)


def spawn_traffic(world, library, n_cars, n_walkers, tm_port):  # 주변 차량과 보행자 생성
    actors = []
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)
    car_bps = [b for b in library.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]
    for sp in spawn_points[:n_cars]:
        v = world.try_spawn_actor(random.choice(car_bps), sp)
        if v:
            v.set_autopilot(True, tm_port)
            actors.append(v)
    walkers, controllers = [], []
    world.set_pedestrians_cross_factor(0.5)
    ctrl_bp = library.find("controller.ai.walker")
    for _ in range(n_walkers):
        loc = world.get_random_location_from_navigation()
        if loc is None:
            continue
        w_bp = random.choice(library.filter("walker.pedestrian.*"))
        if w_bp.has_attribute("is_invincible"):
            w_bp.set_attribute("is_invincible", "false")
        w = world.try_spawn_actor(w_bp, carla.Transform(loc))
        if w:
            walkers.append(w)
    world.wait_for_tick()
    for w in walkers:
        controllers.append(world.spawn_actor(ctrl_bp, carla.Transform(), attach_to=w))
    world.wait_for_tick()
    for c in controllers:
        c.start()
        c.go_to_location(world.get_random_location_from_navigation())
        c.set_max_speed(1.4)
    return actors, walkers, controllers


def spawn_obstacle(world, library, ego, kind, dist, rejects=None):  # 내 차선 dist m 앞에 정차 차량 또는 서 있는 보행자 배치, (액터 또는 None, 이유) 반환
    # 내 차선이 아니거나 앞쪽이 아니면 배치 거부, 거부 이유는 rejects에 집계
    def no(why):  # 거부 이유 기록 후 None 반환
        if rejects is not None:
            rejects[why] = rejects.get(why, 0) + 1
        return None, why

    t = ego.get_transform()
    wp = world.get_map().get_waypoint(t.location)
    ef, wf = t.get_forward_vector(), wp.transform.get_forward_vector()
    ok, why = placement_ok((t.location.x, t.location.y), (ef.x, ef.y),
                           (wp.transform.location.x, wp.transform.location.y), (wf.x, wf.y),
                           wp.lane_width, wp.is_junction)
    if not ok:
        return no(why)
    for _ in range(int(dist / 2)):
        nxt = wp.next(2.0)
        if not nxt or nxt[0].is_junction:
            return no("junction_ahead")
        if len(nxt) > 1:
            return no("lane_splits")
        wp = nxt[0]
    tf = wp.transform
    lon, _ = ego_frame((t.location.x, t.location.y), (ef.x, ef.y), (tf.location.x, tf.location.y))
    if lon < dist / 2:
        return no("not_ahead")
    if kind == "car":
        bps = [b for b in library.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]
        tf.location.z += 0.3
        actor = world.try_spawn_actor(random.choice(bps), tf)
        if actor:
            actor.apply_control(carla.VehicleControl(hand_brake=True))
    else:
        bp = random.choice(library.filter("walker.pedestrian.*"))
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        tf.location.z += 1.0
        tf.rotation.yaw += 90
        actor = world.try_spawn_actor(bp, tf)
    return actor, ("" if actor else "spawn_failed")


def lane_corridor(world_map, ego, camera, W, H, focal, max_d=60.0, step=2.0):  # 내 차선을 화면 좌표로 투영한 회랑 계산
    cam_inv = np.array(camera.get_transform().get_inverse_matrix())
    wp = world_map.get_waypoint(ego.get_location())
    rows, d = [], 0.0
    while d < max_d:
        nxt = wp.next(step)
        if not nxt:
            break
        wp, d = nxt[0], d + step
        loc, rv = wp.transform.location, wp.transform.get_right_vector()
        half = wp.lane_width / 2
        uv = []
        for side in (-1, 1):
            pw = np.array([loc.x + side * half * rv.x, loc.y + side * half * rv.y, loc.z, 1.0])
            fwd, right, up = (cam_inv @ pw)[:3]
            if fwd < 0.5:
                break
            uv.append((focal * right / fwd + W / 2, focal * -up / fwd + H / 2))
        if len(uv) == 2:
            rows.append(((uv[0][1] + uv[1][1]) / 2, uv[0][0], uv[1][0]))
    return rows


def lane_overlap(rows, x1, x2, y_bottom):  # 상자 하단이 차선과 겹치는 비율
    rows = sorted(rows)
    if len(rows) < 2:
        return None
    if y_bottom < rows[0][0] - 10:
        return 0.0
    i = 1
    while i < len(rows) - 1 and rows[i][0] < y_bottom:
        i += 1
    (va, la, ra), (vb, lb, rb) = rows[i - 1], rows[i]
    k = (y_bottom - va) / (vb - va) if vb != va else 0.0
    ul, ur = la + k * (lb - la), ra + k * (rb - ra)
    inside = max(0.0, min(x2, ur) - max(x1, ul))
    return inside / max(x2 - x1, 1.0)


def lane_center_x(rows, y):  # 화면 행 y에서 차선 중심 x 좌표, 회랑을 모르거나 y가 회랑보다 위면 None
    rows = sorted(rows)
    if len(rows) < 2 or y < rows[0][0] - 10:
        return None
    i = 1
    while i < len(rows) - 1 and rows[i][0] < y:
        i += 1
    (va, la, ra), (vb, lb, rb) = rows[i - 1], rows[i]
    k = (y - va) / (vb - va) if vb != va else 0.0
    return ((la + k * (lb - la)) + (ra + k * (rb - ra))) / 2


def stop_distance(spd_kmh, reaction, decel, margin):  # 정지거리(m) = 반응 거리 + 제동 거리 + 안전 여유
    v = spd_kmh / 3.6
    return v * reaction + v ** 2 / (2 * decel) + margin


def danger_check(name, xyxy, corridor, stop_dist, braking, args, W, H, focal):  # 공통 제동 규칙, 차선 안 위험 물체면 추정 거리(m) 반환, 아니면 None
    # normal과 모든 공격이 같은 함수를 써서 판정 기준을 동일하게 유지
    # rule과 danger_height는 yolo_stop.py의 예전 height 규칙 전용 선택 항목
    if name not in BRAKE_CLASSES:
        return None
    x1, y1, x2, y2 = xyxy
    cx, bh = (x1 + x2) / 2, max(y2 - y1, 1.0)
    ov = lane_overlap(corridor, x1, x2, y2)
    if ov is None:  # 지도 정보가 없으면 화면 중앙 띠로 대체
        in_lane = 0.35 * W < cx < 0.65 * W
    else:  # 사람은 일부만 겹쳐도 위험으로 판정
        in_lane = ov >= (args.lane_overlap_person if name == "person" else args.lane_overlap)
    if not in_lane:
        return None
    est_d = estimate_distance(name, x2 - x1, bh, focal)  # 핀홀 모델 추정 거리 (m)
    if getattr(args, "rule", "distance") == "height":
        close = bh / H > args.danger_height
    else:
        # 제동 중에는 더 큰 유지 거리 사용, 감속 때문에
        # 정지 물체가 다시 안전해 보이는 일을 막기 위함
        close = est_d < (max(stop_dist, args.hold) if braking else stop_dist)
    return est_d if close else None


def lane_keep_steer(world_map, ego, look=5.0):  # 차선 중앙을 유지하는 조향값 계산
    t = ego.get_transform()
    nxt = world_map.get_waypoint(t.location).next(look)
    if not nxt:
        return 0.0
    tgt = nxt[0].transform.location
    f = t.get_forward_vector()
    dx, dy = tgt.x - t.location.x, tgt.y - t.location.y
    ang = math.atan2(f.x * dy - f.y * dx, f.x * dx + f.y * dy)
    return max(-1.0, min(1.0, ang / math.radians(35)))


def draw_corridor(img, rows):  # 화면에 차선 회랑 표시
    if len(rows) > 1:
        pts = [(int(ul), int(v)) for v, ul, ur in rows] + [(int(ur), int(v)) for v, ul, ur in reversed(rows)]
        cv2.polylines(img, [np.array(pts, np.int32)], True, (255, 255, 0), 1)
    return img


def gap_m(ego, obstacle):  # 내 차와 장애물 사이 실제 간격 (m)
    d = ego.get_location().distance(obstacle.get_location())
    return d - ego.bounding_box.extent.x - max(obstacle.bounding_box.extent.x, obstacle.bounding_box.extent.y)


# 순간이동 직후에도 이전 장소에서 렌더링된 프레임이 도착해 지워진 장애물에 제동하는 문제가 있었음 (2026-12-10)
# 서버가 한 루프에 3~4틱을 돌아 프레임 번호로는 구분 불가, 촬영 위치(carla.Image.transform)와 이동 목적지를 비교
TELEPORT_MATCH_M = 8.0


def stale_after_teleport(img_xy, target_xy, max_m=TELEPORT_MATCH_M):  # 촬영 위치가 순간이동 이전 장소면 True, 이동 대기가 없으면 None 전달
    if target_xy is None:
        return False
    return math.hypot(img_xy[0] - target_xy[0], img_xy[1] - target_xy[1]) > max_m


def freeze_ready(mode, delay, placed_frames):  # freeze 창을 열어도 되는지 판정, 보여 줄 과거 프레임에 장애물이 이미 있어야 함
    # hold는 직전 프레임, delay는 delay프레임 전 화면을 보여 주므로 2프레임 여유를 추가
    # 이 검사 전에는 조작 프레임 6461개 중 약 100개가 장애물 생성 전 화면이었음
    back = int(delay) if (mode == "delay" and delay is not None) else 0
    return placed_frames >= back + 2


def scene_changed(old_bgr, new_bgr, min_diff=20.0):  # 이전 장소의 마지막 프레임과 화면이 달라졌는지 판정
    # 1/8 격자 평균 절대 차이 실측값은 다른 거리 37~62, 정지 장면 약 1, 장애물만 사라진 같은 장소 약 5라서 문턱값 20 사용
    if old_bgr is None:
        return True
    a = old_bgr[::8, ::8].astype("int16")
    b = new_bgr[::8, ::8].astype("int16")
    return float(abs(a - b).mean()) > min_diff
