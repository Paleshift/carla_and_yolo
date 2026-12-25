##### Made by Paleshift #####
##### 연구 단계: 프레임 라벨 기록 (ids-v1) #####

# controlloc_sim.py가 labels.jsonl에 쓰는 프레임별 상세 기록
# 2026-12-03부터 스키마 ids-v1, 모든 실험이 같은 의미의 같은 항목을 기록
# rich_record: sim_frame, sim_t, ego, brake, det_raw, det_final, tracks, lane, gt_actors, obstacle, collisions
# ids_record: exp, scene, attack, det_clean, obstacle_det, glare, freeze, overlay, img
# 상자는 카메라 픽셀 기준 [x1, y1, x2, y2]
# frame_attack_record와 overlay_record는 11월 실행 결과를 읽기 위한 이전 형식

##### 기본 라이브러리 #####
import math
from typing import NamedTuple, Optional, Tuple

##########

##### 설정값 #####

GT_RANGE_M = 60.0  # 내 차에서 이 거리 안의 실제 물체만 기록 (앞뒤 모두)

##########

##### 라벨 기록 함수 #####

class Det(NamedTuple):  # YOLOv5를 불러오지 않고 쓰는 최소 탐지 형식
    xyxy: Tuple[float, float, float, float]
    cls: Optional[int]
    conf: float


def _r(v, n=1):  # 소수점 반올림
    return None if v is None else round(float(v), n)


def box(xyxy):  # 상자 좌표 반올림
    return [round(float(v), 1) for v in xyxy]


def det_list(dets):  # 탐지 목록을 [[클래스, 신뢰도, 상자], ...]로 변환
    return [[int(d.cls) if d.cls is not None else None, _r(d.conf, 3), box(d.xyxy)] for d in dets]


def track_list(tracks):  # 추적 목록을 [[id, 클래스, 점수, 상자, 놓친 프레임 수], ...]로 변환, 0이면 이번 프레임에 탐지와 연결됨
    return [[int(t.id), int(t.cls) if t.cls is not None else None, _r(getattr(t, "score", None), 3),
             box(t.xyxy), getattr(t, "time_since_update", None)] for t in tracks]


def ego_state(ego, spd_kmh, braking):  # 내 차의 위치, 속도, 조작값
    t = ego.get_transform()
    c = ego.get_control()
    return {"speed_kmh": _r(spd_kmh, 2),
            "x": _r(t.location.x, 2), "y": _r(t.location.y, 2), "z": _r(t.location.z, 2),
            "yaw": _r(t.rotation.yaw, 2), "pitch": _r(t.rotation.pitch, 2), "roll": _r(t.rotation.roll, 2),
            "throttle": _r(c.throttle, 3), "steer": _r(c.steer, 3), "brake": _r(c.brake, 3),
            "autopilot": not braking}


def lane_rows(corridor):  # 차선 회랑을 행 단위 목록으로 변환
    return [[_r(y), _r(xl), _r(xr)] for y, xl, xr in sorted(corridor)]


def _ego_frame(t, loc):  # 내 차 기준 좌표 변환
    f = t.get_forward_vector()
    dx, dy = loc.x - t.location.x, loc.y - t.location.y
    n = math.hypot(f.x, f.y) or 1.0
    fx, fy = f.x / n, f.y / n
    return dx * fx + dy * fy, -dx * fy + dy * fx  # 앞쪽 거리, 오른쪽 거리 (CARLA 왼손 좌표계)


def gt_actors(world, ego, cam_inv, W, H, focal, project_box, skip_ids=(), max_d=GT_RANGE_M):  # 내 차 주변의 모든 차량과 보행자 정답 위치
    et = ego.get_transform()
    out = []
    actors = world.get_actors()
    for kind, flt in (("vehicle", "vehicle.*"), ("walker", "walker.pedestrian.*")):
        for a in actors.filter(flt):
            if a.id == ego.id or a.id in skip_ids:
                continue
            loc = a.get_location()
            d = loc.distance(et.location)
            if d > max_d:
                continue
            lon, lat = _ego_frame(et, loc)
            v = a.get_velocity()
            verts = a.bounding_box.get_world_vertices(a.get_transform())
            b = project_box([[p.x, p.y, p.z] for p in verts], cam_inv, W, H, focal)
            out.append({"id": a.id, "type": a.type_id, "kind": kind, "dist_m": _r(d, 2),
                        "lon_m": _r(lon, 2), "lat_m": _r(lat, 2),
                        "speed_kmh": _r(3.6 * math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2), 1),
                        "bbox": box(b) if b is not None else None})
    return out


def box_iou(a, b):  # 두 상자의 IoU
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def obstacle_match(dets, gt_box):  # 장애물과 가장 잘 겹치는 탐지 {iou, conf, cls}, 없으면 iou 0과 conf None
    if gt_box is None:
        return None
    best, bi = None, 0.0
    for d in dets:
        i = box_iou(d.xyxy, gt_box)
        if i > bi:
            best, bi = d, i
    return {"iou": _r(bi, 3), "conf": _r(best.conf, 3) if best is not None else None,
            "cls": int(best.cls) if best is not None and best.cls is not None else None}


def obstacle_info(actor, kind, gap, bbox):  # 현재 장애물의 종류, 간격, 상자 정보
    if actor is None:
        return None
    return {"id": actor.id, "kind": kind, "gap_m": _r(gap, 2),
            "bbox": [int(v) for v in bbox] if bbox is not None else None}


def frame_attack_record(*, det_final, det_clean, glare, obstacle_gt_box):  # glare와 freeze 실험의 추가 항목 (2026-11-21)
    return {
        "det_clean": det_list(det_clean) if det_clean is not None else None,
        "obstacle_det": (None if obstacle_gt_box is None else
                         {"attacked": obstacle_match(det_final, obstacle_gt_box),
                          "clean": obstacle_match(det_clean, obstacle_gt_box) if det_clean is not None else None}),
        "glare": glare,
    }


def overlay_record(*, det_final, det_clean, overlay, obstacle_gt_box):  # overlay 실험의 추가 항목
    return {
        "det_clean": det_list(det_clean) if det_clean is not None else None,
        "obstacle_det": (None if obstacle_gt_box is None else
                         {"attacked": obstacle_match(det_final, obstacle_gt_box),
                          "clean": obstacle_match(det_clean, obstacle_gt_box) if det_clean is not None else None}),
        "overlay": overlay,
    }


# 통일된 IDS 라벨 (2026-12-03, ids-v1)
# 모든 실험(normal, move_in, move_out, overlay, gamma, glare, freeze)이 같은 항목을 같은 의미로 기록
EXPERIMENTS = ("normal", "move_in", "move_out", "overlay", "gamma", "glare", "freeze")
IDS_KEYS = ("exp", "scene", "attack", "det_clean", "obstacle_det", "glare", "freeze", "overlay", "img")


def experiment_name(attack_goal, realize, no_attack):  # 실행 설정에서 실험 이름 결정
    if no_attack:
        return "normal"
    if realize == "inject":
        return "move_in" if attack_goal == "move-in" else "move_out"
    return realize


def attack_params(kind, trial):  # 현재 시도의 공격 설정값, 공격 종류별로 항상 같은 항목
    if trial is None or kind is None:
        return None
    g = trial.get
    common = {"frames": g("inject_level") if kind == "move_in" else g("blind_level"),
              "start_dist_m": g("inject_dist_m") if kind == "move_in" else g("start_dist")}
    extra = {
        "move_in": {"conf": g("inject_conf")},
        "move_out": {},
        "overlay": {"patch_id": g("overlay_patch_id"), "patch_kind": g("overlay_kind"),
                    "size": g("overlay_size"), "pos": g("overlay_pos"), "family": g("overlay_family")},
        "gamma": {"gamma": g("gamma"), "contrast": g("gamma_contrast"), "cast": g("gamma_cast")},
        "glare": {"size": g("glare_rel_radius"), "intensity": g("glare_intensity"),
                  "bloom": g("glare_bloom_rel"), "color": g("glare_color"),
                  "offset": g("glare_offset_frac")},
        "freeze": {"mode": g("freeze_mode"), "delay": g("freeze_delay")},
    }[kind]
    return {**common, **extra}


def ids_record(*, exp, scene, kind, window, active, tick, params, det_final, det_clean,
               obstacle_gt_box, glare=None, freeze=None, overlay=None, img=None):  # 프레임별 통일 IDS 항목 생성
    # attack.active: 픽셀이나 탐지 목록이 실제로 바뀐 프레임만 True, IDS의 양성 정답
    # attack.window: 시도의 공격 창이 열려 있는지, 대상 고정 전에는 active가 False일 수 있음
    # attack.tick: 연속 조작 프레임 번호(첫 프레임 0), 조작이 없으면 None
    # det_clean: 조작 프레임에서 공격이 없었을 때의 탐지, 그 외 None
    return {
        "exp": exp, "scene": scene,
        "attack": {"kind": kind, "window": bool(window), "active": bool(active),
                   "tick": tick if active else None, "params": params if window else None},
        "det_clean": det_list(det_clean) if (active and det_clean is not None) else None,
        "obstacle_det": (None if obstacle_gt_box is None else
                         {"attacked": obstacle_match(det_final, obstacle_gt_box),
                          "clean": (obstacle_match(det_clean, obstacle_gt_box)
                                    if (active and det_clean is not None) else None)}),
        "glare": glare, "freeze": freeze, "overlay": overlay, "img": img,
    }


def rich_record(*, img, ego, spd_kmh, braking, stop_dist, danger, det_raw, det_final, tracks,
                corridor, world, cam_inv, W, H, focal, project_box, obstacle=None, new_collisions=()):  # 카메라 프레임 하나의 상세 항목 생성, danger는 [(추적 id 또는 -1, 클래스, 추정 거리, 상자), ...]
    return {
        "sim_frame": int(img.frame), "sim_t": _r(img.timestamp, 4),
        "ego": ego_state(ego, spd_kmh, braking),
        "brake": {"braking": bool(braking), "stop_dist_m": _r(stop_dist, 2),
                  "danger": [[int(i), int(c) if c is not None else None, _r(d, 2), box(b)]
                             for i, c, d, b in danger]},
        "det_raw": det_list(det_raw),
        "det_final": det_list(det_final),
        "tracks": track_list(tracks) if tracks is not None else None,
        "lane": lane_rows(corridor),
        "gt_actors": gt_actors(world, ego, cam_inv, W, H, focal, project_box),
        "obstacle": obstacle,
        "collisions": [{"other": c["other"], "other_id": c["other_id"]} for c in new_collisions],
    }
