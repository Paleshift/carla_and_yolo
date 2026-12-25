##### Made by Paleshift #####
##### 연구 단계: 패치 위치와 3차원 투영 #####

# 장애물 상자를 기준으로 패치를 합성할 화면 위치 계산
# 화면 좌표에서 계산하므로 차량 3차원 모델이 필요 없고 거리 변화에 따라 패치 크기도 함께 변함

##### 외부 라이브러리 #####
import numpy as np

##########

##### 화면 좌표 계산 #####

def rear_patch_quad(bbox, frac_w=0.6, frac_h=0.5, frame_wh=None):  # 상자 하단 중앙(차량 후면)의 네 꼭짓점 (좌상, 우상, 우하, 좌하)
    # 폭 frac_w, 높이 frac_h 비율, frame_wh가 있으면 화면 안으로 자르기
    x1, y1, x2, y2 = bbox
    w, h = (x2 - x1), (y2 - y1)
    cx = (x1 + x2) / 2.0
    px1, px2 = cx - frac_w * w / 2.0, cx + frac_w * w / 2.0
    py2 = y2
    py1 = y2 - frac_h * h
    quad = np.array([[px1, py1], [px2, py1], [px2, py2], [px1, py2]], dtype=np.float32)
    quad[:, 0] = np.clip(quad[:, 0], 0, (frame_wh[0] - 1) if frame_wh else None)
    quad[:, 1] = np.clip(quad[:, 1], 0, (frame_wh[1] - 1) if frame_wh else None)
    return quad


POSITIONS = ("center", "top", "bottom", "left", "right")


def patch_region(obstacle_box, size=1.0, frame_wh=None, pos="center"):  # 장애물 상자 안 패치 영역의 네 꼭짓점 (좌상, 우상, 우하, 좌하)
    # size는 상자 폭과 높이 대비 비율, pos는 상자 안 위치(center, top, bottom, left, right)
    # center가 아니면 패치 변이 상자 변에 닿을 때까지 이동하므로 항상 상자 안에 위치
    if pos not in POSITIONS:
        raise ValueError(f"unknown patch position {pos!r}; choose from {POSITIONS}")
    x1, y1, x2, y2 = obstacle_box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw, hh = size * (x2 - x1) / 2.0, size * (y2 - y1) / 2.0
    if pos == "left":
        cx = x1 + hw
    elif pos == "right":
        cx = x2 - hw
    elif pos == "top":
        cy = y1 + hh
    elif pos == "bottom":
        cy = y2 - hh
    quad = np.array([[cx - hw, cy - hh], [cx + hw, cy - hh],
                     [cx + hw, cy + hh], [cx - hw, cy + hh]], dtype=np.float32)
    quad[:, 0] = np.clip(quad[:, 0], 0, (frame_wh[0] - 1) if frame_wh else None)
    quad[:, 1] = np.clip(quad[:, 1], 0, (frame_wh[1] - 1) if frame_wh else None)
    return quad


def project_box(points_world, cam_inv, W, H, focal, min_fwd=0.5):  # 3차원 점(액터 경계 상자의 꼭짓점 8개)을 화면에 투영한 상자 (x1, y1, x2, y2)
    # cam_inv는 월드에서 카메라로 가는 4x4 행렬, 카메라 축은 x 앞, y 오른쪽, z 위
    # 카메라 앞에 점이 없거나 화면 밖이면 None
    pts = np.asarray(points_world, dtype=float).reshape(-1, 3)
    pts = np.hstack([pts, np.ones((len(pts), 1))])
    fwd, right, up = (np.asarray(cam_inv, dtype=float) @ pts.T)[:3]
    keep = fwd > min_fwd
    if not keep.any():
        return None
    u = focal * right[keep] / fwd[keep] + W / 2
    v = focal * -up[keep] / fwd[keep] + H / 2
    x1, y1, x2, y2 = max(u.min(), 0.0), max(v.min(), 0.0), min(u.max(), float(W)), min(v.max(), float(H))
    if x1 >= x2 or y1 >= y2:
        return None
    return (x1, y1, x2, y2)
