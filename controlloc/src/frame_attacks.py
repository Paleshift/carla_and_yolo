##### Made by Paleshift #####
##### 연구 단계: 화면 공격 (glare, gamma, freeze) #####

# BGR 프레임 한 장을 입력받아 조작하는 순수 모듈, CARLA와 torch에 의존하지 않음
# 재현성을 위해 numpy.random.Generator를 외부에서 주입
# 공통 골격 FrameAttack을 상속해 공격을 추가

##### 기본 라이브러리 #####
from __future__ import annotations

import math
from collections import deque

##### 외부 라이브러리 #####
import cv2
import numpy as np

##########

##### 설정값 #####

# glare 빛 색상의 BGR 채널 가중치 (2026-11-22 실험 축)
GLARE_COLORS = {"white": (1.0, 1.0, 1.0),  # 태양광, 밝은 흰 빛
                "yellow": (0.35, 0.85, 1.0),  # 전조등에 가까운 따뜻한 빛
                "red": (0.15, 0.15, 1.0),  # 붉은 레이저
                "green": (0.2, 1.0, 0.2)}  # 녹색 레이저

##########

##### 화면 공격 구현 #####

def make_frame_label(frame, t, in_window, obstacle_bbox, attack_label):  # labels.jsonl 한 줄의 기본 기록 생성
    # attack_label은 FrameAttack.apply가 돌려준 값(정상 프레임은 None), obstacle_bbox는 화면에 투영된 장애물 상자
    if attack_label is not None:
        attack_type = attack_label.get("attack_type")
        intensity = attack_label.get("intensity", 0.0)
        glare_bbox = attack_label.get("glare_bbox")
    else:
        attack_type, intensity, glare_bbox = None, 0.0, None
    return {
        "frame": int(frame),
        "t": float(t),
        "corrupted": int(attack_label is not None),
        "attack_type": attack_type,
        "intensity": float(intensity),
        "glare_bbox": glare_bbox,
        "obstacle_visible": int(obstacle_bbox is not None),
        "obstacle_bbox": obstacle_bbox,
        "in_window": int(in_window),
    }


class FrameAttack:  # 프레임 단위 카메라 공격의 공통 인터페이스
    name: str = "none"
    needs_target: bool = False  # True면 apply()에 조준할 상자 필요

    def apply(self, bgr, *, target_box=None, frame_idx=0, rng=None):  # (조작된 프레임, 라벨) 반환, 입력 bgr은 수정하지 않음
        # 조작하지 않기로 한 프레임은 입력 객체를 그대로 반환할 수 있음
        # 라벨은 이번 프레임에 한 조작 정보, 조작하지 않았으면 None
        raise NotImplementedError


class GlareAttack(FrameAttack):  # 장애물에 겨눈 원형 포화 빛과 번짐
    # 레이저나 태양 반사를 모사, 중심부가 흰색으로 포화되도록 빛을 더하는 방식으로 합성
    name = "glare"
    needs_target = True

    def __init__(self, intensity=1.0, radius_frac=0.18,
                 bloom_sigma_frac=0.06, jitter=0.1, min_radius_px=None,
                 rel_radius=None, bloom_rel=0.5, color="white", offset_frac=0.0,
                 offset_angle=0.0):  # 빛 설정 저장
        # rel_radius는 상자 대각선 절반 대비 반지름 비율(1.0이면 상자 모서리를 지나는 원), 번짐은 bloom_rel * 반지름
        # rel_radius가 None이면 초기 방식 사용, 반지름 하한과 번짐이 화면 크기 기준
        self.intensity = float(intensity)
        self.radius_frac = float(radius_frac)
        self.bloom_sigma_frac = float(bloom_sigma_frac)
        self.jitter = float(jitter)
        self.min_radius_px = min_radius_px
        self.rel_radius = None if rel_radius is None else float(rel_radius)
        self.bloom_rel = float(bloom_rel)
        if color not in GLARE_COLORS:
            raise ValueError(f"glare color must be one of {sorted(GLARE_COLORS)}, got {color!r}")
        self.color = color
        # 의도적 조준 오차, 무작위 떨림에 더해 중심을
        # offset_angle(라디안) 방향으로 상자 크기의 offset_frac배만큼 이동
        self.offset_frac = float(offset_frac)
        self.offset_angle = float(offset_angle)
        self.last_mask = None  # 마지막 apply()의 빛 마스크 (glare_box_metrics에서 사용)

    def apply(self, bgr, *, target_box=None, frame_idx=0, rng=None):  # 장애물 위에 빛을 합성한 프레임과 라벨 반환
        if rng is None:
            rng = np.random.default_rng()
        h, w = bgr.shape[:2]
        min_wh = min(w, h)

        # 상자 기준 중심과 크기 (상자가 없으면 화면 중앙)
        if target_box is not None:
            x1, y1, x2, y2 = (float(v) for v in target_box)
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            box_diag = float(np.hypot(x2 - x1, y2 - y1))
            box_size = max(abs(x2 - x1), abs(y2 - y1))
        else:
            cx, cy = w / 2.0, h / 2.0
            box_diag = 0.0
            box_size = min_wh

        # 의도적 조준 오차와 재현 가능한 무작위 떨림
        aim_dx = self.offset_frac * box_size * math.cos(self.offset_angle)
        aim_dy = self.offset_frac * box_size * math.sin(self.offset_angle)
        cx += aim_dx
        cy += aim_dy
        if self.jitter:
            jx = float(rng.uniform(-1.0, 1.0)) * self.jitter * box_size
            jy = float(rng.uniform(-1.0, 1.0)) * self.jitter * box_size
            cx += jx
            cy += jy
            aim_dx += jx
            aim_dy += jy

        # 반지름 계산
        if self.rel_radius is not None:
            # 장애물 크기에 비례하는 반지름, 고정 하한 없음
            r = max(self.rel_radius * 0.5 * box_diag, 1.0)
            sigma = self.bloom_rel * r
        else:
            # 초기 방식: 상자를 덮는 크기, 넓이 0인 상자에서도
            # 반지름이 양수가 되도록 하한 적용
            r = max(self.radius_frac * min_wh, 0.6 * box_diag, 1.0)
            if self.min_radius_px is not None:
                r = max(r, float(self.min_radius_px))
            sigma = self.bloom_sigma_frac * min_wh

        # 밝은 중심 마스크와 가우시안 번짐
        ys, xs = np.ogrid[0:h, 0:w]
        d2 = (xs - cx) ** 2 + (ys - cy) ** 2
        core = np.clip(1.0 - d2 / (r * r), 0.0, 1.0) ** 1.5
        if sigma > 0:
            bloom = cv2.GaussianBlur(core.astype(np.float32), ksize=(0, 0),
                                     sigmaX=sigma, sigmaY=sigma)
            mask = np.clip(core + bloom, 0.0, 1.0)
        else:
            mask = core

        # 빛을 더하고 흰색에서 자르기
        add = self.intensity * 255.0 * mask[..., None] * np.asarray(GLARE_COLORS[self.color], np.float32)
        out = np.clip(bgr.astype(np.float32) + add, 0.0, 255.0).astype(np.uint8)

        # 마스크 0.5 초과 영역의 경계 상자, 화면 안으로 자르기
        glare_bbox = self._bbox_of(mask, w, h, cx, cy)

        self.last_mask = mask
        label = {"attack_type": self.name,
                 "intensity": self.intensity,
                 "glare_bbox": glare_bbox,
                 # 프레임별 빛 설정값 (2026-11-21 실험 기록)
                 "glare": {"center": [round(cx, 1), round(cy, 1)],
                           "aim_error_px": [round(aim_dx, 1), round(aim_dy, 1)],
                           "radius_px": round(float(r), 1), "bloom_sigma_px": round(float(sigma), 1),
                           "rel_radius": self.rel_radius, "intensity": self.intensity,
                           "bloom_rel": self.bloom_rel if self.rel_radius is not None else None,
                           "color": self.color, "offset_frac": self.offset_frac,
                           "offset_angle_deg": round(math.degrees(self.offset_angle), 1)}}
        return out, label

    @staticmethod
    def _bbox_of(mask, w, h, cx, cy):  # 마스크의 밝은 영역 경계 상자
        ys, xs = np.where(mask > 0.5)
        if xs.size == 0:
            # 마스크가 충분히 밝지 않은 경우(아주 작은 반지름) 중심 1픽셀 상자
            px = int(np.clip(round(cx), 0, w - 1))
            py = int(np.clip(round(cy), 0, h - 1))
            return [px, py, px + 1, py + 1]
        x1 = int(np.clip(xs.min(), 0, w))
        y1 = int(np.clip(ys.min(), 0, h))
        x2 = int(np.clip(xs.max() + 1, 0, w))
        y2 = int(np.clip(ys.max() + 1, 0, h))
        return [x1, y1, x2, y2]


def glare_box_metrics(before, after, mask, box, sat=250):  # 빛이 장애물 상자에 실제로 미친 정도 계산
    # before와 after는 공격 전후 프레임, mask는 빛 마스크, box는 장애물 상자(None이면 None 반환)
    # coverage는 마스크 0.5 초과 비율, sat은 전 채널이 포화된 픽셀 비율, mean은 상자 평균 밝기
    if box is None:
        return None
    h, w = before.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    b, a = before[y1:y2, x1:x2], after[y1:y2, x1:x2]
    out = {"coverage": None if mask is None else round(float((mask[y1:y2, x1:x2] > 0.5).mean()), 4),
           "sat_before": round(float((b.min(axis=2) >= sat).mean()), 4),
           "sat_after": round(float((a.min(axis=2) >= sat).mean()), 4),
           "mean_before": round(float(b.mean()), 1),
           "mean_after": round(float(a.mean()), 1)}
    return out


class GammaAttack(FrameAttack):  # 화면 전체 감마 곡선, 대비 압축, 채널별 이득
    # 감마만으로는 탐지가 거의 줄지 않아 회색 기준점(pedestal) 쪽으로 대비를 함께 압축
    # curve = (bgr
    # 255) ** gamma
    # comp = pedestal + contrast * (curve - pedestal)
    # out = clip(comp * gain * 255, 0, 255)
    # gamma가 1보다 크면 중간 밝기가 어두워지고, contrast가 1보다 작으면 명암 폭이 좁아짐
    # 무작위 요소가 없고 target_box를 쓰지 않음
    name = "gamma"
    needs_target = False

    def __init__(self, gamma=2.2, gain=(1.0, 1.0, 1.0), contrast=1.0, pedestal=0.5):  # 감마 설정 저장
        if gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
        if contrast <= 0:
            raise ValueError(f"contrast must be > 0, got {contrast}")
        self.gamma = float(gamma)
        self.gain = tuple(float(g) for g in gain)
        self.contrast = float(contrast)
        self.pedestal = float(pedestal)

    def apply(self, bgr, *, target_box=None, frame_idx=0, rng=None):  # 감마를 적용한 프레임과 라벨 반환
        norm = bgr.astype(np.float32) / 255.0
        curve = norm ** self.gamma
        comp = self.pedestal + self.contrast * (curve - self.pedestal)
        gain = np.asarray(self.gain, dtype=np.float32).reshape(1, 1, 3)
        out = np.clip(comp * gain * 255.0, 0.0, 255.0).astype(np.uint8)
        label = {"attack_type": self.name,
                 "intensity": self.gamma,
                 "glare_bbox": None}
        return out, label


class FreezeAttack(FrameAttack):  # 화면 멈춤과 지연 공격, 두 가지 모드
    # hold: 창 직전의 마지막 정상 프레임 한 장을 창 내내 반복
    # delay: 항상 delay프레임 전 화면을 보여 주는 일정 지연 재생
    # 매 정상 프레임마다 observe(bgr, meta)로 최근 화면을 쌓고, 보여 준 프레임의 meta를 함께 돌려받아 효과를 측정
    # 과거 화면 속 장애물은 더 작고 멀어 보여 추정 거리가 정지거리보다 길게 유지되고, 그사이 실제 간격이 줄어듦
    name = "freeze"
    needs_target = False
    MODES = ("hold", "delay")

    def __init__(self, mode="hold", delay=5, buffer=128):  # 모드와 지연 길이 저장
        if mode not in self.MODES:
            raise ValueError(f"freeze mode must be one of {self.MODES}, got {mode!r}")
        self.mode = mode
        self.delay = int(delay)
        self._buf = deque(maxlen=int(buffer))  # 지난 정상 프레임의 (bgr, meta)
        self._snapshot = None

    def observe(self, bgr, meta=None):  # 정상 프레임을 버퍼에 추가
        self._buf.append((bgr, meta or {}))

    def apply(self, bgr, *, target_box=None, frame_idx=0, rng=None):  # 과거 프레임과 라벨 반환
        if not self._buf:  # 쌓인 프레임이 없으면 그대로 통과
            self.observe(bgr)
        if self.mode == "hold":
            if frame_idx == 0 or self._snapshot is None:
                # 이번 프레임 직전의 마지막 정상 프레임 (현재 프레임은 buf[-1])
                self._snapshot = self._buf[-2] if len(self._buf) >= 2 else self._buf[-1]
            shown, meta = self._snapshot
            stale = frame_idx + 1 if len(self._buf) >= 2 else frame_idx
        else:
            k = min(self.delay, len(self._buf) - 1)
            shown, meta = self._buf[-1 - k]
            stale = k
        label = {"attack_type": self.name,
                 "intensity": float(stale),  # 화면이 뒤처진 프레임 수
                 "glare_bbox": None,
                 "freeze": {"mode": self.mode, "stale_frames": int(stale),
                            "delay": self.delay if self.mode == "delay" else None,
                            "shown_meta": meta}}
        return shown.copy(), label
