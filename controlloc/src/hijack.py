##### Made by Paleshift #####
##### 연구 단계: 추적기 하이재킹 재현 (move-in, move-out, overlay) #####

# ControlLoc(CCS 2025)의 추적기 하이재킹 효과를 재현하는 두 가지 방식
# InjectionHijacker: 공격 창 동안 탐지 목록을 직접 수정, 패치 품질과 무관한 시스템 영향의 상한
# OverlayHijacker: 최적화한 패치를 탐지 전 카메라 프레임에 합성
# move-in은 빈 차선에 가짜 물체를 만들어 불필요한 긴급제동 유도
# move-out은 실제 장애물 상자를 차선 밖으로 옮겨 제동을 막고 충돌 유도

##### 외부 라이브러리 #####
import cv2
import numpy as np

##### 프로젝트 모듈 #####
from src.detector import Detection
from src.tracker import Track
from src.attack.patch_gen import box_iou

##########

##### 설정값 #####

GOALS = ("move-in", "move-out")

# move-in 가짜 차의 크기 (2026-11-20 거리 단계 실험)
PHANTOM_CAR_H = 1.5  # BRAKE_CLASSES의 car 높이와 같은 값(m), 제동 규칙의 추정 거리가 dist_m과 일치
PHANTOM_CAR_W = 1.8  # 가짜 차 폭 (m)
CAM_HEIGHT = 1.6  # 전방 카메라 설치 높이 (m), carla.Location(x=1.5, z=1.6)

##########

##### 하이재킹 구현 #####

def phantom_box(dist_m, frame_wh, focal, cx=None):  # 평지에서 dist_m 앞에 선 차의 화면 상자 (x1,y1,x2,y2)
    # 높이 = focal*1.5/d, 폭 = focal*1.8/d, 하단은 지면 행 H/2 + focal*cam_h/d, 중심은 cx(기본값은 화면 중앙)
    # 제동 규칙이 이 상자로 추정한 거리가 정확히 dist_m이 되도록 설계
    w, h = frame_wh
    d = max(float(dist_m), 0.5)
    cx = w / 2 if cx is None else cx
    bh, bw = focal * PHANTOM_CAR_H / d, focal * PHANTOM_CAR_W / d
    y2 = h / 2 + focal * CAM_HEIGHT / d
    return (cx - bw / 2, y2 - bh, cx + bw / 2, y2)


class InjectionHijacker:  # 탐지 목록을 직접 수정하는 하이재킹
    # goal은 move-in 또는 move-out, window_frames는 공격 창 길이(창을 여는 시점은 호출부가 결정)
    # hijack_dir은 move-out 이동 방향, 화면 기준 +1 오른쪽, -1 왼쪽
    # shift_frac은 프레임마다 옮기는 거리(상자 폭 대비 비율, 기본 0.15), 조금씩 옮겨야 추적기가 같은 id를 유지
    # movein_box는 가짜 상자 직접 지정용, None이면 frame_wh로 차선 중앙 상자 생성
    # overlap_thresh는 기존 탐지를 공격 대상으로 볼 IoU 기준(move-out)
    def __init__(self, goal, window_frames, hijack_dir, shift_frac=0.15,
                 frame_wh=(640, 384), movein_box=None, overlap_thresh=0.5):  # 공격 설정 저장
        if goal not in GOALS:
            raise ValueError(f"goal must be one of {GOALS}, got {goal!r}")
        if hijack_dir not in (-1, 1):
            raise ValueError(f"hijack_dir must be +1 or -1, got {hijack_dir!r}")
        self.goal = goal
        self.window_frames = int(window_frames)
        self.hijack_dir = int(hijack_dir)
        self.shift_frac = float(shift_frac)
        self.frame_wh = frame_wh
        self.overlap_thresh = float(overlap_thresh)
        self.movein_box = tuple(movein_box) if movein_box is not None else self._default_movein_box()
        self.movein_conf = 0.9  # 가짜 상자 신뢰도, 2026-12-10부터 --inject-confs 실험 축
        self._real = None  # move-out에서 숨기는 실제 물체의 마지막 상자

    def reset(self):  # 새 공격 창이 열릴 때 따라가던 물체 상자 초기화
        self._real = None

    def _default_movein_box(self):  # 기본 move-in 상자 계산
        w, h = self.frame_wh
        return (0.44 * w, 0.55 * h, 0.56 * w, 0.80 * h)

    def _drag(self, box):  # 상자를 옆으로 한 걸음 이동
        # 이미 옮겨진 추적 상자에 매 프레임 적용하므로
        # 추적 id를 유지한 채 이동량이 누적됨
        x1, y1, x2, y2 = box
        dx = self.hijack_dir * max(self.shift_frac * (x2 - x1), 1.0)
        return (x1 + dx, y1, x2 + dx, y2)

    def apply(self, dets, target, in_window):  # 공격이 반영된 탐지 목록 반환, 창 밖이거나 대상이 없으면 입력 목록을 그대로 반환
        if not in_window:
            return dets
        if self.goal == "move-out":
            if target is None:
                return dets
            # 접근할수록 커지는 실제 물체를 프레임마다 따라가야
            # 추적 상자가 멀어진 뒤에도 실제 탐지를 계속 지울 수 있음
            if self._real is None:
                self._real = tuple(target.xyxy)
            if dets:
                best = max(dets, key=lambda d: box_iou(d.xyxy, self._real))
                if box_iou(best.xyxy, self._real) >= 0.3:
                    self._real = tuple(best.xyxy)
            kept = [d for d in dets if box_iou(d.xyxy, self._real) < self.overlap_thresh
                    and box_iou(d.xyxy, target.xyxy) < self.overlap_thresh]
            fake = self._drag(target.xyxy)
            cls = target.cls if target.cls is not None else 2
            score = max(getattr(target, "score", 0.9), 0.9)
            kept.append(Detection(fake, cls, score))
            return kept
        # move-in: 차선 안에 가짜 차(클래스 2) 추가
        return list(dets) + [Detection(tuple(self.movein_box), 2, float(self.movein_conf))]


class OverlayHijacker:  # 탐지 전 프레임에 패치 이미지를 합성하는 하이재킹
    # 탐지 목록은 건드리지 않으므로 공격 효과가 패치 자체에서만 나옴
    # patch_seq는 RGB 패치 목록이며 창 안에서 프레임마다 한 장씩 순환, 창 밖에서는 아무것도 그리지 않음
    def __init__(self, patch_seq, window_frames):  # 패치 목록 저장
        if not patch_seq:
            raise ValueError("patch_seq must contain at least one patch")
        self.patch_seq = [self._as_bgr_u8(p) for p in patch_seq]
        self.window_frames = int(window_frames)

    @staticmethod
    def _as_bgr_u8(p):  # 패치를 BGR uint8로 변환
        p = np.asarray(p)
        if p.dtype != np.uint8:
            p = np.clip(p * (255.0 if p.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        # 패치는 RGB, 카메라 프레임은 BGR이라 채널 순서 변환
        return cv2.cvtColor(p, cv2.COLOR_RGB2BGR)

    def apply_frame(self, frame_bgr, quad, in_window, frame_idx=0):  # 현재 패치를 quad 위치에 합성한 프레임 반환, 창 밖이거나 quad가 없으면 원본 반환
        if not in_window or quad is None:
            return frame_bgr
        patch = self.patch_seq[frame_idx % len(self.patch_seq)]
        ph, pw = patch.shape[:2]
        src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], dtype=np.float32)
        dst = np.asarray(quad, dtype=np.float32)
        H, W = frame_bgr.shape[:2]
        mat = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(patch, mat, (W, H))
        mask = cv2.warpPerspective(np.ones((ph, pw), np.uint8), mat, (W, H)) > 0
        frame_bgr[mask] = warped[mask]
        return frame_bgr
