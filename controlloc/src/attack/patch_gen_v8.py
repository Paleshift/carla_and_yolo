##### Made by Paleshift #####
##### 연구 단계: YOLOv8 대상 패치 최적화 #####

# 장애물 상자 안에 합성했을 때 YOLOv8의 장애물 신뢰도가 낮아지도록 RGB 패치 한 장 최적화
# 여러 거리 프레임과 밝기 변화에 대한 EoT 적용, 난수 생성기 하나로 재현성 유지

##### 외부 라이브러리 #####
import cv2
import numpy as np
import torch
import torch.nn.functional as F

##### 프로젝트 모듈 #####
from src.projection import patch_region
from src.attack.patch_gen import photometric_augment
from src.attack.yolov8_grad import V8Grad

##########

##### 패치 최적화 함수 #####

def _rect(quad, W, H):  # 축에 나란한 사각형의 정수 좌표, 화면 안으로 자르기
    x0 = int(np.clip(round(float(quad[:, 0].min())), 0, W - 1))
    x1 = int(np.clip(round(float(quad[:, 0].max())), x0 + 1, W))
    y0 = int(np.clip(round(float(quad[:, 1].min())), 0, H - 1))
    y1 = int(np.clip(round(float(quad[:, 1].max())), y0 + 1, H))
    return x0, y0, x1, y1


def composite(frame_bgr, patch_rgb, quad):  # RGB 패치를 사각형 크기로 조절해 BGR 프레임에 합성
    H, W = frame_bgr.shape[:2]
    x0, y0, x1, y1 = _rect(np.asarray(quad), W, H)
    out = frame_bgr.copy()
    p = cv2.resize(patch_rgb, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    out[y0:y1, x0:x1] = cv2.cvtColor(p, cv2.COLOR_RGB2BGR)
    return out


def _tv(p):  # 인접 픽셀 차이(Total Variation)
    return ((p[:, 1:, :] - p[:, :-1, :]).abs().mean()
            + (p[:, :, 1:] - p[:, :, :-1]).abs().mean())


def generate_patch_v8(frames, boxes, *, size=0.7, pos="center", epochs=500, lr=0.01,
                      tv_weight=0.0, aug=None, seed=None, device="cuda"):  # 장애물 신뢰도를 낮추는 패치 한 장 최적화, RGB uint8 반환
    # pos는 최적화 중 상자 안 패치 위치이며 실험 엔진의 합성 위치와 동일 (2026-12-10)
    rng = np.random.default_rng(seed)
    aug = aug or {}
    g = V8Grad(device=device)
    dev = torch.device("cpu" if str(device) == "cpu" else
                       (f"cuda:{device}" if str(device).isdigit() else device))

    tensors, rects = [], []
    for fr, bx in zip(frames, boxes):
        H, W = fr.shape[:2]
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).contiguous().to(dev))
        rects.append(_rect(patch_region(bx, size, pos=pos), W, H))
    ph = max(r[3] - r[1] for r in rects)
    pw = max(r[2] - r[0] for r in rects)

    init = rng.uniform(0.0, 1.0, size=(3, ph, pw)).astype(np.float32)
    patch = torch.from_numpy(init).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([patch], lr=lr)

    for _ in range(epochs):
        i = int(rng.integers(len(tensors)))
        x0, y0, x1, y1 = rects[i]
        comp = tensors[i].clone()
        p = F.interpolate(patch.unsqueeze(0), size=(y1 - y0, x1 - x0),
                          mode="bilinear", align_corners=False)[0]
        comp[:, y0:y1, x0:x1] = p
        comp = photometric_augment(comp, rng, **aug)
        loss = g.obstacle_confidence(comp, boxes[i]) + tv_weight * _tv(patch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            patch.clamp_(0.0, 1.0)

    out = patch.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return np.round(out * 255.0).astype(np.uint8)
