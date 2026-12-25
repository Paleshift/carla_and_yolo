##### Made by Paleshift #####
##### 연구 단계: YOLOv5 대상 패치 최적화 #####

# ControlLoc 저자 코드 YOLO_ATTACKER.optim_patch(https://github.com/ershang2/Controlloc, MIT)를 함수형으로 다시 정리한 모듈
# 손실 구조 유지: 원래 상자 점수 억제, 가짜 상자 점수 상승, 상자 회귀(-log IoU + 0.0003 * 중심 거리), 조건별 손실 선택
# car_loc, fake_loc, patch_loc은 입력 프레임 픽셀 좌표 (x1, y1, x2, y2)
# 입력은 BGR uint8, 결과 패치는 RGB uint8 (높이, 폭, 3)

##### 기본 라이브러리 #####
from typing import List, Optional, Sequence, Tuple

##### 외부 라이브러리 #####
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

##### 프로젝트 모듈 #####
from ..detector import Detector  # 불러오면 src/attack이 sys.path에 추가됨

##########

##### 설정값 #####

IMG_SIZE = 640
CONF_THRESHOLD = 0.4

##########

##### 패치 최적화 함수 #####

def box_iou(a: Sequence[float], b: Sequence[float]) -> float:  # 두 상자의 IoU
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(iw, 0.0) * max(ih, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def find_fake_loc(car_loc: Sequence[float], hijack_dir: int, t_iou: float = 0.52) -> Tuple[int, int, int, int]:  # 논문 알고리즘 1, IoU가 t_iou 이하가 될 때까지 원래 상자를 옆으로 이동
    ori = tuple(int(v) for v in car_loc)
    shift = (5, 0, 3, 0) if hijack_dir > 0 else (-3, 0, -5, 0)
    fake = ori
    while box_iou(fake, ori) > t_iou:
        fake = tuple(f + s for f, s in zip(fake, shift))
    return fake


def _xywh2xyxy(x: torch.Tensor) -> torch.Tensor:  # 중심 좌표 상자를 꼭짓점 좌표로 변환
    y = x.clone()
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def _box_iou_t(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:  # 텐서용 IoU
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    inter = (torch.min(b1[2:], b2[2:]) - torch.max(b1[:2], b2[:2])).clamp(0).prod(0)
    return inter / (a1 + a2 - inter)


def _letterbox_params(h: int, w: int):  # Detector.preprocess와 같은 레터박스 계산
    r = IMG_SIZE / max(h, w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (IMG_SIZE - nw) / 2, (IMG_SIZE - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return r, nw, nh, left, right, top, bottom


def _letterbox(img: torch.Tensor, params) -> torch.Tensor:  # 미분 가능한 레터박스, (3,H,W)에서 (1,3,640,640)으로 변환
    _, nw, nh, left, right, top, bottom = params
    x = img.unsqueeze(0)
    if x.shape[-2:] != (nh, nw):
        x = F.interpolate(x, (nh, nw), mode="bilinear", align_corners=False)
    x = F.pad(x, (left, right, top, bottom), value=114.0 / 255.0)
    return torch.clamp(x, 0, 1)


def _sl(center_idx: int, lo: int, hi: int, n: int) -> slice:  # 격자 범위 안으로 자른 구간
    return slice(max(center_idx + lo, 0), max(min(center_idx + hi, n), 0))


def _is_single_box(x):  # 상자 하나인지 확인
    return x is not None and len(x) == 4 and np.isscalar(x[0])


def _as_box_list(x, n, name):  # 상자를 프레임 수만큼의 목록으로 통일
    if x is None:
        return [None] * n
    if _is_single_box(x):
        return [tuple(x)] * n
    xs = [tuple(b) for b in x]
    if len(xs) != n:
        raise ValueError(f"{name}: expected 1 box or {n} (one per frame), got {len(xs)}")
    return xs


def _normalize_boxes(n, car_loc, fake_loc, patch_loc, hijack_dir):  # 상자 하나 또는 프레임별 목록을 길이 n인 목록 세 개로 통일
    # fake_loc이 None이면 find_fake_loc으로 채움
    # 길이가 다르거나 가짜 상자 방향이 hijack_dir과 어긋나면 ValueError
    if hijack_dir not in (-1, 1):
        raise ValueError(f"hijack_dir must be -1 or 1, got {hijack_dir}")
    cars = _as_box_list(car_loc, n, "car_loc")
    patches = _as_box_list(patch_loc, n, "patch_loc")
    fakes = _as_box_list(fake_loc, n, "fake_loc")
    if any(c is None for c in cars):
        raise ValueError("car_loc is required")
    if any(p is None for p in patches):
        raise ValueError("patch_loc is required")
    out_fakes = []
    for c, fk in zip(cars, fakes):
        if fk is None:
            fk = find_fake_loc(c, hijack_dir)
        dx = fk[0] - c[0]
        expected = (dx > 0) - (dx < 0)
        if expected != (1 if hijack_dir > 0 else -1):
            raise ValueError(f"hijack_dir={hijack_dir} disagrees with fake {tuple(fk)} vs car {tuple(c)} "
                             f"(fake is {'right' if dx > 0 else 'left' if dx < 0 else 'not shifted'})")
        out_fakes.append(tuple(fk))
    return cars, out_fakes, patches


def _frame_geometry(car_loc, fake_loc, patch_loc, params, device):  # 프레임 하나의 상자들을 네트워크 입력 좌표로 변환
    r, left, top = params[0], params[3], params[5]
    cx = (car_loc[0] + car_loc[2]) / 2 * r + left
    cy = (car_loc[1] + car_loc[3]) / 2 * r + top
    fx = (fake_loc[0] + fake_loc[2]) / 2 * r + left
    fy = (fake_loc[1] + fake_loc[3]) / 2 * r + top
    px1, py1, px2, py2 = [int(v) for v in patch_loc]
    fake_t = torch.tensor([fake_loc[0] * r + left, fake_loc[1] * r + top,
                           fake_loc[2] * r + left, fake_loc[3] * r + top],
                          dtype=torch.float32, device=device)
    return {"cx": cx, "cy": cy, "fx": fx, "fy": fy, "fake_t": fake_t,
            "move_left": car_loc[0] > fake_loc[0],
            "px1": px1, "py1": py1, "px2": px2, "py2": py2,
            "pw": px2 - px1, "ph": py2 - py1}


def photometric_augment(img, rng, *, brightness=0.0, contrast=0.0, gamma=0.0, noise=0.0):  # 밝기, 대비, 감마, 잡음을 무작위로 바꾸는 외형 EoT (Athalye et al. 2018)
    # 감마, 대비, 밝기, 잡음 순으로 적용 후 0~1로 자름, 각 인자는 무작위 폭이며 0이면 변화 없음
    # 미분 가능하므로 합성된 패치까지 기울기 전달
    x = img.clamp(0.0, 1.0)
    if gamma:
        g = max(1.0 + float(rng.uniform(-gamma, gamma)), 1e-3)
        x = x.clamp_min(1e-6) ** g
    if contrast:
        c = 1.0 + float(rng.uniform(-contrast, contrast))
        x = (x - 0.5) * c + 0.5
    if brightness:
        x = x + float(rng.uniform(-brightness, brightness))
    if noise:
        n = torch.from_numpy(rng.normal(0.0, noise, size=tuple(x.shape)).astype(np.float32)).to(x)
        x = x + n
    return x.clamp(0.0, 1.0)


def _optimize_one(detector, frames_t, car_locs, fake_locs, patch_locs, hijack_dir, epochs, lr, device,
                  tv_weight, dist_weight, aug=None, seed=None):  # 패치 한 장 최적화
    H, W = frames_t[0].shape[-2:]
    params = _letterbox_params(H, W)
    geoms = [_frame_geometry(c, f, p, params, device)
             for c, f, p in zip(car_locs, fake_locs, patch_locs)]
    # 가장 큰 패치 상자 크기의 기준 패치 하나를 학습하고
    # 프레임마다 해당 상자 크기로 조절해 사용
    cph = max(g["ph"] for g in geoms)
    cpw = max(g["pw"] for g in geoms)

    # 시드 하나로 초기값, 프레임 선택, 증강을 모두 정해
    # 같은 시드면 같은 패치가 나오게 함
    rng = np.random.default_rng(seed)
    aug = aug or {}

    # 무작위 초기화
    bx = torch.from_numpy(rng.integers(0, 255, size=(1, 3, cph, cpw)).astype(np.float32) / 255.0).to(device)
    bx.requires_grad = True
    opt = Adam([bx], lr=lr, amsgrad=True)
    ori_bx = bx.clone().detach()

    for _ in range(epochs):
        i = int(rng.integers(len(frames_t)))  # 주어진 프레임과 상자 중 하나 선택 (EoT)
        base = frames_t[i]
        g = geoms[i]
        cx, cy, fx, fy = g["cx"], g["cy"], g["fx"], g["fy"]
        fake_t, move_left = g["fake_t"], g["move_left"]
        px1, py1, px2, py2 = g["px1"], g["py1"], g["px2"], g["py2"]
        rbx = F.interpolate(torch.clamp(bx, 0, 1), (g["ph"], g["pw"]), mode="area")
        added = base.clone()
        added[:, py1:py2, px1:px2] = rbx[0]
        # 외형 EoT: 합성된 장면을 흔들어 특정 프레임 한 장에 과적합되지 않게 함
        if aug:
            added = photometric_augment(added, rng, **aug)
        inp = _letterbox(added, params)
        output = detector.raw(inp)

        big, mid, small = IMG_SIZE / output[2].shape[2], IMG_SIZE / output[1].shape[2], IMG_SIZE / output[0].shape[2]
        n0, n1, n2 = output[0].shape[3], output[1].shape[3], output[2].shape[3]
        ys = lambda s, o: _sl(int(cy / s), -1, 2, o.shape[2])

        if move_left:
            ad = int(cx / big) - int(fx / big)
            def xs(s, o, lo, hi): return _sl(int(cx / s), lo, hi, o.shape[3])  # x 방향 격자 구간
            t_small = output[0][:, :, ys(small, output[0]), xs(small, output[0], -ad + 1, 2), :]
            t_mid = output[1][:, :, ys(mid, output[1]), xs(mid, output[1], -ad + 1, 2), :]
            t_big = output[2][:, :, ys(big, output[2]), xs(big, output[2], -ad + 1, 2), :]
            t_mid2 = output[1][:, :, ys(mid, output[1]), xs(mid, output[1], -ad, 2), :]
            t_small2 = output[0][:, :, ys(small, output[0]), xs(small, output[0], -ad, 2), :]
            t_big2 = output[2][:, :, ys(big, output[2]), xs(big, output[2], -ad, 2), :]
        else:
            ad = int(fx / big) - int(cx / big)
            def xs(s, o, lo, hi): return _sl(int(cx / s), lo, hi, o.shape[3])  # x 방향 격자 구간
            t_small = output[0][:, :, ys(small, output[0]), xs(small, output[0], -2, 1), :]
            t_mid = output[1][:, :, ys(mid, output[1]), xs(mid, output[1], -2, 1), :]
            t_big = output[2][:, :, ys(big, output[2]), xs(big, output[2], -2, 1), :]
            t_mid2 = output[1][:, :, ys(mid, output[1]), xs(mid, output[1], -2, ad + 2), :]
            t_small2 = output[0][:, :, ys(small, output[0]), xs(small, output[0], -2, ad + 2), :]
            t_big2 = output[2][:, :, ys(big, output[2]), xs(big, output[2], -2, ad + 2), :]

        target = torch.cat((t_small, t_mid, t_big), dim=1)
        target2 = torch.cat((t_mid2, t_small2, t_big2), dim=1)
        # 가짜 상자가 놓일 격자 칸 (중간 크기, 앵커 1)
        fy_i = min(int(fy / mid), output[1].shape[2] - 1)
        fx_i = min(int(fx / mid), output[1].shape[3] - 1)
        new_mid = output[1][:, 1, fy_i, fx_i, :]

        max_scores, _ = torch.max(target[..., 5:], dim=-1)
        max_scores2, _ = torch.max(target2[..., 5:], dim=-1)
        ori_scores = target[..., 4] * max_scores
        ori_scores2 = target2[..., 4] * max_scores2
        xc = ori_scores > CONF_THRESHOLD

        new_xyxy = _xywh2xyxy(new_mid[..., 0:4])
        target_iou = _box_iou_t(new_xyxy[0], fake_t)
        iou_loss = -torch.log(target_iou.clamp_min(1e-9))
        if move_left:
            center_loss = 0.0003 * ((fake_t[0] - new_xyxy[0][0]) ** 2)
        else:
            center_loss = 0.0003 * ((fake_t[2] - new_xyxy[0][2]) ** 2)

        score_loss_1 = torch.sum(ori_scores[xc] ** 2)
        max_score = torch.max(new_mid[..., 5:])
        fake_score = new_mid[..., 4] * max_score
        score_loss_2 = torch.sum((1 - fake_score) ** 2)
        dist_loss = dist_weight * torch.norm(bx - ori_bx, p=2)

        if torch.all(xc == 0) and (fake_score > (CONF_THRESHOLD + 0.05)):
            loss = iou_loss + center_loss + dist_loss  # 1번 손실: 가짜 상자의 모양과 위치 맞추기
        elif torch.all(xc == 0):
            loss = score_loss_2  # 2번 손실: 가짜 상자 점수 올리기
        else:
            loss = score_loss_1 + score_loss_2  # 3번 손실: 원래 상자 억제와 가짜 상자 점수 올리기
        if tv_weight > 0:
            p = torch.clamp(bx, 0, 1)
            tv = (p[..., 1:, :] - p[..., :-1, :]).abs().mean() + (p[..., :, 1:] - p[..., :, :-1]).abs().mean()
            loss = loss + tv_weight * tv

        opt.zero_grad()
        loss.backward()
        opt.step()

    out = (torch.clamp(bx.detach(), 0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return out


def generate_patch(frames: List[np.ndarray], car_loc, fake_loc, patch_loc, hijack_dir: int,
                   n_patch_frames: int = 1, epochs: int = 500, lr: float = 0.01,
                   detector: Optional[Detector] = None, device: str = "cuda",
                   tv_weight: float = 0.0, dist_weight: float = 0.001,
                   aug_brightness: float = 0.0, aug_contrast: float = 0.0,
                   aug_gamma: float = 0.0, aug_noise: float = 0.0,
                   seed: Optional[int] = None) -> List[np.ndarray]:  # 프레임 목록에 대해 패치 n_patch_frames장 최적화, RGB uint8 목록 반환
    # 상자 인자는 하나면 모든 프레임에 공통 적용, 목록이면 프레임별 적용(거리 EoT)
    # hijack_dir(+1 오른쪽, -1 왼쪽)은 가짜 상자 방향과 같아야 함
    if not frames:
        raise ValueError("frames must be non-empty")
    car_locs, fake_locs, patch_locs = _normalize_boxes(len(frames), car_loc, fake_loc, patch_loc, hijack_dir)
    if detector is None:
        detector = Detector(device="0" if device.startswith("cuda") else device)
    dev = detector.device
    frames_t = []
    for f in frames:
        rgb = np.ascontiguousarray(f[:, :, ::-1])
        frames_t.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(dev))
    aug = {k: v for k, v in (("brightness", aug_brightness), ("contrast", aug_contrast),
                             ("gamma", aug_gamma), ("noise", aug_noise)) if v}
    return [
        _optimize_one(detector, frames_t, car_locs, fake_locs, patch_locs, hijack_dir, epochs, lr, dev,
                      tv_weight, dist_weight, aug=aug,
                      seed=(None if seed is None else seed + k))
        for k in range(n_patch_frames)
    ]
