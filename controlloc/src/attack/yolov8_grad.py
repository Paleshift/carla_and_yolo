##### Made by Paleshift #####
##### 연구 단계: 미분 가능한 YOLOv8 #####

# 패치 최적화를 위해 입력 프레임까지 기울기를 전달하는 YOLOv8 추론
# 실시간 탐지기와 같은 가중치와 전처리를 쓰되 NMS 이전의 모든 예측을 사용
# 출력 (1, 84, N)을 원본 픽셀 좌표로 되돌려 장애물과 IoU 0.2 이상 겹치는 예측의 최대 클래스 신뢰도 반환

##### 기본 라이브러리 #####
import os
from typing import Sequence, Tuple

##### 외부 라이브러리 #####
import torch
import torch.nn.functional as F

##### 프로젝트 모듈 #####
from ..detector_v8 import _DEFAULT_V8  # 불러오면 src/attack이 sys.path에 추가됨

##########

##### 설정값 #####

# ultralytics 추론과 같은 설정: 640 크기, stride 32의 배수까지
# 회색 114로 중앙 정렬 여백
_IMGSZ = 640
_PAD_VALUE = 114.0 / 255.0
_IOU_MATCH = 0.2

##########

##### 미분 가능한 추론 #####

class V8Grad:  # DetectorV8과 가중치를 공유하는 미분 가능한 YOLOv8
    def __init__(self, weights: str = _DEFAULT_V8, device: str = "0"):  # 가중치 불러오기와 장치 선택
        from ultralytics import YOLO

        if not os.path.isfile(weights):
            raise FileNotFoundError(f"YOLOv8 weights not found at '{weights}'")
        if str(device).isdigit():
            # ultralytics는 "0" 같은 숫자를 GPU 번호로 받지만
            # torch는 "cuda:0" 형식 필요
            device = f"cuda:{device}" if torch.cuda.is_available() else "cpu"
        self.device = device
        self._yolo = YOLO(weights)
        self.model = self._yolo.model.to(device).eval()  # 내부 nn.Module
        self.stride = int(self.model.stride.max().item())

    def _letterbox(self, frame_t: torch.Tensor):  # ultralytics와 같은 크기 조절과 여백, (입력, 비율, 가로 여백, 세로 여백) 반환
        _, h0, w0 = frame_t.shape
        r = min(_IMGSZ / h0, _IMGSZ / w0)  # 기본 설정대로 확대 허용
        new_w, new_h = round(w0 * r), round(h0 * r)
        # 짧은 변을 stride의 배수까지 중앙 정렬로 채움
        dw = (_IMGSZ - new_w) % self.stride
        dh = (_IMGSZ - new_h) % self.stride
        dw, dh = dw / 2.0, dh / 2.0
        left, right = round(dw - 0.1), round(dw + 0.1)
        top, bottom = round(dh - 0.1), round(dh + 0.1)

        x = frame_t.unsqueeze(0)
        if (new_h, new_w) != (h0, w0):
            x = F.interpolate(x, size=(new_h, new_w), mode="bilinear",
                              align_corners=False)
        if any((left, right, top, bottom)):
            x = F.pad(x, (left, right, top, bottom), mode="constant",
                      value=_PAD_VALUE)
        return x, r, float(left), float(top)

    def obstacle_confidence(self, frame_t: torch.Tensor,
                            box: Sequence[float]) -> torch.Tensor:  # box와 겹치는 예측의 최대 클래스 신뢰도, 겹치는 예측이 없으면 0.0
        # frame_t는 0~1 범위 RGB (3,H,W), box는 원본 픽셀 좌표
        frame_t = frame_t.to(self.device)
        x, r, pad_w, pad_h = self._letterbox(frame_t)

        pred = self.model(x)[0]  # (1, 84, N), 기울기 유지
        p = pred[0]  # (84, N)
        xywh = p[:4]  # 레터박스 입력 픽셀 좌표
        cls_scores = p[4:]  # (80, N), 시그모이드 적용 완료
        cx, cy, w, h = xywh[0], xywh[1], xywh[2], xywh[3]

        # 중심 좌표를 꼭짓점으로 바꾸고 레터박스를 되돌려 원본 좌표로 변환
        x1 = (cx - w / 2 - pad_w) / r
        y1 = (cy - h / 2 - pad_h) / r
        x2 = (cx + w / 2 - pad_w) / r
        y2 = (cy + h / 2 - pad_h) / r

        bx1, by1, bx2, by2 = (float(v) for v in box)
        ix1 = torch.clamp(x1, min=bx1)
        iy1 = torch.clamp(y1, min=by1)
        ix2 = torch.clamp(x2, max=bx2)
        iy2 = torch.clamp(y2, max=by2)
        iw = (ix2 - ix1).clamp(min=0)
        ih = (iy2 - iy1).clamp(min=0)
        inter = iw * ih
        area_p = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        iou = inter / (area_p + area_b - inter + 1e-9)

        conf_per_anchor = cls_scores.max(dim=0).values  # 예측마다 가장 높은 클래스 점수
        overlap = iou >= _IOU_MATCH
        if not bool(overlap.any()):
            return torch.zeros((), dtype=pred.dtype, device=pred.device,
                               requires_grad=pred.requires_grad)
        # 겹치는 예측 중 최대 신뢰도 (기울기 전달)
        return conf_per_anchor[overlap].max()
