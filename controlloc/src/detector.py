##### Made by Paleshift #####
##### 연구 단계: YOLOv5 탐지기 (패치 최적화용) #####

# 패치 생성(YOLOv5 대상)과 탐지가 함께 쓰는 YOLOv5s 탐지기
# ControlLoc 저자 코드에 포함된 local_yolos/yolov5를 그대로 불러옴

##### 기본 라이브러리 #####
import os
import sys
from typing import List, NamedTuple, Tuple

##### 외부 라이브러리 #####
import cv2
import numpy as np
import torch

##### 프로젝트 모듈 #####
_HERE = os.path.dirname(os.path.abspath(__file__))
_LOCAL_YOLOS_PARENT = os.path.join(_HERE, "attack")
if _LOCAL_YOLOS_PARENT not in sys.path:
    sys.path.insert(0, _LOCAL_YOLOS_PARENT)

from local_yolos.yolov5.models.experimental import attempt_load
from local_yolos.yolov5.utils.general import (
    non_max_suppression, scale_coords, xyxy2xywh,
)

##########

##### 설정값 #####

COCO_PERSON = 0
COCO_VEHICLE_CLASSES = {2, 5, 7}  # car, bus, truck

_DEFAULT_WEIGHTS = os.path.join(_LOCAL_YOLOS_PARENT, "local_yolos", "yolov5", "weights", "yolov5s.pt")
_IMG_SIZE = 640

##########

##### YOLOv5 탐지기 #####

class Detection(NamedTuple):  # 탐지 결과 하나 (상자, 클래스, 신뢰도)
    xyxy: Tuple[float, float, float, float]
    cls: int
    conf: float


class Detector:  # YOLOv5s 탐지기
    def __init__(self, weights: str = "yolov5s.pt", device: str = "0", conf: float = 0.4, iou: float = 0.45):  # 가중치 불러오기와 장치 선택
        if weights == "yolov5s.pt":
            weights = _DEFAULT_WEIGHTS
        if not os.path.isfile(weights):
            raise FileNotFoundError(
                f"YOLOv5 weights not found at '{weights}'. Fetch them with: "
                f"wget https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt -O {weights}"
            )
        if str(device).isdigit():
            device = f"cuda:{device}" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.conf, self.iou = conf, iou
        self.model = attempt_load(weights, self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._last_meta = None  # (원본 크기, 확대 비율과 여백)

    def preprocess(self, bgr: np.ndarray) -> torch.Tensor:  # 640x640 레터박스(여백 114), BGR에서 RGB로 변환, 0~1 실수, 크기 (1,3,640,640)
        h, w = bgr.shape[:2]
        r = _IMG_SIZE / max(h, w)
        nw, nh = int(round(w * r)), int(round(h * r))
        im = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
        dw, dh = (_IMG_SIZE - nw) / 2, (_IMG_SIZE - nh) / 2
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        im = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))
        self._last_meta = ((h, w), ((r, r), (left, top)))
        return torch.from_numpy(im).float().div(255.0).unsqueeze(0).to(self.device)

    def raw(self, img_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 3개 크기의 격자 출력 (B, 3, ny, nx, 85), 입력까지 기울기 전달
        return tuple(self.model(img_tensor)[0])

    @torch.no_grad()
    def detect(self, bgr: np.ndarray) -> List[Detection]:  # 프레임 한 장 탐지, Detection 목록 반환
        t = self.preprocess(bgr)
        shape0, ratio_pad = self._last_meta
        out = self.raw(t)
        pred = torch.cat([o.reshape(o.shape[0], -1, o.shape[-1]) for o in out], 1)
        det = non_max_suppression(pred, self.conf, self.iou)[0]
        if det is None or len(det) == 0:
            return []
        det[:, :4] = scale_coords(t.shape[2:], det[:, :4], shape0, ratio_pad).round()
        return [Detection(tuple(float(v) for v in d[:4]), int(d[5]), float(d[4])) for d in det.cpu().tolist()]
