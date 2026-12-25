##### Made by Paleshift #####
##### 연구 단계: YOLOv8 실시간 탐지 #####

# src/detector.py의 Detector와 같은 인터페이스를 가진 YOLOv8s 탐지기
# 2026-11-19 이후 모든 주행 실험은 이 탐지기를 사용, COCO 클래스 번호가 같아 추적기와 제동 규칙은 그대로 동작
# src/attack/patch_gen.py의 패치는 YOLOv5s 대상이므로 이 탐지기에는 전이 공격에 해당

##### 기본 라이브러리 #####
import os
from typing import List

##### 외부 라이브러리 #####
import numpy as np
import torch

##### 프로젝트 모듈 #####
from src.detector import Detection

##########

##### 설정값 #####

_DEFAULT_V8 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                           "carla_scripts", "yolov8s.pt")

##########

##### YOLOv8 탐지기 #####

class DetectorV8:  # YOLOv8s 탐지기
    # iou 0.7은 ultralytics 기본값, normal과 모든 공격이 같은 NMS를 쓰도록 2026-11-20에 0.45에서 변경
    def __init__(self, weights: str = _DEFAULT_V8, device: str = "0", conf: float = 0.3, iou: float = 0.7):  # 가중치 불러오기와 장치 선택
        from ultralytics import YOLO
        if not os.path.isfile(weights):
            raise FileNotFoundError(f"YOLOv8 weights not found at '{weights}'")
        if str(device).isdigit() and not torch.cuda.is_available():
            device = "cpu"
        self.device, self.conf, self.iou = device, conf, iou
        self.model = YOLO(weights)
        self.model(np.zeros((384, 640, 3), np.uint8), device=self.device, verbose=False)  # 첫 추론 지연을 없애는 예열

    @torch.no_grad()
    def detect(self, bgr: np.ndarray) -> List[Detection]:  # 프레임 한 장 탐지, Detection 목록 반환
        r = self.model(bgr, conf=self.conf, iou=self.iou, device=self.device, verbose=False)[0]
        return [Detection(tuple(float(v) for v in b), int(c), float(s))
                for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
