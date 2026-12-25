##### Made by Paleshift #####
##### 연구 단계: 다중 물체 추적 #####

# supervision 라이브러리의 ByteTrack을 감싼 추적기

##### 기본 라이브러리 #####
from typing import List, NamedTuple, Tuple

##### 외부 라이브러리 #####
import numpy as np
import supervision as sv

##### 프로젝트 모듈 #####
from src.detector import Detection

##########

##### ByteTrack 추적기 #####

class Track(NamedTuple):  # 추적 결과 하나 (id, 상자, 클래스, 점수, 놓친 프레임 수)
    id: int
    xyxy: Tuple[float, float, float, float]
    score: float
    cls: int
    time_since_update: int


class Tracker:  # ByteTrack 래퍼
    def __init__(self, track_thresh=0.4, match_thresh=0.8, track_buffer=30, backend="bytetrack"):  # 추적 문턱값 설정과 추적기 생성
        if backend != "bytetrack":
            raise ValueError(f"unsupported backend: {backend}")
        self.backend = backend
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        self._bt = self._make()

    def _make(self):  # ByteTrack 인스턴스 생성
        return sv.ByteTrack(
            track_activation_threshold=self.track_thresh,
            lost_track_buffer=self.track_buffer,
            minimum_matching_threshold=self.match_thresh,
            frame_rate=30,
            minimum_consecutive_frames=1,
        )

    def reset(self):  # 추적 상태 초기화
        self._bt = self._make()

    def update(self, dets: List[Detection], frame_bgr: np.ndarray = None) -> List[Track]:  # 탐지 목록으로 추적 갱신, frame_bgr은 인터페이스 통일용이며 사용하지 않음
        if dets:
            sd = sv.Detections(
                xyxy=np.array([d.xyxy for d in dets], dtype=np.float32).reshape(-1, 4),
                confidence=np.array([d.conf for d in dets], dtype=np.float32),
                class_id=np.array([d.cls for d in dets], dtype=int),
            )
        else:
            sd = sv.Detections.empty()
        out = self._bt.update_with_detections(sd)
        tracks = []
        for i in range(len(out)):
            tracks.append(Track(
                id=int(out.tracker_id[i]),
                xyxy=tuple(float(v) for v in out.xyxy[i]),
                score=float(out.confidence[i]),
                cls=int(out.class_id[i]),
                time_since_update=0,
            ))
        return tracks
