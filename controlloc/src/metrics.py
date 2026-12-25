##### Made by Paleshift #####
##### 연구 단계: 공격 판정 #####

# 공격 대상 선택과 성공 판정에 쓰는 순수 파이썬 함수

##### 기본 라이브러리 #####
from dataclasses import asdict, dataclass
from typing import Callable, List, Optional, Union

##### 프로젝트 모듈 #####
from src.tracker import Track

##########

##### 설정값 #####

CorridorFn = Callable[[float, float, float], Union[bool, float]]

##########

##### 공격 판정과 집계 #####

def select_target(tracks: List[Track], corridor: Optional[CorridorFn], frame_w: int) -> Optional[Track]:  # 차선 안에서 가장 가까운(상자 하단이 가장 낮은) 추적 물체 선택, 없으면 None
    # corridor가 None이면 상자 중심 x가 화면 폭의 0.35~0.65일 때 차선 안으로 판정
    # corridor가 함수면 corridor(x1, x2, y_bottom)의 겹침 비율이나 참거짓으로 판정
    best = None
    for t in tracks:
        x1, _, x2, y2 = t.xyxy
        if corridor is None:
            cx = 0.5 * (x1 + x2)
            ok = 0.35 * frame_w <= cx <= 0.65 * frame_w
        else:
            ok = bool(corridor(x1, x2, y2))
        if ok and (best is None or y2 > best.xyxy[3]):
            best = t
    return best


def attack_asr(target_id: int, tracks_after: List[Track]) -> bool:  # 공격 후 추적 목록에 target_id가 없으면 True
    # 논문의 성공 정의(대상 탐지가 기존 추적과 더는 연결되지 않음)를 따르며 위치 이동은 검사하지 않음
    return all(t.id != target_id for t in tracks_after)


@dataclass
class TrialResult:  # 시도 하나의 결과
    asr: bool = False
    unnecessary_estop: bool = False
    hijack_collision: bool = False
    target_id: int = -1
    frames_to_effect: Optional[int] = None

    def to_dict(self) -> dict:  # 딕셔너리로 변환
        return asdict(self)
