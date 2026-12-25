##### Made by Paleshift #####
##### 연구 단계: IDS용 화면 통계 #####

# 화면 공격은 YOLO 출력을 바꾸지 않으면 탐지 라벨에 흔적이 남지 않으므로 탐지기가 실제로 본 프레임(공격 적용 후)의 통계를 기록
# 160x96으로 줄인 화면에서 계산해 프레임당 1 ms 미만, 이미지 자체는 저장하지 않음
# luma_mean, luma_std: 전체 밝기와 대비(0~255), 감마 흔적
# sat_frac, dark_frac: 250 이상, 5 이하 픽셀 비율, glare와 감마 흔적
# bgr_mean: 채널별 평균, 색 변화 흔적
# lap_mean: 라플라시안 절댓값 평균(선명도), 감마 대비 흔적
# lap_cell_max: 4x4 칸별 lap 평균의 최댓값, overlay의 국소 무늬 흔적
# diff_prev: 직전 프레임과의 평균 밝기 차이(첫 프레임은 None), 멈춤이면 0, 지연 시작이면 급증

##### 외부 라이브러리 #####
import cv2
import numpy as np

##########

##### 설정값 #####

SMALL_WH = (160, 96)
GRID = 4

##########

##### 화면 통계 계산 #####

class ImageStats:  # 직전 프레임을 기억하는 화면 통계 계산기
    def __init__(self):  # 상태 초기화
        self._prev = None

    def reset(self):  # 직전 프레임 기억 삭제
        self._prev = None

    def __call__(self, bgr):  # 프레임 한 장의 통계 계산
        small = cv2.resize(bgr, SMALL_WH, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        g = gray.astype(np.float32)
        lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
        h, w = lap.shape
        cells = lap[: h - h % GRID, : w - w % GRID].reshape(GRID, h // GRID, GRID, w // GRID).mean(axis=(1, 3))
        diff = None if self._prev is None else float(np.abs(g - self._prev).mean())
        self._prev = g
        b, gr, r = (float(v) for v in small.reshape(-1, 3).mean(axis=0))
        return {
            "luma_mean": round(float(g.mean()), 2),
            "luma_std": round(float(g.std()), 2),
            "sat_frac": round(float((gray >= 250).mean()), 4),
            "dark_frac": round(float((gray <= 5).mean()), 4),
            "bgr_mean": [round(b, 2), round(gr, 2), round(r, 2)],
            "lap_mean": round(float(lap.mean()), 3),
            "lap_cell_max": round(float(cells.max()), 3),
            "diff_prev": None if diff is None else round(diff, 3),
        }
