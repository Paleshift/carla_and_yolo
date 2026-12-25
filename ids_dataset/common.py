##### Made by Paleshift #####
##### 연구 단계: IDS 데이터셋 공통 정의 #####

# 최종 수집(final2x_20261210) IDS 데이터셋의 분할, 로더, 채점이 함께 쓰는 정의
# 데이터: experiments/<실험>/results/final2x_20261210/<실행>/labels.jsonl.xz (한 줄이 카메라 프레임 하나)
# 분할 목록: ids_dataset/split.csv (make_split.py가 생성, 실행 폴더 단위)

##### 기본 라이브러리 #####
import csv
import json
import lzma
import os

##########

##### 설정값 #####

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SPLIT_CSV = os.path.join(HERE, "split.csv")


# IDS 입력으로 써도 되는 항목(차량이 실제로 아는 값)
# det_raw(move_in, move_out 정답 누출)와 collisions(결과값)는 제외
INPUT_KEYS = ("frame", "t", "sim_frame", "sim_t", "ego", "brake", "det_final", "tracks", "lane", "img")

# 문제 차량 3종, 충돌률 정량화에서는 제외하고 IDS 데이터에는 포함하되 y["hard3"]로 표시
HARD3 = {"vehicle.jeep.wrangler_rubicon", "vehicle.carlamotors.carlacola", "vehicle.micro.microlino"}

# 실험 폴더와 클래스 대응, freeze는 실행 이름의 모드로 둘로 나눔
CLASSES = ("normal", "move_in", "move_out", "overlay", "gamma", "glare", "freeze_hold", "freeze_delay")
ATTACKS = CLASSES[1:]

##########

##### 데이터 읽기 함수 #####

def class_of(exp_dir, run_name):  # 실험 폴더와 실행 이름으로 공격 종류 결정
    if exp_dir == "frame_attack":
        if "_freeze_hold_" in run_name:
            return "freeze_hold"
        if "_freeze_delay_" in run_name:
            return "freeze_delay"
        raise ValueError(run_name)
    return {"normal": "normal", "move_in_attack": "move_in", "move_out_attack": "move_out",
            "overlay_attack": "overlay", "gamma_attack": "gamma", "glare_attack": "glare"}[exp_dir]


def read_split():  # 분할 목록 읽기
    with open(SPLIT_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_dir(row):  # 실행 폴더 경로
    return os.path.join(ROOT, row["path"])


def raw_frames(row):  # 압축된 라벨을 한 줄씩 읽기
    with lzma.open(os.path.join(run_dir(row), "labels.jsonl.xz"), "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def hard3_trials(row):  # 문제 차량 3종이 장애물인 시도의 시작 시각(trial.t, 소수 2자리) 집합
    with open(os.path.join(run_dir(row), "summary.json"), encoding="utf-8") as f:
        trials = json.load(f)["controlloc"]["trials"]
    return {round(t["t"], 2) for t in trials if t.get("type_id") in HARD3}


def gap_of(rec):  # 장애물까지 실제 간격
    ob = rec.get("obstacle")
    return ob.get("gap_m") if isinstance(ob, dict) else None


def truth_rows(row):  # 실행 하나의 채점용 정답 행을 프레임 순서로 생성 (evaluate.py에서 사용)
    for rec in raw_frames(row):
        tr = rec["trial"]
        yield {"run": row["run"], "frame": rec["frame"], "t": rec["t"], "cls": row["cls"],
               "active": bool(rec["attack"]["active"]), "respawn": bool(rec["respawn"]),
               "trial": round(tr["t"], 2) if tr else None, "gap_m": gap_of(rec)}
