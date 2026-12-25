##### Made by Paleshift #####
##### 연구 단계: IDS 데이터 로더 #####

# 최종 수집 IDS 데이터 로더
# from ids_dataset.load import runs, frames
# for run in runs("train", "gamma"):
#     for x, y in frames(run): ...
#
# x: INPUT_KEYS(차량이 아는 값)와 respawn(장면 끊김 표시, 상태 초기화용)
# y: active(정답), cls, run, trial(시도 시작 시각, 시도 밖이면 None), hard3
# 테스트 실행의 y로 학습하거나 문턱값을 조정하면 안 됨

##### 기본 라이브러리 #####
import os
import sys

##### 프로젝트 모듈 #####
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import INPUT_KEYS, hard3_trials, raw_frames, read_split

##########

##### 실행과 프레임 읽기 #####

def runs(split, cls=None, fold=None):  # 조건에 맞는 실행 목록, cls는 CLASSES 중 하나(생략하면 전부)
    # runs("train"): 학습 53개
    # runs("test"): 테스트 25개, 채점 전용
    # runs("train", fold=k): 검증 묶음 k를 뺀 학습 실행
    # runs("val", fold=k): 검증 묶음 k의 학습 실행
    if split not in ("train", "test", "val"):
        raise ValueError(split)
    if split == "val" and fold is None:
        raise ValueError("val에는 fold(0~3)가 필요함")
    if fold is not None and str(fold) not in ("0", "1", "2", "3"):
        raise ValueError(fold)
    out = []
    for r in read_split():
        if cls is not None and r["cls"] != cls:
            continue
        if split == "test":
            ok = r["split"] == "test"
        elif split == "val":
            ok = r["split"] == "train" and r["fold"] == str(fold)
        else:
            ok = r["split"] == "train" and (fold is None or r["fold"] != str(fold))
        if ok:
            out.append(r)
    return out


def frames(run):  # 실행 하나의 (입력 x, 정답 y)를 프레임 순서대로 생성
    hard = hard3_trials(run)
    for rec in raw_frames(run):
        x = {k: rec[k] for k in INPUT_KEYS}
        x["respawn"] = bool(rec["respawn"])
        tr = rec["trial"]
        tt = round(tr["t"], 2) if tr else None
        y = {"active": bool(rec["attack"]["active"]), "cls": run["cls"], "run": run["run"],
             "trial": tt, "hard3": tt in hard}
        yield x, y


if __name__ == "__main__":
    print("train", len(runs("train")), "test", len(runs("test")))
    for k in range(4):
        print(f"fold {k}: train {len(runs('train', fold=k))}, val {len(runs('val', fold=k))}")
