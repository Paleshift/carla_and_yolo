##### Made by Paleshift #####
##### 연구 단계: 학습과 테스트 분할 #####

# 최종 수집 78개 실행을 학습과 테스트로 나누고 학습 실행에 검증 묶음 번호를 붙여 split.csv로 저장
# 프레임 단위로 섞으면 같은 실행의 이웃 프레임이 양쪽에 들어가 성능이 부풀려지므로 1시간 실행 폴더 단위로 분할
# 클래스마다 정해진 수(TEST_N)를 고정 시드로 뽑아 누가 실행해도 같은 결과
# python ids_dataset/make_split.py

##### 기본 라이브러리 #####
import csv
import os
import random
import sys

##### 프로젝트 모듈 #####
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import CLASSES, ROOT, SPLIT_CSV, class_of, hard3_trials, raw_frames

##########

##### 설정값 #####

SEED = 20261210
N_FOLDS = 4
TEST_N = {"normal": 4, "gamma": 4, "glare": 4, "freeze_hold": 2, "freeze_delay": 2,
          "move_in": 3, "move_out": 3, "overlay": 3}

##########

##### 분할 생성 #####

def all_runs():  # 최종 수집 실행 78개 목록
    rows = []
    ex = os.path.join(ROOT, "experiments")
    for e in sorted(os.listdir(ex)):
        d = os.path.join(ex, e, "results", "final2x_20261210")
        if not os.path.isdir(d):
            continue
        for r in sorted(os.listdir(d)):
            if os.path.isfile(os.path.join(d, r, "labels.jsonl.xz")):
                rows.append({"run": r, "cls": class_of(e, r),
                             "path": f"experiments/{e}/results/final2x_20261210/{r}"})
    return rows


def main():  # 분할과 검증 묶음 생성 후 split.csv 저장
    rows = all_runs()
    assert len(rows) == 78, len(rows)
    rng = random.Random(SEED)  # 테스트 추첨 순서, 확정된 분할이 유지되도록 변경 금지
    for c in CLASSES:
        names = sorted(r["run"] for r in rows if r["cls"] == c)
        test = set(rng.sample(names, TEST_N[c]))
        for r in rows:
            if r["cls"] == c:
                r["split"] = "test" if r["run"] in test else "train"
    frng = random.Random(SEED + 1)  # 검증 묶음은 따로 뽑아 테스트 분할에 영향을 주지 않음
    for c in CLASSES:
        train = sorted(r["run"] for r in rows if r["cls"] == c and r["split"] == "train")
        frng.shuffle(train)
        fold = {n: i % N_FOLDS for i, n in enumerate(train)}
        for r in rows:
            if r["cls"] == c:
                r["fold"] = fold.get(r["run"], "")

    for r in rows:
        hard = hard3_trials(r)
        n = act = 0
        for rec in raw_frames(r):
            n += 1
            act += int(bool(rec["attack"]["active"]))
        r.update(frames=n, active=act, hard3_trials=len(hard))
        print(f'{r["split"]:5s} {r["cls"]:12s} {r["run"]:45s} frames={n:6d} active={act:6d}')

    with open(SPLIT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["split", "fold", "cls", "run", "frames", "active", "hard3_trials", "path"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["split"] != "train", CLASSES.index(r["cls"]), r["run"])):
            w.writerow({k: r[k] for k in w.fieldnames})


if __name__ == "__main__":
    main()
