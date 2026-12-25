##### Made by Paleshift #####
##### 연구 단계: IDS 공통 실행 #####

# 학습(fit), 프레임별 판정(step), 채점을 모든 IDS에 똑같이 적용하는 공통 실행기
# python ids_dataset/runner.py ids/<이름>/ids.py --split val --fold 0   (묶음 0을 빼고 학습, 묶음 0으로 평가)
# python ids_dataset/runner.py ids/<이름>/ids.py --split test   (학습 53개로 학습, 테스트 25개로 평가)
#
# ids.py에 필요한 클래스
# class IDS:
#     def fit(self, train_runs): ...  frames(run)으로 (x, y)를 읽어 학습
#     def reset(self): ...  실행이 바뀔 때마다 상태 초기화
#     def step(self, x): return alert, score  프레임 하나를 받아 경보(0, 1)와 점수 반환
# step에는 정답 y 없이 x만 시간 순서로 전달하므로 미래 프레임 사용 불가
# 결과: ids/<이름>/out/preds_<tag>.csv, result_<tag>.json (tag는 test 또는 val<k>)

##### 기본 라이브러리 #####
import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time

##### 프로젝트 모듈 #####
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))  # ids.py에서 ids_dataset.load를 불러올 수 있게 함
from evaluate import eval_runs, evaluate, show
from load import frames, runs

##########

##### 학습, 예측, 채점 #####

def load_ids(path):  # ids.py 파일을 불러와 IDS 인스턴스 생성
    path = os.path.abspath(path)
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location("member_ids", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.IDS()


def main():  # 명령어 처리
    ap = argparse.ArgumentParser()
    ap.add_argument("ids_py")
    ap.add_argument("--split", choices=("test", "val"), required=True)
    ap.add_argument("--fold", type=int)
    a = ap.parse_args()
    if a.split == "val" and a.fold not in (0, 1, 2, 3):
        sys.exit("--split val에는 --fold 0~3이 필요함")
    tag = "test" if a.split == "test" else f"val{a.fold}"
    out_dir = os.path.join(os.path.dirname(os.path.abspath(a.ids_py)), "out")
    os.makedirs(out_dir, exist_ok=True)

    ids = load_ids(a.ids_py)
    fit_runs = runs("train") if a.split == "test" else runs("train", fold=a.fold)
    targets = eval_runs(a.split, a.fold)
    print(f"[{tag}] 학습 실행 {len(fit_runs)}개로 fit 시작")
    t0 = time.time()
    ids.fit(fit_runs)
    fit_s = time.time() - t0

    pred_path = os.path.join(out_dir, f"preds_{tag}.csv")
    step_s, n = 0.0, 0
    with open(pred_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "frame", "alert", "score"])
        for i, run in enumerate(targets, 1):
            ids.reset()
            for x, _y in frames(run):
                t = time.perf_counter()
                alert, score = ids.step(x)
                step_s += time.perf_counter() - t
                n += 1
                if alert not in (0, 1, True, False):
                    sys.exit(f"step()의 alert는 0/1이어야 함 (지금: {alert!r})")
                if score is not None and not math.isfinite(float(score)):
                    sys.exit(f"step()의 score가 수가 아님 (지금: {score!r})")
                w.writerow([run["run"], x["frame"], int(alert), "" if score is None else float(score)])
            print(f"  예측 {i}/{len(targets)} {run['run']}")

    res = evaluate(pred_path, targets)
    res.update(tag=tag, fit_runs=[r["run"] for r in fit_runs], fit_seconds=round(fit_s, 1),
               step_ms_mean=round(1000 * step_s / n, 4) if n else None)
    show(res)
    print(f"fit {fit_s:.0f}초, 프레임당 step 평균 {res['step_ms_mean']} ms")
    with open(os.path.join(out_dir, f"result_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
