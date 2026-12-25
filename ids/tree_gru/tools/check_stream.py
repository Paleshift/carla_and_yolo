##### 공동 연구자 작성 코드 #####
##### 연구 단계: 실시간 판정 일치 검사 #####

# step() must give the scores the alert levels were set on: compare frame-by-frame scores with whole-run scores
# on real training runs.
#
#     python ids/tree_gru/tools/check_stream.py           # exit code 1 on a mismatch
# Fits a small model (few training runs of every kind, short GRU training) and checks one held-out run of every kind.
# Only training runs are read.

##### 기본 라이브러리 #####
import importlib.util
import os
import sys

##### 외부 라이브러리 #####
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

if __name__ == "__main__":
    from ids_dataset.load import frames, runs
    spec = importlib.util.spec_from_file_location("tree_gru_ids", os.path.join(HERE, "ids.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 15000
    train, held = [], []
    for c in M.CLASSES:
        rs = [r for r in runs("train") if r["cls"] == c]
        held.append([r for r in rs if r["fold"] == "0"][0])
        train += [r for r in rs if r["fold"] != "0"][:2]
    det = M.IDS(config={"nn_epochs": 1, "nn_ov_epochs": 1, "variants": ["mean"], "rounds": 1, "n_neg": 100000,
                        "gbm": {"max_iter": 40}, "gbm_overlay": {"max_iter": 40}})
    det.fit(train)
    bad = 0
    for run in held:
        seq = []
        for k, item in enumerate(frames(run)):
            if k >= limit:
                break
            seq.append(item)
        d = det.frames_data(iter(seq))
        whole = det.score_data(d)
        det.reset()
        got = {n: [] for n in whole}
        alerts = []
        for x, _ in seq:
            alerts.append(det.step(x)[0])
            for n in whole:
                got[n].append(det.last[n])
        worst = max(float(np.abs(np.asarray(got[n]) - whole[n]).max()) for n in whole)
        same = float((np.asarray(alerts, bool) == det.alert_data(d, whole)).mean())
        ok = worst < 1e-4 and same > 0.999
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {run['cls']:12s} {run['run']}: frames {len(seq)}, largest score difference {worst:.2e}, same alerts {same:.5f}", flush=True)
    print("passed" if not bad else f"{bad} run(s) differ")
    sys.exit(1 if bad else 0)
