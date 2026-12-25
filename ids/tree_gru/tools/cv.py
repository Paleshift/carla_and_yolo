##### 공동 연구자 작성 코드 #####
##### 연구 단계: IDS 교차 검증 #####

# Quick look at a configuration on the training runs only: fit() on all 53 training runs and print the scores of the
# held-out folds that fit() computes anyway (every frame scored by models that did not see its fold).
#
#     python ids/tree_gru/tools/cv.py [tag] ['{"use_nn": false}']
# The alert levels are set on these same scores, so the number is a little optimistic. The numbers to report come from
# ids_dataset/runner.py --split val --fold k.  Results are appended to ids/tree_gru/tuning_log.csv.

##### 기본 라이브러리 #####
import csv
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

if __name__ == "__main__":
    from ids_dataset.load import runs
    tag = sys.argv[1] if len(sys.argv) > 1 else "dev"
    config = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    spec = importlib.util.spec_from_file_location("tree_gru_ids", os.path.join(HERE, "ids.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    t0 = time.time()
    det = M.IDS(config=config)
    det.fit(runs("train"))
    rep = det.report
    row = {"time": time.strftime("%m-%d %H:%M"), "tag": tag, "config": json.dumps(config, sort_keys=True), "main": round(rep["main"], 4),
           **{a: round(rep["per_attack"][a]["f1"], 4) for a in M.ATTACKS if a in rep["per_attack"]},
           "variant": json.dumps(rep["variant"]), "hold": json.dumps(rep["hold"]), "fit_s": round(time.time() - t0)}
    path = os.path.join(HERE, "tuning_log.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    with open(os.path.join(HERE, "out", f"dev_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    for a, d in rep["per_attack"].items():
        print(f"{a:13s} F1 {d['f1']:.3f}  P {d['precision']:.3f}  R {d['recall']:.3f}  alone " + " ".join(f"{k} {v:.3f}" for k, v in d.get("alone", {}).items())
              + f"  normal frames alerted by it {d.get('normal_frames_alerted_by_this_detector', 0):.4%}")
    print(f"main {rep['main']:.4f}  without attack context {rep.get('main_without_context')}  normal frames with alert {rep.get('normal_fpr', 0):.4%}  "
          f"cut check {rep.get('cut_check')}  context {rep.get('context')}")
