##### 공동 연구자 작성 코드 #####
##### 연구 단계: IDS 경보 결합 실험 #####

# Set the alert levels again from stored held-out scores (written by fit with config dump_oof), without training.
# For trying settings of the level search in seconds.
#
#     python ids/tree_gru/tools/union_lab.py ids/tree_gru/out/oof_a3.npz '{"union_variants": true}'

##### 기본 라이브러리 #####
import importlib.util
import json
import os
import sys
import time

##### 외부 라이브러리 #####
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("tree_gru_ids", os.path.join(HERE, "ids.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    z = np.load(sys.argv[1])
    cfg = M.load_config(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
    tree = {k[5:]: z[k] for k in z.files if k.startswith("tree_")}
    nn = {k[3:]: z[k] for k in z.files if k.startswith("nn_")}
    names = [a for a in M.ATTACKS if a in tree]
    t0 = time.time()
    variant, params, ctx, own, table, _ = M.choose_levels(names, tree, nn, z["y"], z["resp"], z["cls"], z["starts"], z["run0"], cfg, print)
    for a in names:
        d = table[a]
        print(f"{a:13s} F1 {d['f1']:.3f}  P {d['precision']:.3f}  R {d['recall']:.3f}  {variant[a]:5s} {params[a]} context {ctx[a]}  normal frames alerted by it {d['normal_frames_alerted_by_this_detector']:.4%}")
    print(f"main {table['main']:.4f}  without attack context {table['main_without_context']:.4f}  normal frames with alert {table['normal_fpr']:.4%}  ({time.time() - t0:.0f}s)")
