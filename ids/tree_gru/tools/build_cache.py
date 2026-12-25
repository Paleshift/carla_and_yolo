##### 공동 연구자 작성 코드 #####
##### 연구 단계: IDS 특징 캐시 생성 #####

# Compute and store the frame rows of the training runs in parallel (ids/tree_gru/cache/, not committed).
# fit() does the same on its own, one run after the other; this only saves time.
#
#     python ids/tree_gru/tools/build_cache.py            # 6 processes; JOBS=3 for fewer
# Only training runs are read here. Test runs are never cached: the runner feeds them to step() frame by frame.

##### 기본 라이브러리 #####
import importlib.util
import os
import sys
import time
from multiprocessing import Pool

##########

##### 설정값 #####

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

##########

##### 캐시 생성 #####

def load_ids():
    spec = importlib.util.spec_from_file_location("tree_gru_ids", os.path.join(HERE, "ids.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def work(run):
    det = load_ids().IDS()
    d = det._run_data(run)
    cuts = 0
    if run["cls"] == "normal":  # the copy with fake scene cuts for the overlay detector
        for c in list(range(int(det.cfg["aug_resets"]))) + [int(det.cfg["aug_resets"]) + 100]:  # learned from / only checked
            times = det.fake_resets(run, d, c)
            det._run_data(run, times)
            cuts = len(times)
    return run["run"], len(d["y"]), int(d["y"].sum()), cuts


if __name__ == "__main__":
    from ids_dataset.load import runs
    t0 = time.time()
    with Pool(int(os.environ.get("JOBS", 6))) as pool:
        for name, n, act, cuts in pool.imap_unordered(work, runs("train")):
            print(f"{time.time() - t0:6.0f}s {name} frames {n} attacked {act}" + (f" fake cuts {cuts}" if cuts else ""), flush=True)
