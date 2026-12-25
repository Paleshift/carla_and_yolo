##### Made by Paleshift #####
##### 연구 단계: overlay 균형 수집 집계 #####

# overlay 균형 수집의 크기별, 위치별 성공과 실패 수 집계
# 성공은 충돌 또는 지나침, 실패는 정지, 나머지와 패치가 보이지 않은 시도는 제외
# python summarize_balanced.py <실행 폴더>... [--csv out.csv]

##### 기본 라이브러리 #####
import argparse
import collections
import csv
import json
import os
import sys

##### 프로젝트 모듈 #####
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from src.quota import size_key, trial_outcome

##########

##### 집계 #####

def summarize(run_dirs):  # 크기와 위치별 결과 집계
    zero = lambda: {"success": 0, "fail": 0, "excluded": 0}
    by_size = collections.defaultdict(zero)
    by_sp = collections.defaultdict(zero)
    for d in run_dirs:
        with open(os.path.join(d, "summary.json")) as f:
            trials = json.load(f).get("controlloc", {}).get("trials", [])
        for t in trials:
            if t.get("overlay_size") is None:
                continue
            o = trial_outcome(t) or "excluded"
            k = size_key(t["overlay_size"])
            by_size[k][o] += 1
            by_sp[(k, t.get("overlay_pos") or "center")][o] += 1
    return {"size": dict(by_size), "size_pos": dict(by_sp)}


def main(argv=None):  # 표 출력
    ap = argparse.ArgumentParser(description="Size x outcome counts of the overlay balanced collection")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--csv", default="")
    a = ap.parse_args(argv)
    s = summarize(a.runs)
    print(f"{len(a.runs)} runs\n\n  size  success  fail  excluded")
    for k in sorted(s["size"], key=float):
        c = s["size"][k]
        print(f"  {k:>4} {c['success']:>8} {c['fail']:>5} {c['excluded']:>9}")
    print("\n  size  pos      success  fail  excluded")
    for (k, p) in sorted(s["size_pos"], key=lambda x: (float(x[0]), x[1])):
        c = s["size_pos"][(k, p)]
        print(f"  {k:>4}  {p:<7} {c['success']:>8} {c['fail']:>5} {c['excluded']:>9}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["size", "pos", "success", "fail", "excluded"])
            for (k, p), c in sorted(s["size_pos"].items(), key=lambda x: (float(x[0][0]), x[0][1])):
                w.writerow([k, p, c["success"], c["fail"], c["excluded"]])
        print(f"\ncsv -> {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
