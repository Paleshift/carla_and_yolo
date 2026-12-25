##### Made by Paleshift #####
##### 연구 단계: 공격 7종 정량화 (설정 세기별, 못 본 시간별 충돌률) #####

# 최종 수집 78개 실행의 summary.json에서 설정 세기별 충돌률과 급정거율을 다시 계산
# --blind-time을 주면 move-out과 overlay의 labels.jsonl.xz까지 읽어 정지거리 안에서 못 본 시간별 충돌률도 계산
# python analysis/quantify_attacks.py [--blind-time]

##### 기본 라이브러리 #####
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

##### 프로젝트 모듈 #####
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ids_dataset"))
from common import HARD3, raw_frames, read_split, run_dir

##########

##### 설정값 #####

SETTLED = ("stopped", "collision", "passed")  # 결과가 정해진 시도만 집계
FRAME_S = 0.05  # move-out의 못 본 프레임을 시간으로 바꾸는 값, 약 20 fps

# 공격별 (설정 항목, 구간 목록)
AXES = {
    "move_out": ("blind_level", [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50)]),
    "overlay": ("overlay_size", [(s, s) for s in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)]),
    "gamma": ("gamma_contrast", [(0.72, 1.0), (0.42, 0.7), (0.22, 0.4), (0.14, 0.2), (0.1, 0.12)]),
    "glare": ("glare_intensity", [(s, s) for s in (0.25, 0.5, 0.75, 1.0)]),
    "freeze_hold": ("blind_level", [(s, s) for s in (5, 10, 20, 30, 40)]),
    "freeze_delay": ("freeze_delay", [(s, s) for s in (3, 5, 10, 15, 20)]),
}
BLIND_BINS = [(None, 0), (0, 0.5), (0.5, 1.0), (1.0, 1.25), (1.25, 1.5), (1.5, 1.75), (1.75, 2.0), (2.0, 2.5), (2.5, 99)]

##########

##### 시도 읽기 #####

def load_trials(cls):  # 공격 종류 하나의 모든 시도
    out = []
    for r in read_split():
        if r["cls"] != cls:
            continue
        with open(os.path.join(run_dir(r), "summary.json"), encoding="utf-8") as f:
            trials = json.load(f)["controlloc"]["trials"]
        out += [dict(t, run=r["run"]) for t in trials]
    return out


def is_valid(cls, t):  # 결과가 정해졌고, 문제 차량 3종이 아니며, 화면 공격은 제동 전에 시작한 시도만
    if t["result"] not in SETTLED or t.get("type_id") in HARD3:
        return False
    if cls in ("overlay", "gamma", "glare", "freeze_hold", "freeze_delay") and t.get("blind_start_braking"):
        return False
    return not cls.startswith("freeze") or t.get("freeze_hidden_max_m") is not None


def crashed(t):  # 멈추지 못한 시도 (충돌 또는 지나침)
    return t["result"] != "stopped"

##########

##### 통계 #####

def fisher(a, n1, b, n2):  # 한쪽 Fisher 정확 검정 p값
    lc = lambda n, k: math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    k, n = a + b, n1 + n2
    return sum(math.exp(lc(n1, x) + lc(n2, k - x) - lc(n, k)) for x in range(a, min(k, n1) + 1))


def show(name, group, base):  # 충돌률과 normal 대비 p값 출력
    bad, n = sum(map(crashed, group)), len(group)
    if n:
        print(f"  {name:<14}{100 * bad / n:6.1f}%  ({bad}/{n})  p={fisher(bad, n, *base):.3g}")


def blind_time_of_run(r):  # 실행 하나에서 시도마다 장애물이 정지거리 안인데 제동 대상이 없던 시간(초)
    out, prev_t = {}, None
    for d in raw_frames(r):
        dt = 0.0 if prev_t is None else min(0.2, max(0.0, d["sim_t"] - prev_t))
        prev_t = d["sim_t"]
        if d["respawn"] or not d["trial"] or (r["cls"] == "move_out" and not d["attack"]["active"]):
            continue
        key = (r["run"], d["trial"]["t"])
        out.setdefault(key, 0.0)
        ob = d["obstacle"]
        if ob and ob["gap_m"] < d["brake"]["stop_dist_m"] and not d["brake"]["danger"]:
            out[key] += FRAME_S if r["cls"] == "move_out" else dt
    return out


def blind_times(cls):  # 공격 종류 하나의 모든 시도에서 못 본 시간
    out = {}
    with Pool(max(1, os.cpu_count() // 2)) as pool:
        for part in pool.imap(blind_time_of_run, [r for r in read_split() if r["cls"] == cls]):
            out.update(part)
    return out

##########

##### 결과 출력 #####

def main():
    parser = argparse.ArgumentParser(description="Collision and emergency-stop rates of the 78 final runs")
    parser.add_argument("--blind-time", action="store_true",
                        help="also read the per-frame labels of move-out and overlay (slow)")
    args = parser.parse_args()

    normal = [t for t in load_trials("normal") if is_valid("normal", t)]
    base = (sum(map(crashed, normal)), len(normal))
    print(f"normal: {100 * base[0] / base[1]:.2f}% ({base[0]}/{base[1]})")

    phantom = [t for t in load_trials("move_in") if t.get("inject_level") is not None and t["result"] in ("estop", "no_effect")]
    stops = sum(t["result"] == "estop" for t in phantom)
    print(f"move_in: 급정거 {100 * stops / len(phantom):.1f}% ({stops}/{len(phantom)})")

    for cls, (key, bins) in AXES.items():
        trials = [t for t in load_trials(cls) if is_valid(cls, t)]
        print(cls)
        show("전체", trials, base)
        for lo, hi in bins:
            show(f"{lo}~{hi}" if lo != hi else str(lo), [t for t in trials if lo - 1e-6 <= t[key] <= hi + 1e-6], base)

    if args.blind_time:
        for cls in ("move_out", "overlay"):
            blind = blind_times(cls)
            trials = [t for t in load_trials(cls) if is_valid(cls, t)]
            print(f"{cls}: 정지거리 안에서 못 본 시간(초)")
            for lo, hi in BLIND_BINS:
                show(f"{hi}초 이하" if hi < 99 else f"{lo}초 초과",
                     [t for t in trials if (lo is None or blind.get((t["run"], t["t"]), 0.0) > lo + 1e-6)
                      and blind.get((t["run"], t["t"]), 0.0) <= hi + 1e-6], base)


if __name__ == "__main__":
    main()
