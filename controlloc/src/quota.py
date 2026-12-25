##### Made by Paleshift #####
##### 연구 단계: overlay 균형 수집 #####

# 패치 크기마다 충돌한 시도(성공)와 정지한 시도(실패)를 고르게 모으기 위한 할당량 관리 (2026-12-10)
# 크기: 부족한 수에 비례해 선택, 모두 채우면 균등
# 프레임 수: 성공이 부족하면 긴 창, 실패만 부족하면 짧은 창, 둘 다거나 모두 채우면 전체
# 위치와 패치 계열: 균등
# 모든 크기가 목표를 채우면 목표를 STEP만큼 올림
# 엔진은 장부를 읽기만 하고 증가분을 summary.json에 기록, run_balanced.sh가 유효한 실행만 한 번씩 병합

##### 기본 라이브러리 #####
import argparse
import json
import os
import sys
import tempfile

##########

##### 설정값 #####

SHORT_LEVELS = (10, 20, 30)
LONG_LEVELS = (40, 50, 60, 70, 80)
STEP = 30

##########

##### 성공과 실패 할당량 관리 #####

def size_key(size):  # 크기를 장부의 문자열 키로 변환
    return f"{float(size):.1f}"


def new_ledger(sizes, start=30):  # 빈 장부 생성
    return {"target": int(start), "step": STEP,
            "counts": {size_key(s): {"success": 0, "fail": 0} for s in sizes},
            "merged_runs": []}


def load_ledger(path, sizes, start=30):  # 장부 읽기, 없으면 새로 생성
    path = str(path)
    if not os.path.exists(path):
        return new_ledger(sizes, start)
    with open(path) as f:
        led = json.load(f)
    for s in sizes:
        led["counts"].setdefault(size_key(s), {"success": 0, "fail": 0})
    led.setdefault("merged_runs", [])
    led.setdefault("step", STEP)
    return led


def save_ledger(path, ledger):  # 장부 저장, 임시 파일에 쓴 뒤 교체해 중간에 끊겨도 원본 유지
    path = str(path)
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".quota_", suffix=".json", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(ledger, f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def trial_outcome(trial):  # 시도 결과 분류, success(충돌 또는 지나침), fail(정지), None(집계 제외)
    # 패치가 실제로 합성됐고 창이 열릴 때 제동 중이 아니었던 시도만 집계
    if not trial.get("window_frames_open") or trial.get("blind_start_braking"):
        return None
    r = trial.get("result")
    if r in ("collision", "passed"):
        return "success"
    if r == "stopped":
        return "fail"
    return None


def _full(ledger):  # 모든 크기가 목표를 채웠는지 확인
    t = ledger["target"]
    return all(c["success"] >= t and c["fail"] >= t for c in ledger["counts"].values())


def _bump(ledger):  # 목표를 채울 때마다 STEP만큼 상향
    while ledger["counts"] and _full(ledger):
        ledger["target"] += ledger.get("step", STEP)


def add_outcome(ledger, size, outcome):  # 결과 하나를 장부에 추가
    c = ledger["counts"].setdefault(size_key(size), {"success": 0, "fail": 0})
    c[outcome] += 1
    _bump(ledger)


def draw_cell(ledger, sizes, positions, families, rng):  # 부족한 쪽으로 다음 시도의 크기, 위치, 계열, 프레임 수 추첨
    t = ledger["target"]

    def lack(s):  # 크기 하나에 부족한 시도 수
        c = ledger["counts"].get(size_key(s), {"success": 0, "fail": 0})
        return max(0, t - c["success"]), max(0, t - c["fail"])

    weights = [sum(lack(s)) for s in sizes]
    if sum(weights) == 0:
        size = rng.choice(list(sizes))
        reason = "even"
    else:
        size = rng.choices(list(sizes), weights=weights)[0]
        ls, lf = lack(size)
        reason = "need_both" if ls and lf else ("need_success" if ls else "need_fail")
    levels = {"need_success": LONG_LEVELS, "need_fail": SHORT_LEVELS}.get(reason, SHORT_LEVELS + LONG_LEVELS)
    return {"size": size, "pos": rng.choice(list(positions)), "family": rng.choice(list(families)),
            "blind_level": rng.choice(levels), "quota_reason": reason}


def merge_run(ledger, run_id, delta):  # 유효한 실행의 증가분을 장부에 한 번만 병합
    if run_id in ledger["merged_runs"]:
        return False
    for k, d in delta.items():
        c = ledger["counts"].setdefault(size_key(k), {"success": 0, "fail": 0})
        c["success"] += int(d.get("success", 0))
        c["fail"] += int(d.get("fail", 0))
    _bump(ledger)
    ledger["merged_runs"].append(run_id)
    return True


def _show(ledger):  # 장부 현황 출력
    t = ledger["target"]
    print(f"target {t} (step {ledger.get('step', STEP)}), merged runs {len(ledger['merged_runs'])}")
    print(f"  {'size':>5} {'success':>8} {'fail':>6}")
    for k in sorted(ledger["counts"], key=float):
        c = ledger["counts"][k]
        print(f"  {k:>5} {c['success']:>8} {c['fail']:>6}")


def main(argv=None):  # 명령어 처리
    ap = argparse.ArgumentParser(description="Per-size success/fail quota for the overlay balanced collection", formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge", help="add a valid run's summary.json quota_delta to the ledger (once)")
    m.add_argument("ledger")
    m.add_argument("run_dir")
    m.add_argument("--sizes", required=True)
    m.add_argument("--start", type=int, default=30)
    s = sub.add_parser("show", help="print the counts per size")
    s.add_argument("ledger")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        with open(a.ledger) as f:
            _show(json.load(f))
        return 0
    sizes = [float(x) for x in a.sizes.split(",") if x.strip()]
    led = load_ledger(a.ledger, sizes, a.start)
    with open(os.path.join(a.run_dir, "summary.json")) as f:
        delta = json.load(f).get("controlloc", {}).get("quota_delta") or {}
    run_id = os.path.basename(os.path.normpath(a.run_dir))
    if merge_run(led, run_id, delta):
        save_ledger(a.ledger, led)
        print(f"merged {run_id}: {delta}")
    else:
        print(f"{run_id} already merged, ledger unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
