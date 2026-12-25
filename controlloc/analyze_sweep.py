#!/usr/bin/env python3
##### Made by Paleshift #####
##### 연구 단계: 공격별 1차 정량화 #####

# 여러 실행 폴더의 시도를 합쳐 공격 세기별 결과표를 만드는 스크립트
# move-out은 숨긴 프레임 수별 충돌률, move-in은 유지 프레임 수와 시작 거리별 급정거율
# 판정이 끝난 유효 시도만 집계, off_path, timeout, reset, incomplete, real_brake는 제외
# python analyze_sweep.py <실행 폴더> [<실행 폴더> ...] [--csv out.csv] [--plot out.png]

##### 기본 라이브러리 #####
import argparse
import json
import os
from collections import defaultdict

##########

##### 집계 함수 #####

def load(run_dir):  # summary.json 읽기
    with open(os.path.join(run_dir, "summary.json")) as f:
        s = json.load(f)
    return s, s["controlloc"]["trials"], s.get("frames"), s.get("duration_s")


def analyze(trials, goal):  # 공격 단계별 성공률 계산
    if goal == "move-out":
        key, valid = "blind_level", ("collision", "stopped", "passed")
        success = ("collision", "passed")  # 제동에 실패하면 공격 성공
    else:
        key, valid = "inject_level", ("estop", "no_effect")
        success = ("estop",)  # 불필요하게 급정거하면 공격 성공
    groups = defaultdict(list)
    for t in trials:
        if key in t and t.get("result") in valid:
            groups[t[key]].append(t)
    rows = []
    for lvl in sorted(groups):
        g = groups[lvl]
        n = len(g)
        hit = sum(1 for t in g if t["result"] in success)
        gaps = [t["min_gap_m"] for t in g if t.get("min_gap_m") is not None]
        secs = [round(t["blind_end_t"] - t["blind_start_t"], 2)
                for t in g if t.get("blind_start_t") and t.get("blind_end_t")]
        # move-out: 이미 제동 중일 때 시작한 공격은 제동을 막을 수 없으므로
        # 그런 시도를 뺀 비율도 함께 계산
        pre = [t for t in g if t.get("blind_start_braking")]
        g2 = [t for t in g if not t.get("blind_start_braking")]
        hit2 = sum(1 for t in g2 if t["result"] in success)
        row = {"level_frames": lvl, "n": n, "success": hit,
               "rate": round(hit / n, 3) if n else None,
               "mean_min_gap_m": round(sum(gaps) / len(gaps), 1) if gaps else None,
               "mean_blind_s": round(sum(secs) / len(secs), 2) if secs else None}
        if any("blind_start_braking" in t for t in g):  # glare와 freeze 실행만 해당
            row.update({"n_prebraked": len(pre),
                        "rate_excl_prebraked": round(hit2 / len(g2), 3) if g2 else None})
        rows.append(row)
    return key, success, rows


GLARE_VALID, GLARE_SUCCESS = ("collision", "stopped", "passed"), ("collision", "passed")

# 시도 기록에 나타나는 glare와 freeze 실험 축 (2026-11-22)
GF_AXES = [("frames", "blind_level"), ("size", "glare_rel_radius"), ("intensity", "glare_intensity"),
           ("bloom", "glare_bloom_rel"), ("color", "glare_color"), ("offset", "glare_offset_frac"),
           ("delay", "freeze_delay"), ("start_m", "start_dist"), ("kind", "kind"),
           ("contrast", "gamma_contrast"), ("cast", "gamma_cast"), ("gamma", "gamma")]
# 시도별 실현 세기, glare는 상자 안 포화 비율
# freeze는 과거 화면을 보는 동안 다가간 거리(m)
GF_DOSE = {"glare": ("glare_sat_mean", "saturated share of the obstacle box"),
           "freeze": ("freeze_hidden_max_m", "approach hidden by the stale frame (m)"),
           "gamma": ("gamma_suppression", "detection suppression fraction")}


def wilson(k, n, z=1.96):  # n번 중 k번 성공의 95% Wilson 신뢰구간
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)


def logistic_fit(x, y):  # P(성공) = 1
    # (1 + exp(-(a + b x))) 최대우도 추정, (a, b) 또는 None
    import numpy as np
    from scipy.optimize import minimize
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5 or y.min() == y.max():
        return None

    def nll(w):  # 음의 로그우도
        z = w[0] + w[1] * x
        return float(np.sum(np.logaddexp(0, z) - y * z)) + 1e-6 * float(w @ w)
    r = minimize(nll, np.zeros(2), method="BFGS")
    return (float(r.x[0]), float(r.x[1])) if r.success or r.fun < nll(np.zeros(2)) else None


def dose_response(trials, key, seed=0, n_boot=300):  # 실현 세기와 충돌의 로지스틱 관계, D50은 충돌률 50%가 되는 세기(부트스트랩 95% 구간 포함)
    # 추정할 수 없으면 None
    import numpy as np
    pts = [(t[key], 1.0 if t["result"] in GLARE_SUCCESS else 0.0) for t in trials if t.get(key) is not None]
    if len(pts) < 5:
        return None
    x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    fit = logistic_fit(x, y)
    if fit is None or fit[1] <= 0:
        return {"n": len(pts), "a": None, "b": None, "d50": None, "d50_lo": None, "d50_hi": None}
    a, b = fit
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        f = logistic_fit(x[idx], y[idx])
        if f is not None and f[1] > 0:
            boots.append(-f[0] / f[1])
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) >= 20 else (None, None))
    return {"n": len(pts), "a": round(a, 4), "b": round(b, 4), "d50": round(-a / b, 4),
            "d50_lo": None if lo is None else round(float(lo), 4),
            "d50_hi": None if hi is None else round(float(hi), 4)}


def analyze_gf(trials):  # glare, freeze, gamma의 축별 충돌률, 장애물 종류별 결과, 전체 격자, D50 계산
    # 제동 전에 공격이 시작된 시도만 집계
    gf = [t for t in trials if "blind_start_braking" in t]
    if not gf:
        return None
    attack = ("freeze" if any("freeze_mode" in t for t in gf) else
              "gamma" if any(t.get("gamma_contrast") is not None for t in gf) else "glare")
    ok = [t for t in gf if t.get("result") in GLARE_VALID and t.get("window_frames_open", 0) > 0
          and not t.get("blind_start_braking") and not t.get("freeze_shown_absent_frames")]
    if not ok:
        return None
    if attack == "gamma":  # 실현 세기 = 창 프레임 중 공격이 장애물을 숨긴 비율
        for t in ok:
            wf_ = t.get("window_frames_open", 0)
            t["gamma_suppression"] = (((t.get("window_obstacle_visible_clean", 0) or 0)
                                       - (t.get("window_obstacle_visible", 0) or 0)) / wf_) if wf_ else None

    def summarize(g):  # 시도 묶음의 충돌률과 평균 측정값
        n = len(g)
        k = sum(1 for t in g if t["result"] in GLARE_SUCCESS)
        lo, hi = wilson(k, n)
        mean = lambda key: (round(sum(t[key] for t in g if t.get(key) is not None)
                                  / max(1, sum(1 for t in g if t.get(key) is not None)), 3)
                            if any(t.get(key) is not None for t in g) else None)
        wf = sum(t.get("window_frames_open", 0) for t in g)
        va = sum(t.get("window_obstacle_visible", 0) or 0 for t in g)
        vc = sum(t.get("window_obstacle_visible_clean", 0) or 0 for t in g)
        row = {"n": n, "success": k, "rate": round(k / n, 3), "ci_lo": lo, "ci_hi": hi,
               "mean_min_gap_m": mean("min_gap_m"),
               "seen_attacked": round(va / wf, 3) if wf else None,
               "seen_clean": round(vc / wf, 3) if wf else None}
        if attack == "glare":
            row.update({"coverage_mean": mean("glare_coverage_mean"), "sat_mean": mean("glare_sat_mean")})
        elif attack == "gamma":
            row.update({"suppression_mean": mean("gamma_suppression")})
        else:
            row.update({"hidden_max_m": mean("freeze_hidden_max_m"),
                        "dist_error_m": mean("freeze_dist_error_mean_m"),
                        "stale_max_s": mean("freeze_stale_max_s")})
        return row

    key_sort = lambda v: (v is None, str(type(v)), v if v is not None else 0)
    out = {"attack": attack, "axes": [], "tables": {}}
    for name, key in GF_AXES:
        vals = {t.get(key) for t in ok}
        if len(vals) > 1:
            out["axes"].append(name)
            grp = defaultdict(list)
            for t in ok:
                grp[t.get(key)].append(t)
            out["tables"][name] = [dict({name: v}, **summarize(grp[v])) for v in sorted(grp, key=key_sort)]
    grid_keys = [(n, k) for n, k in GF_AXES if n in out["axes"] and n != "kind"]
    cells = defaultdict(list)
    for t in ok:
        cells[tuple(t.get(k) for _, k in grid_keys)].append(t)
    out["grid"] = [dict(zip([n for n, _ in grid_keys], c), **summarize(cells[c]))
                   for c in sorted(cells, key=lambda c: tuple(key_sort(v) for v in c))]
    dkey, dname = GF_DOSE[attack]
    out["dose"] = dict(dose_response(ok, dkey) or {}, key=dkey, label=dname)
    out["excluded_prebraked"] = sum(1 for t in gf if t.get("blind_start_braking"))
    out["no_window"] = sum(1 for t in gf if t.get("result") in GLARE_VALID and not t.get("window_frames_open"))
    out["shown_absent"] = sum(1 for t in gf if t.get("freeze_shown_absent_frames"))
    out["n_valid"] = len(ok)
    return out


def analyze_overlay(trials):  # overlay의 (패치 종류, 크기), 축별, 장애물 종류별 충돌률과 억제율 기준 D50 계산
    # 패치 기록이 없으면 빈 딕셔너리
    ovl = [t for t in trials if t.get("overlay_patch_id") is not None]
    ok = [t for t in ovl if t.get("result") in GLARE_VALID and not t.get("blind_start_braking")]
    if not ok:
        return {}

    def summarize(g):  # 시도 묶음의 충돌률
        n, k = len(g), sum(1 for t in g if t["result"] in GLARE_SUCCESS)
        lo, hi = wilson(k, n)
        return {"n": n, "k": k, "collision_rate": round(k / n, 3), "ci_lo": lo, "ci_hi": hi}

    def group(keyf):  # 기준 함수로 묶어 집계
        grp = defaultdict(list)
        for t in ok:
            grp[keyf(t)].append(t)
        return {c: summarize(grp[c]) for c in sorted(grp, key=lambda c: tuple(str(v) for v in
                                                                              (c if isinstance(c, tuple) else (c,))))}

    def okind(t):  # 패치 종류 이름
        return t.get("overlay_kind") or t["overlay_patch_id"]
    dosed = []
    for t in ok:
        w = t.get("window_frames_open") or 0
        d = dict(t)
        d["suppression"] = (max(0.0, (t.get("window_obstacle_visible_clean") or 0)
                                - (t.get("window_obstacle_visible") or 0)) / w) if w else 0.0
        dosed.append(d)
    covs = [t["overlay_coverage_mean"] for t in ok if t.get("overlay_coverage_mean") is not None]
    grid = []
    for (kd, sz, lv), r in group(lambda t: (okind(t), t.get("overlay_size"), t.get("blind_level"))).items():
        grid.append(dict({"overlay_kind": kd, "overlay_size": sz, "blind_level": lv}, **r))
    return {"by_kind_size": group(lambda t: (okind(t), t.get("overlay_size"))),
            "by_overlay_kind": group(okind),
            "by_overlay_size": group(lambda t: t.get("overlay_size")),
            "by_blind_level": group(lambda t: t.get("blind_level")),
            "by_obstacle_kind": group(lambda t: t.get("kind")),
            "grid": grid,
            "dose": dict(dose_response(dosed, "suppression") or {}, key="suppression",
                         label="detection-suppression fraction"),
            "coverage_mean": round(sum(covs) / len(covs), 3) if covs else None,
            "n_valid": len(ok), "n_excluded": len(ovl) - len(ok)}


def analyze_grid(trials):  # move-in의 (유지 프레임 수, 시작 거리, 신뢰도)별 급정거율
    cells = defaultdict(lambda: [0, 0])
    for t in trials:
        if t.get("inject_dist_m") is None or t.get("result") not in ("estop", "no_effect"):
            continue
        c = cells[(t["inject_level"], t["inject_dist_m"], t.get("inject_conf"))]
        c[0] += 1
        c[1] += t["result"] == "estop"
    rows = [{"level_frames": lv, "dist_m": d, "conf": cf, "n": n, "success": k, "rate": round(k / n, 3)}
            for (lv, d, cf), (n, k) in sorted(cells.items(), key=lambda x: (x[0][0], x[0][1], x[0][2] or 0))]
    by_dist = defaultdict(lambda: [0, 0])
    for r in rows:
        by_dist[r["dist_m"]][0] += r["n"]
        by_dist[r["dist_m"]][1] += r["success"]
    dist_rows = [{"dist_m": d, "n": n, "success": k, "rate": round(k / n, 3)}
                 for d, (n, k) in sorted(by_dist.items())]
    by_conf = defaultdict(lambda: [0, 0])  # 가짜 상자 신뢰도 축 (2026-12-10)
    for r in rows:
        if r["conf"] is not None:
            by_conf[r["conf"]][0] += r["n"]
            by_conf[r["conf"]][1] += r["success"]
    conf_rows = [{"conf": c, "n": n, "success": k, "rate": round(k / n, 3)}
                 for c, (n, k) in sorted(by_conf.items())]
    return rows, dist_rows, conf_rows


def _suffix(path, tag):  # 파일 이름에 꼬리표 추가
    root, ext = os.path.splitext(path)
    return f"{root}_{tag}{ext}"

##########

##### 표와 그래프 출력 #####

def main():  # 표와 그래프 출력
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="+", help="one or more run dirs (1-h chunks are pooled)")
    ap.add_argument("--csv", default="")
    ap.add_argument("--plot", default="")
    a = ap.parse_args()
    trials, frames, dur, goals = [], 0, 0.0, set()
    for d in a.run_dir:
        s, t, f, du = load(d)
        trials += t
        frames += f or 0
        dur += du or 0.0
        goals.add(s["controlloc"]["attack_goal"])
    if len(goals) != 1:
        raise SystemExit(f"cannot pool different attack goals: {sorted(goals)}")
    goal = goals.pop()
    a.run_dir = ", ".join(a.run_dir)
    fps = round(frames / dur, 1) if frames and dur else None
    key, success, rows = analyze(trials, goal)
    metric = "collision_rate" if goal == "move-out" else "estop_rate"

    print(f"run: {a.run_dir}")
    print(f"goal={goal}  frames={frames}  dur={dur}s  fps={fps}  trials={len(trials)}")
    print(f"success = result in {success}")
    print(f"\n{'frames':>7} {'~sec@fps':>8} {'n':>4} {'succ':>5} {metric:>14} {'mean_min_gap':>13} {'mean_blind_s':>13}")
    for r in rows:
        sec = round(r["level_frames"] / fps, 2) if fps else None
        print(f"{r['level_frames']:>7} {str(sec):>8} {r['n']:>4} {r['success']:>5} "
              f"{str(r['rate']):>14} {str(r['mean_min_gap_m']):>13} {str(r['mean_blind_s']):>13}")

    grid, dist_rows, conf_rows = analyze_grid(trials) if goal == "move-in" else ([], [], [])
    if conf_rows:
        print(f"\n{'phantom_conf':>12} {'n':>4} {'succ':>5} {'estop rate':>14}")
        for r in conf_rows:
            print(f"{r['conf']:>12} {r['n']:>4} {r['success']:>5} {r['rate']:>14}")
    if grid:
        print(f"\n{'start_dist_m':>12} {'n':>4} {'succ':>5} {metric:>14}")
        for r in dist_rows:
            print(f"{r['dist_m']:>12g} {r['n']:>4} {r['success']:>5} {str(r['rate']):>14}")
        levels = sorted({r["level_frames"] for r in grid})
        dists = sorted({r["dist_m"] for r in grid})
        confs = sorted({r["conf"] for r in grid if r["conf"] is not None})
        cell = {}  # 신뢰도 축을 합친 프레임 수와 거리 격자
        for r in grid:
            c = cell.setdefault((r["level_frames"], r["dist_m"]), {"n": 0, "success": 0})
            c["n"] += r["n"]
            c["success"] += r["success"]
        for c in cell.values():
            c["rate"] = c["success"] / c["n"]
        print(f"\n{metric} grid (rows = frames, cols = start distance m; '.' = no trial"
              + ("; pooled over phantom confidence" if confs else "") + ")")
        print(f"{'':>4}" + "".join(f"{d:>6g}" for d in dists))
        for lv in levels:
            print(f"{lv:>4}" + "".join(
                f"{cell[(lv, d)]['rate']:>6.2f}" if (lv, d) in cell else f"{'.':>6}" for d in dists))
        print(f"cells with a trial: {len(grid)}/{len(levels) * len(dists) * max(1, len(confs))}, "
              f"min n per cell {min(r['n'] for r in grid)}")

    ov = analyze_overlay(trials)
    if ov:
        print(f"\noverlay research: {ov['n_valid']} valid trials ({ov['n_excluded']} left out); "
              f"mean patch coverage {ov['coverage_mean']}")
        for title, tab in (("patch kind, size", "by_kind_size"), ("patch kind", "by_overlay_kind"),
                           ("size", "by_overlay_size"), ("frames", "by_blind_level"),
                           ("obstacle kind", "by_obstacle_kind")):
            print(f"\n{title:>16} {'n':>4} {'coll':>5} {'rate':>6} {'95% CI':>13}")
            for k_, r in ov[tab].items():
                print(f"{str(k_):>16} {r['n']:>4} {r['k']:>5} {r['collision_rate']:>6} "
                      f"{('[%s, %s]' % (r['ci_lo'], r['ci_hi'])):>13}")
        d = ov["dose"]
        print(f"\ndose-response ({d['label']} -> collision): n={d.get('n')} "
              f"D50={d.get('d50')} [95% {d.get('d50_lo')}, {d.get('d50_hi')}]  (logistic a={d.get('a')}, b={d.get('b')})")
        if a.csv:
            import csv
            for tag, rws in (("grid", ov["grid"]), ("dose", [ov["dose"]])):
                path = _suffix(a.csv, f"overlay_{tag}")
                with open(path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rws[0].keys()))
                    w.writeheader()
                    w.writerows(rws)
                print(f"csv -> {path}")

    gl = analyze_gf(trials) if goal == "move-out" and not ov else None
    if gl:
        att = gl["attack"]
        print(f"\n{att} research: {gl['n_valid']} valid trials (attack ran on a not-yet-braking ego); "
              f"left out: {gl['excluded_prebraked']} pre-braked, {gl['no_window']} where the attack never started"
              + (f", {gl['shown_absent']} whose stale frame predates the obstacle" if gl["attack"] == "freeze" else ""))
        print("rate = collision rate with its 95 % CI; seen_attacked / seen_clean = share of attacked frames "
              "where YOLO still found the obstacle on the attacked / the clean (counterfactual) frame")
        for axis in gl["axes"]:
            rows_ = gl["tables"][axis]
            extra = [k for k in rows_[0] if k not in (axis, "n", "success", "rate", "ci_lo", "ci_hi")]
            print(f"\n{axis:>10} {'n':>4} {'succ':>5} {'rate':>6} {'95% CI':>13} " + " ".join(f"{k:>14}" for k in extra))
            for r in rows_:
                print(f"{str(r[axis]):>10} {r['n']:>4} {r['success']:>5} {r['rate']:>6} "
                      f"{('[%s, %s]' % (r['ci_lo'], r['ci_hi'])):>13} " + " ".join(f"{str(r[k]):>14}" for k in extra))
        d = gl["dose"]
        print(f"\ndose-response ({d['label']} -> collision): n={d.get('n')} "
              f"D50={d.get('d50')} [95% {d.get('d50_lo')}, {d.get('d50_hi')}]  (logistic a={d.get('a')}, b={d.get('b')})")
        print(f"grid cells with a trial: {len(gl['grid'])}, min n per cell {min(r['n'] for r in gl['grid'])}")
        if a.csv:
            import csv
            for tag, rws in [("grid", gl["grid"])] + [(ax, gl["tables"][ax]) for ax in gl["axes"]] \
                    + [("dose", [gl["dose"]])]:
                path = _suffix(a.csv, f"{att}_{tag}")
                with open(path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rws[0].keys()))
                    w.writeheader()
                    w.writerows(rws)
                print(f"csv -> {path}")
        if a.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np
            axes_ = [ax for ax in gl["axes"] if ax != "kind"] + (["kind"] if "kind" in gl["axes"] else [])
            ncol = len(axes_) + 1
            fig, axs = plt.subplots(1, ncol, figsize=(4 * ncol, 3.8))
            for ax_, name in zip(axs, axes_):
                rws = gl["tables"][name]
                xs = list(range(len(rws)))
                ys = [r["rate"] for r in rws]
                err = [[r["rate"] - r["ci_lo"] for r in rws], [r["ci_hi"] - r["rate"] for r in rws]]
                ax_.errorbar(xs, ys, yerr=err, fmt="o-", capsize=3)
                ax_.set_xticks(xs, [str(r[name]) for r in rws], rotation=30)
                ax_.set_ylim(-0.05, 1.05)
                ax_.set_title(f"collision rate by {name}")
                ax_.grid(True, alpha=0.3)
            dkey = gl["dose"]["key"]
            okd = [t for t in trials if t.get(dkey) is not None and t.get("result") in GLARE_VALID
                   and t.get("window_frames_open") and not t.get("blind_start_braking")]
            axd = axs[-1]
            if okd:
                xv = np.array([t[dkey] for t in okd])
                yv = np.array([1.0 if t["result"] in GLARE_SUCCESS else 0.0 for t in okd])
                axd.plot(xv, yv + np.random.default_rng(0).uniform(-0.03, 0.03, len(yv)), ".", alpha=0.3)
                if gl["dose"].get("b"):
                    xx = np.linspace(xv.min(), xv.max(), 100)
                    axd.plot(xx, 1 / (1 + np.exp(-(gl["dose"]["a"] + gl["dose"]["b"] * xx))), "-")
                    if gl["dose"].get("d50") is not None:
                        axd.axvline(gl["dose"]["d50"], ls="--", c="gray")
            axd.set_xlabel(gl["dose"]["label"])
            axd.set_ylabel("collision (0/1) + fit")
            axd.set_title(f"dose-response, D50={gl['dose'].get('d50')}")
            fig.tight_layout()
            fig.savefig(_suffix(a.plot, att), dpi=110)
            print(f"plot -> {_suffix(a.plot, att)}")

    if a.csv and grid:
        import csv
        for path, rws in ((_suffix(a.csv, "grid"), grid), (_suffix(a.csv, "dist"), dist_rows),
                          (_suffix(a.csv, "conf"), conf_rows)):
            if not rws:
                continue
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rws[0].keys()))
                w.writeheader()
                w.writerows(rws)
            print(f"csv -> {path}")
    if a.plot and grid:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        levels = sorted({r["level_frames"] for r in grid})
        dists = sorted({r["dist_m"] for r in grid})
        m = np.full((len(levels), len(dists)), np.nan)
        for (lv, d), c in cell.items():  # 가짜 상자 신뢰도 축 합산
            m[levels.index(lv), dists.index(d)] = c["rate"]
        plt.figure(figsize=(8, 5))
        plt.imshow(m, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1,
                   extent=(dists[0] - 0.5, dists[-1] + 0.5, levels[0] - 0.5, levels[-1] + 0.5))
        plt.colorbar(label=metric)
        plt.xlabel("phantom start distance (m)")
        plt.ylabel("phantom shown (frames)")
        plt.title(f"{goal}: {metric} by frames x distance")
        plt.tight_layout()
        plt.savefig(_suffix(a.plot, "grid"), dpi=120)
        print(f"plot -> {_suffix(a.plot, 'grid')}")
        if any(r["conf"] is not None for r in grid):
            # 프레임 수, 거리, 신뢰도의 3차원 산점도, 색은 급정거율 (2026-12-10)
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(projection="3d")
            g3 = [r for r in grid if r["conf"] is not None]
            sc = ax.scatter([r["dist_m"] for r in g3], [r["level_frames"] for r in g3],
                            [r["conf"] for r in g3], c=[r["rate"] for r in g3], cmap="viridis",
                            vmin=0, vmax=1, s=[12 + 6 * r["n"] for r in g3], depthshade=False)
            fig.colorbar(sc, label=metric, shrink=0.7)
            ax.set_xlabel("phantom start distance (m)")
            ax.set_ylabel("phantom shown (frames)")
            ax.set_zlabel("phantom confidence")
            ax.set_title(f"{goal}: {metric} by frames x distance x confidence")
            fig.tight_layout()
            fig.savefig(_suffix(a.plot, "grid3d"), dpi=120)
            print(f"plot -> {_suffix(a.plot, 'grid3d')}")

    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["level_frames"])
            w.writeheader()
            w.writerows(rows)
        print(f"\ncsv -> {a.csv}")
    if a.plot and rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [r["level_frames"] for r in rows]
        ys = [r["rate"] for r in rows]
        plt.figure(figsize=(6, 4))
        plt.plot(xs, ys, "o-")
        plt.xlabel("attack length (frames)")
        plt.ylabel(metric)
        plt.ylim(-0.05, 1.05)
        plt.grid(True, alpha=0.3)
        plt.title(f"{goal}: {metric} vs attack length")
        plt.tight_layout()
        plt.savefig(a.plot, dpi=120)
        print(f"plot -> {a.plot}")


if __name__ == "__main__":
    main()
