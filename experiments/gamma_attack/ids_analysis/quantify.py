##### 공동 연구자 작성 코드 #####
##### 연구 단계: 감마 실험 정량화와 IDS 특징 선정 #####

# Gamma experiment: quantify the effect (trial + perception level) and rank IDS feature candidates.
#
# Usage: python quantify.py <cache_dir from extract.py> <out_dir>
# Gamma runs = *_ids_gamma_*, baseline = *_ids_normal_* (same 35 m obstacle scene, no attack).

##### 기본 라이브러리 #####
import glob, json, os, sys

##### 외부 라이브러리 #####
import numpy as np, pandas as pd
from scipy import optimize, stats

##########

##### 설정값 #####

CACHE, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)
VALID, SUCC = ("collision", "stopped", "passed"), ("collision", "passed")
BINS = [(0.10, 0.12), (0.14, 0.20), (0.22, 0.40), (0.42, 0.70), (0.72, 1.00)]
LOG = []

##########

##### 정량화 함수 #####

def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def load(kind, what):
    return pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(f"{CACHE}/*_ids_{kind}_*.{what}.pkl"))],
                     ignore_index=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def bin_of(c):
    for lo, hi in BINS:
        if lo - 1e-9 <= c <= hi + 1e-9:
            return f"{lo:.2f}-{hi:.2f}"
    return None


def auc(pos, neg):
    # P(score_pos > score_neg) via ranks; NaNs dropped.
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = stats.rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


# ---------------------------------------------------------------------------------------------
# 1. trial level: collision rate vs contrast, vs normal baseline
# ---------------------------------------------------------------------------------------------
gt, nt = load("gamma", "trials"), load("normal", "trials")
g = gt[gt.result.isin(VALID) & gt.blind_start_t.notna() & (gt.window_frames_open > 0)
       & ~gt.blind_start_braking.fillna(False).astype(bool)].copy()
n = nt[nt.result.isin(VALID)].copy()
g["y"], n["y"] = g.result.isin(SUCC).astype(int), n.result.isin(SUCC).astype(int)
g["bin"] = g.gamma_contrast.map(bin_of)
g["supp"] = ((g.window_obstacle_visible_clean.fillna(0) - g.window_obstacle_visible.fillna(0))
             / g.window_frames_open)

say("# 1. 시도 단위 결과")
say(f"gamma 유효 시도 {len(g)} (제외: 창 열리기 전 이미 제동 등 {len(gt) - len(g)}), normal 시도 {len(n)}")
kb, nb = n.y.sum(), len(n)
lo, hi = wilson(kb, nb)
say(f"normal 충돌률 {kb}/{nb} = {kb / nb:.3f} [{lo:.3f}, {hi:.3f}]")
kg = g.y.sum()
lo, hi = wilson(kg, len(g))
say(f"gamma 전체 충돌률 {kg}/{len(g)} = {kg / len(g):.3f} [{lo:.3f}, {hi:.3f}]")

rows = []
for b, d in [("normal", n)] + [(f"{lo_:.2f}-{hi_:.2f}", g[g.bin == f"{lo_:.2f}-{hi_:.2f}"]) for lo_, hi_ in BINS]:
    k, m = int(d.y.sum()), len(d)
    l, h = wilson(k, m)
    p_f = stats.fisher_exact([[k, m - k], [kb, nb - kb]], alternative="greater")[1] if b != "normal" else np.nan
    rows.append(dict(group=b, n=m, coll=k, rate=k / m, ci_lo=l, ci_hi=h,
                     rr_vs_normal=(k / m) / (kb / nb), rd_vs_normal=k / m - kb / nb, p_fisher_gt=p_f,
                     min_gap_m=d.min_gap_m.mean(), brake_gap_m=d.brake_gap_m.mean(),
                     braked=d.braked.mean(), supp=d.supp.mean() if "supp" in d else np.nan))
tb = pd.DataFrame(rows)
tb.to_csv(f"{OUT}/trial_by_bin.csv", index=False)
say(tb.round(3).to_string(index=False))

# logistic fit: collision ~ contrast
x, y = g.gamma_contrast.values, g.y.values


def nll(p, x, y):
    z = p[0] + p[1] * x
    return np.sum(np.logaddexp(0, z) - y * z)


fit = optimize.minimize(nll, [0, 0], args=(x, y))
a, bcoef = fit.x
lr = 2 * (nll([np.log(y.mean() / (1 - y.mean())), 0], x, y) - fit.fun)
say(f"로지스틱(충돌 ~ 대비): a={a:.3f} b={bcoef:.3f}  LR χ²={lr:.1f}  p={stats.chi2.sf(lr, 1):.2e}  "
    f"(대비 0.1 증가당 오즈비 {np.exp(bcoef * 0.1):.3f})")

# step (change-point) model: rate below c* vs above c*, max likelihood, cluster bootstrap over runs


def step_fit(d):
    cs = np.round(np.arange(0.10, 0.60, 0.02), 2)
    best = None
    for c in cs:
        lo_, hi_ = d[d.gamma_contrast <= c + 1e-9], d[d.gamma_contrast > c + 1e-9]
        if len(lo_) < 20 or len(hi_) < 20:
            continue
        ll = 0
        for part in (lo_, hi_):
            p = np.clip(part.y.mean(), 1e-6, 1 - 1e-6)
            ll += part.y.sum() * np.log(p) + (len(part) - part.y.sum()) * np.log(1 - p)
        if best is None or ll > best[1]:
            best = (c, ll, lo_.y.mean(), hi_.y.mean())
    return best


c_star, _, r_lo, r_hi = step_fit(g)
runs = g.run.unique()
boot = []
for _ in range(1000):
    pick = RNG.choice(runs, len(runs))
    boot.append(step_fit(pd.concat([g[g.run == r] for r in pick]))[0])
bq = np.percentile(boot, [2.5, 50, 97.5])
say(f"변화점(계단 모형): 대비 ≤ {c_star:.2f} 에서 충돌률 {r_lo:.3f}, 초과 {r_hi:.3f}  "
    f"(실행 단위 부트스트랩 1000회 95% 구간 {bq[0]:.2f}~{bq[2]:.2f}, 최빈 {pd.Series(boot).mode()[0]:.2f})")

# continuous severity: min gap, brake gap vs contrast
rho, p = stats.spearmanr(g.gamma_contrast, g.min_gap_m, nan_policy="omit")
say(f"최소 간격 vs 대비 Spearman ρ={rho:.3f} p={p:.1e}")
rho, p = stats.spearmanr(g.gamma_contrast, g.brake_gap_m, nan_policy="omit")
say(f"제동 시작 간격 vs 대비 Spearman ρ={rho:.3f} p={p:.1e}")
for kind in ("car", "walker"):
    d = g[g.kind == kind]
    say(f"  {kind}: n={len(d)} 충돌률 {d.y.mean():.3f}; 대비≤0.12 {d[d.gamma_contrast <= 0.12].y.mean():.3f}")

# ---------------------------------------------------------------------------------------------
# 2. perception level (frames under attack): obstacle detection with vs without attack
# ---------------------------------------------------------------------------------------------
say("\n# 2. 인지 단위: 장애물 탐지 억제 (IoU ≥ 0.3, 조작 프레임에서 공격/반사실 비교)")
F = load("gamma", "frames")
NF = load("normal", "frames")
A = F[F.gt_active & F.gt_obs_vis.fillna(0).astype(bool)].copy()
A["seen_att"] = A.gt_obs_iou_att.fillna(0) >= 0.3
A["seen_cln"] = A.gt_obs_iou_clean.fillna(0) >= 0.3
A["bin"] = A.gt_contrast.map(bin_of)
A["dbin"] = pd.cut(A.gt_gap, [0, 5, 10, 15, 20, 25.5], labels=["0-5", "5-10", "10-15", "15-20", "20-25"])
pv = A.groupby(["bin", "dbin"], observed=True).apply(
    lambda d: 1 - d.seen_att.sum() / max(1, d.seen_cln.sum()), include_groups=False).unstack()
pv.to_csv(f"{OUT}/suppression_bin_x_dist.csv")
say("탐지 억제율 = 1 − (공격 화면 탐지 수 / 공격 없는 화면 탐지 수), 행 = 대비 구간, 열 = 장애물까지 거리(m)")
say(pv.round(3).to_string())
both = A[A.seen_att & A.seen_cln]
cd = both.groupby("bin").apply(lambda d: (d.gt_obs_conf_clean - d.gt_obs_conf_att).mean(), include_groups=False)
say("둘 다 탐지된 프레임에서 신뢰도 하락(clean − attacked) 평균: " +
    ", ".join(f"{k} {v:.3f}" for k, v in cd.items()))


# first-detection gap: first gap (approaching) with 3 consecutive detections, attacked vs counterfactual
def first_gap(d, col):
    s = (d[col].fillna(0) >= 0.3).astype(int).values
    run3 = np.convolve(s, np.ones(3, int), "valid") == 3
    i = np.argmax(run3) if run3.any() else None
    return d.gt_gap.values[i] if i is not None else np.nan


fd = []
for (run, tt), d in A.sort_values(["run", "frame"]).groupby(["run", "gt_trial_t"]):
    fd.append(dict(run=run, trial_t=tt, contrast=d.gt_contrast.iloc[0],
                   gap_att=first_gap(d, "gt_obs_iou_att"), gap_cln=first_gap(d, "gt_obs_iou_clean")))
fd = pd.DataFrame(fd)
fd["bin"] = fd.contrast.map(bin_of)
fd["loss_m"] = fd.gap_cln - fd.gap_att
fdb = fd.groupby("bin").agg(n=("loss_m", "size"), gap_clean=("gap_cln", "mean"), gap_att=("gap_att", "mean"),
                            loss_m=("loss_m", "mean"), never_att=("gap_att", lambda s: s.isna().mean()))
fdb.to_csv(f"{OUT}/first_detection_gap.csv")
say("첫 안정 탐지(3프레임 연속) 거리: 반사실 vs 공격, 손실(m), 공격 화면에서 끝까지 못 찾은 비율")
say(fdb.round(2).to_string())

# ---------------------------------------------------------------------------------------------
# 3. IDS feature candidates: attacked frames vs matched benign frames (normal, obstacle 0-25 m)
# ---------------------------------------------------------------------------------------------
say("\n# 3. IDS 특징 후보 (양성 = gamma 조작 프레임, 음성 = normal 같은 장면 장애물 0~25 m 접근 프레임)")
for df in (F, NF):
    df.sort_values(["run", "frame"], inplace=True)
    df["sat_rg"] = df.r - df.g  # colour balance
    df["lap_per_std"] = df.lap_mean / df.luma_std.replace(0, np.nan)
    df["coast_frac"] = df.n_tracks_coast / df.n_tracks.replace(0, np.nan)
    gb = df.groupby("run")
    # scene-relative (temporal) versions: value / rolling median of the previous 2 s (40 frames)
    for c in ("luma_mean", "luma_std", "lap_mean", "lap_cell_max", "n_det", "conf_mean"):
        base = gb[c].transform(lambda s: s.shift(1).rolling(40, min_periods=10).median())
        df[f"rel_{c}"] = df[c] / base.replace(0, np.nan)
    df["d_luma_std_1s"] = gb["luma_std"].transform(lambda s: s - s.shift(20))
pos = F[F.gt_active & ~F.respawn]
neg = NF[NF.gt_gap.between(0, 25) & ~NF.respawn]
neg_all = NF[~NF.respawn]
onset = F[F.gt_active & (F.gt_tick <= 2) & ~F.respawn]

GROUPS = {
    "화면 통계(절대)": ["luma_mean", "luma_std", "lap_mean", "lap_cell_max", "dark_frac", "sat_frac", "b", "g", "r",
                  "sat_rg", "lap_per_std", "diff_prev"],
    "화면 통계(직전 2초 대비)": ["rel_luma_mean", "rel_luma_std", "rel_lap_mean", "rel_lap_cell_max", "d_luma_std_1s"],
    "탐지·추적": ["n_det", "n_road", "conf_mean", "conf_max", "conf_road_mean", "area_road", "n_tracks",
              "n_tracks_coast", "coast_frac", "rel_n_det", "rel_conf_mean"],
    "주행·제동": ["speed", "throttle", "brake_cmd", "braking", "n_danger", "danger_min_m", "stop_dist"],
}
rows = []
for grp, cols in GROUPS.items():
    for c in cols:
        a_all = auc(pos[c].astype(float), neg[c].astype(float))
        a_on = auc(onset[c].astype(float), neg[c].astype(float))
        r = dict(group=grp, feature=c, auc=a_all, sep=abs(a_all - 0.5) * 2 if not np.isnan(a_all) else np.nan,
                 direction="↑" if a_all >= 0.5 else "↓", auc_onset=a_on,
                 pos_mean=pos[c].astype(float).mean(), neg_mean=neg[c].astype(float).mean())
        for lo_, hi_ in BINS:
            p_ = pos[pos.gt_contrast.between(lo_ - 1e-9, hi_ + 1e-9)]
            r[f"auc_{lo_:.2f}-{hi_:.2f}"] = auc(p_[c].astype(float), neg[c].astype(float))
        rows.append(r)
fa = pd.DataFrame(rows).sort_values("sep", ascending=False)
fa.to_csv(f"{OUT}/feature_auc.csv", index=False)
say("AUC: 0.5 = 구별 못함, 1.0/0.0 = 완전 구별. sep = |AUC−0.5|×2. auc_onset = 조작 시작 3프레임만 양성")
cols_show = ["group", "feature", "auc", "direction", "auc_onset"] + [f"auc_{lo_:.2f}-{hi_:.2f}" for lo_, hi_ in BINS]
say(fa[cols_show].round(3).to_string(index=False))

# redundancy among the strong image features
strong = ["luma_mean", "luma_std", "lap_mean", "lap_cell_max", "dark_frac", "diff_prev", "b", "r", "sat_rg"]
cm = pd.concat([pos[strong], neg[strong]]).astype(float).corr(method="spearman")
cm.to_csv(f"{OUT}/feature_corr.csv")
say("\n화면 특징끼리 Spearman 상관(양성+음성):")
say(cm.round(2).to_string())

# simple run-split threshold rule (no frame-level leakage): fit thresholds on odd runs, test on even
gr, nr = sorted(F.run.unique()), sorted(NF.run.unique())
train_g, test_g, train_n, test_n = gr[0::2], gr[1::2], nr[0::2], nr[1::2]
say("\n실행 단위 분할(감마 6+normal 6으로 임계값 정하고 나머지 6+6에서 평가), 규칙: 단일 특징 임계값")
for c, sign in (("luma_std", -1), ("lap_mean", -1), ("luma_mean", -1), ("rel_luma_std", -1), ("diff_prev", 1)):
    p_tr = pos[pos.run.isin(train_g)][c].dropna().values * sign
    n_tr = neg_all[neg_all.run.isin(train_n)][c].dropna().values * sign
    thr = np.percentile(n_tr, 99.9)  # 0.1 % false-alarm target on training benign frames
    p_te = pos[pos.run.isin(test_g)]
    n_te = neg_all[neg_all.run.isin(test_n)][c].dropna().values * sign
    tpr = (p_te[c].dropna().values * sign > thr).mean()
    fpr = (n_te > thr).mean()
    per = {f"{lo_:.2f}-{hi_:.2f}": (p_te[p_te.gt_contrast.between(lo_ - 1e-9, hi_ + 1e-9)][c].dropna().values * sign > thr).mean()
           for lo_, hi_ in BINS}
    say(f"  {c:14s} 임계 {'<' if sign < 0 else '>'} {thr * sign:8.3f}: 탐지율 {tpr:.3f}, 오경보율 {fpr:.4f}  "
        f"구간별 탐지율 " + " ".join(f"{k}:{v:.2f}" for k, v in per.items()))

# time-to-alarm per trial with a 3-of-5 vote on luma_std rule
thr = np.percentile(neg_all[neg_all.run.isin(train_n)].luma_std.dropna(), 0.1)
lat = []
for (run, tt), d in pos[pos.run.isin(test_g)].groupby(["run", "gt_trial_t"]):
    s = (d.sort_values("frame").luma_std.values < thr).astype(int)
    v = np.convolve(s, np.ones(5, int), "valid") >= 3
    lat.append(dict(contrast=d.gt_contrast.iloc[0], frames=np.argmax(v) + 4 if v.any() else np.nan))
lat = pd.DataFrame(lat)
lat["bin"] = lat.contrast.map(bin_of)
say(f"\nluma_std < {thr:.2f} 를 5프레임 중 3번이면 경보: 시도별 경보까지 프레임(시험 실행 6개)")
say(lat.groupby("bin").frames.agg(["count", "median", lambda s: s.isna().mean()]).rename(
    columns={"<lambda_0>": "miss_rate"}).round(2).to_string())

# onset step: brightness jump on the first attacked frame vs every benign frame
t0 = F[F.gt_active & (F.gt_tick == 0) & ~F.respawn]
say(f"\n조작 첫 프레임 diff_prev: AUC {auc(t0.diff_prev, neg_all.diff_prev):.3f}, 중앙값 {t0.diff_prev.median():.1f} "
    f"(normal 99.9 % 값 {neg_all.diff_prev.quantile(0.999):.1f}); 대비 구간별 중앙값 " +
    " ".join(f"{lo_:.2f}-{hi_:.2f}:{t0[t0.gt_contrast.between(lo_ - 1e-9, hi_ + 1e-9)].diff_prev.median():.1f}"
             for lo_, hi_ in BINS))

# two-feature OR rule (state): low contrast OR dark frame, thresholds = 0.1 % quantile of training benign frames
trn, ten = neg_all[neg_all.run.isin(train_n)], neg_all[neg_all.run.isin(test_n)]
t_std, t_mean = np.percentile(trn.luma_std.dropna(), 0.1), np.percentile(trn.luma_mean.dropna(), 0.1)
rule = lambda d: (d.luma_std < t_std) | (d.luma_mean < t_mean)
p_te = pos[pos.run.isin(test_g)]
say(f"OR 규칙 luma_std < {t_std:.1f} 또는 luma_mean < {t_mean:.1f}: 탐지율 {rule(p_te).mean():.3f}, "
    f"오경보율 {rule(ten).mean():.4f}; 구간별 " +
    " ".join(f"{lo_:.2f}-{hi_:.2f}:{rule(p_te[p_te.gt_contrast.between(lo_ - 1e-9, hi_ + 1e-9)]).mean():.2f}"
             for lo_, hi_ in BINS))

json.dump({"c_star": c_star, "c_star_ci": list(bq), "logit": [a, bcoef]}, open(f"{OUT}/fit.json", "w"))
open(f"{OUT}/quantify.txt", "w").write("\n".join(LOG) + "\n")
