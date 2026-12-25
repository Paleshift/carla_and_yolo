##### 공동 연구자 작성 코드 #####
##### 연구 단계: 감마 실험 그림 #####

# Figures for the gamma IDS analysis. Usage: python plots.py <out_dir from quantify.py>

##### 기본 라이브러리 #####
import sys

##### 외부 라이브러리 #####
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

OUT = sys.argv[1]
for f in ("NanumGothic", "NanumSquare", "Noto Sans CJK KR", "Noto Sans CJK TC", "Noto Sans CJK JP", "Malgun Gothic"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#666666",
                     "text.color": "#191919", "font.size": 10, "axes.unicode_minus": False})
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# 1. collision rate per contrast group vs normal ------------------------------------------------
t = pd.read_csv(f"{OUT}/trial_by_bin.csv")
base = t[t.group == "normal"].iloc[0]
g = t[t.group != "normal"]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
x = range(len(g))
ax.bar(x, g.rate * 100, width=0.6, color=BLUE, zorder=2)
ax.errorbar(x, g.rate * 100, yerr=[(g.rate - g.ci_lo) * 100, (g.ci_hi - g.rate) * 100], fmt="none",
            ecolor="#191919", elinewidth=1, capsize=3, zorder=3)
ax.axhline(base.rate * 100, color=GRAY, ls="--", lw=1.2, zorder=1)
ax.text(len(g) - 0.62, base.rate * 100 + 0.5, f"normal(공격 없음) {base.rate * 100:.1f} %", ha="left", color=GRAY, fontsize=8)
ax.set_xlim(-0.5, len(g) + 0.4)
for i, r in enumerate(g.itertuples()):
    ax.text(i, r.ci_hi * 100 + 0.8, f"{r.rate * 100:.1f} %\n({r.coll}/{r.n})", ha="center", fontsize=8)
ax.set_xticks(list(x), g.group)
ax.set_xlabel("대비(contrast) 구간 — 감마 3.0 고정, 낮을수록 화면이 흐림")
ax.set_ylabel("충돌률 (%)")
ax.set_ylim(0, 36)
ax.set_title("감마 실험: 대비 구간별 장애물 충돌률 (95 % 신뢰구간, 12시간 1,699회)", fontsize=10, loc="left")
ax.grid(axis="y", color="#e6e6e6", zorder=0)
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_collision_by_contrast.png", dpi=160)

# 2. suppression heatmap contrast x distance ---------------------------------------------------------
s = pd.read_csv(f"{OUT}/suppression_bin_x_dist.csv", index_col=0)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("seq", SEQ)
v = s.clip(lower=0).values
im = ax.imshow(v, cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i in range(v.shape[0]):
    for j in range(v.shape[1]):
        ax.text(j, i, f"{max(0.0, s.values[i, j]) * 100:.0f} %", ha="center", va="center", fontsize=9,
                color="#ffffff" if v[i, j] > 0.45 else "#191919")
ax.set_xticks(range(s.shape[1]), [c + " m" for c in s.columns])
ax.set_yticks(range(s.shape[0]), s.index)
ax.set_xlabel("장애물까지 실제 거리")
ax.set_ylabel("대비 구간")
ax.set_title("장애물 탐지 억제율 (공격 화면 vs 같은 순간의 원래 화면, IoU ≥ 0.3)", fontsize=10, loc="left")
for sp in ax.spines.values():
    sp.set_visible(False)
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_suppression_heatmap.png", dpi=160)

# 3. per-contrast separability of the two complementary image features -------------------------------
fa = pd.read_csv(f"{OUT}/feature_auc.csv").set_index("feature")
cols = [c for c in fa.columns if c.startswith("auc_0") or c.startswith("auc_1")]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
lab = [c[4:] for c in cols]
for feat, col, name in (("luma_std", BLUE, "luma_std (화면 대비)"), ("luma_mean", ORANGE, "luma_mean (화면 밝기)")):
    sep = [abs(fa.loc[feat, c] - 0.5) * 2 for c in cols]
    ax.plot(lab, sep, color=col, lw=2, marker="o", ms=7, mec="#ffffff", mew=2)
    ax.text(len(lab) - 1 + 0.08, sep[-1], name, color="#191919", va="center", fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_xlim(-0.3, len(lab) + 1.4)
ax.set_xlabel("대비 구간")
ax.set_ylabel("구별력  |AUC − 0.5| × 2")
ax.set_title("두 화면 특징이 서로 다른 대비 구간을 맡음 (음성 = normal 접근 프레임)", fontsize=10, loc="left")
ax.grid(axis="y", color="#e6e6e6")
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_feature_complement.png", dpi=160)
print("ok")
