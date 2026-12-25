##### 공동 연구자 작성 코드 #####
##### 연구 단계: 공격별 트리 분류기 IDS #####

# 공격별 탐지기 7개(HistGradientBoosting) + 경보 유지 + 검증으로 고른 문턱값.
#
#     python ids_dataset/runner.py <이 폴더>/ids.py --split val --fold 0
#
# - 특징: features.py의 인과 특징 32개 중 공격마다 고른 것(x만 사용, respawn에서 초기화).
# - fit: 넘겨받은 학습 실행 안에서 묶음(fold)별 교차 예측(OOF)을 만들고, 그 점수로
#   탐지기마다 [m-of-w 지속, 경보 유지 h프레임, 문턱값]을 공격 7종 F1 평균이 가장 높게 고른 뒤,
#   학습 실행 전체로 다시 학습한다. 테스트 · 검증 실행은 보지 않는다.
# - step: 트리를 numpy로 직접 계산(프레임당 sklearn 호출은 테스트에 약 10시간이 걸려서).

##### 기본 라이브러리 #####
import os
import sys
from collections import deque

##### 외부 라이브러리 #####
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

##### 프로젝트 모듈 #####
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import F, FEATS, State, frame_feats

##########

##### 설정값 #####

CACHE = os.path.join(HERE, "cache")
CLASSES = ("normal", "move_in", "move_out", "overlay", "gamma", "glare", "freeze_hold", "freeze_delay")
DET = {  # 탐지기(=공격 클래스) -> 특징. 속도는 설계 착시라 overlay에만(장애물 앞에서 안 멈춤)
    "move_in": ["new_near", "new_near_dist", "n_det", "d_ntracks"],
    "move_out": ["lat_run", "steer_abs"],
    "overlay": ["front_conf", "conf_drop_1s", "front_trk_score", "miss_05", "flicker_05", "since_vanish",
                "vanish_dist", "front_dist", "speed", "seen_run", "seen_before_vanish", "n_lane"],
    "gamma": ["luma_mean", "luma_std", "dp_max10", "n_det", "n_tracks"],
    "glare": ["sat_frac", "sat_mean5", "n_tracks", "dtr_min10"],
    "freeze_hold": ["dp0", "dp0_run", "same_det", "dp", "dp_max10", "dtr_min10"],
    "freeze_delay": ["dp", "dp_max3", "h_ratio", "hr_min3", "d_ntracks"],
}
CONF = {"speed", "front_conf", "conf_drop_1s", "front_trk_score"}  # move_in 주입 박스는 신뢰도가 0.1 단위 고정값(실험 코드 흔적)
DET = {d: DET[d] if d == "overlay" else [f for f in FEATS if f not in CONF] for d in DET}  # overlay 외: 위 4개 뺀 전체
ONSET = {"freeze_delay": 3}  # 지연 재생은 시작 3프레임만 양성(그 뒤 재생 프레임은 정상 화면과 같음)
TRANSFORMS = [(w, m, h) for w, m in ((1, 1), (3, 2), (5, 3)) for h in (0, 8, 25, 50)]
QS = 1 - np.logspace(-5, np.log10(0.5), 80)  # 문턱값 후보 = 점수 분위수
N_NEG, N_POS, SEED = 500_000, 200_000, 0

##########

##### 학습과 판정 #####

def load_run(run):
    # 실행 하나의 특징. 캐시가 없으면 frames()의 x로 계산해 저장(step과 같은 코드).
    p = os.path.join(CACHE, run["run"] + ".npz")
    if not os.path.exists(p):
        from ids_dataset.load import frames
        s, X, act, resp = State(), [], [], []
        for x, y in frames(run):
            if x["respawn"]:
                s = State()
            X.append(frame_feats(x, s)); act.append(y["active"]); resp.append(x["respawn"])
        os.makedirs(CACHE, exist_ok=True)
        np.savez(p, X=np.array(X, dtype=np.float32), active=np.array(act), respawn=np.array(resp))
    d = np.load(p)
    return d["X"], d["active"], d["respawn"]


def model():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, max_depth=8,
                                          min_samples_leaf=40, early_stopping=False, random_state=SEED)


def shifted(a, seg, j, fill):
    # a[t-j] (같은 구간일 때만, 아니면 fill) — step의 deque와 같은 경계 처리
    if j == 0:
        return a
    out = np.full_like(a, fill)
    out[j:] = np.where(seg[j:] == seg[:-j], a[:-j], fill)
    return out


def effective(raw, seg, w, m, h):
    # 최근 w프레임 중 m번째로 큰 점수(m-of-w 지속), 그 값의 최근 h+1프레임 최댓값(경보 유지)
    p = raw if w == 1 else -np.sort(-np.stack([shifted(raw, seg, j, -np.inf) for j in range(w)]), axis=0)[m - 1]
    e = p.copy()
    for j in range(1, h + 1):
        np.maximum(e, shifted(p, seg, j, -np.inf), out=e)
    return e


def mean_f1(cnt):
    # cnt[..., g] (g = 클래스*2 + 조작여부) 경보 수, tot[g] 프레임 수 -> 공격 7종 F1 평균
    f = 0
    for c in range(1, 8):
        tp = cnt[..., 2 * c + 1]
        fp = cnt[..., 2 * c] + cnt[..., 0]
        fn = mean_f1.tot[2 * c + 1] - tp
        f = f + 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return f / 7


def tune(raw, seg, grp, valid):
    # 탐지기별 (변환, 문턱값)을 좌표 하강으로 고름. OR 경보의 공격 7종 F1 평균 최대화.
    names = list(raw)
    mean_f1.tot = np.bincount(grp[valid], minlength=16)
    choice = {d: None for d in names}  # None = 끔
    alerts = {d: np.zeros(valid.sum(), bool) for d in names}
    best = 0.0
    for sweep in range(3):
        changed = False
        for d in names:
            base = np.zeros(valid.sum(), bool)
            for o in names:
                if o != d:
                    base |= alerts[o]
            g = grp[valid]
            base_cnt = np.bincount(g[base], minlength=16)
            cand = (mean_f1(base_cnt), None, None)  # 이 탐지기를 끄는 경우
            for t in TRANSFORMS:
                e = effective(raw[d], seg, *t)[valid]
                th = np.unique(np.quantile(e[np.isfinite(e)], QS))
                k = np.searchsorted(th, e[~base], side="right")  # 문턱 i에서 경보 <=> i < k
                L = len(th) + 1
                h = np.bincount(g[~base] * L + k, minlength=16 * L).reshape(16, L)
                above = np.cumsum(h[:, ::-1], axis=1)[:, ::-1][:, 1:]  # above[g, i] = k > i 인 수
                scores = mean_f1(base_cnt[None, :] + above.T)
                i = int(np.argmax(scores))
                if scores[i] > cand[0] + 1e-9:
                    cand = (scores[i], t, float(th[i]))
            new = None if cand[1] is None else (cand[1], cand[2])
            if new != choice[d]:
                changed = True
            choice[d] = new
            alerts[d] = (np.zeros(valid.sum(), bool) if new is None
                         else effective(raw[d], seg, *new[0])[valid] >= new[1])
            best = cand[0]
        print(f"  조정 {sweep + 1}회차: 공격 7종 F1 평균(OOF) {best:.4f}", flush=True)
        if not changed:
            break
    return choice, best


class IDS:
    def fit(self, train_runs):
        Xs, act, resp, cls, seg, fold = [], [], [], [], [], []
        n_seg = 0
        for r in train_runs:
            X, a, rs = load_run(r)
            Xs.append(X); act.append(a); resp.append(rs)
            cls.append(np.full(len(a), CLASSES.index(r["cls"]), np.int8))
            fold.append(np.full(len(a), int(r["fold"]), np.int8))
            s = np.cumsum(rs) + n_seg + 1  # 실행 시작 · respawn마다 새 구간
            seg.append(s); n_seg = int(s[-1]) + 1
        X = np.concatenate(Xs); act = np.concatenate(act); resp = np.concatenate(resp)
        cls = np.concatenate(cls); seg = np.concatenate(seg); fold = np.concatenate(fold)
        assert np.isfinite(X).all()
        # 조작 구간 안에서 몇 번째 프레임인지(지연 재생 양성 고르기용, y["active"]에서만 계산)
        onset = np.zeros(len(act), np.int32)
        for i in np.flatnonzero(act):
            onset[i] = onset[i - 1] + 1 if i and act[i - 1] and seg[i] == seg[i - 1] else 1
        rng = np.random.default_rng(SEED)
        neg_all = np.flatnonzero(~act & ~resp)
        neg = np.sort(rng.choice(neg_all, min(N_NEG, len(neg_all)), replace=False))
        rows = {}
        for d in DET:
            pos = np.flatnonzero(act & ~resp & (cls == CLASSES.index(d)) & (onset <= ONSET.get(d, 10 ** 9)))
            if len(pos) > N_POS:
                pos = np.sort(rng.choice(pos, N_POS, replace=False))
            rows[d] = (pos, neg)

        folds = sorted(set(fold.tolist()))
        raw = {d: np.zeros(len(act), np.float32) for d in DET}
        for k in folds:  # 묶음 k를 빼고 학습 -> 묶음 k 예측(OOF)
            hold = fold == k
            for d, cols in DET.items():
                pos, ng = rows[d]
                idx = np.concatenate([pos[~hold[pos]], ng[~hold[ng]]])
                y = np.concatenate([np.ones((~hold[pos]).sum()), np.zeros((~hold[ng]).sum())])
                c = [F[f] for f in cols]
                m = model().fit(X[idx][:, c], y)
                raw[d][hold] = m.decision_function(X[hold][:, c])
            print(f"  OOF 묶음 {k} 끝", flush=True)
        valid = ~resp
        grp = cls.astype(np.int32) * 2 + act
        self.choice, self.oof_score = tune(raw, seg, grp, valid)
        print("  선택:", self.choice, flush=True)

        self.models = {}
        for d, cols in DET.items():
            if self.choice[d] is None:
                continue
            pos, ng = rows[d]
            idx = np.concatenate([pos, ng])
            y = np.concatenate([np.ones(len(pos)), np.zeros(len(ng))])
            c = [F[f] for f in cols]
            self.models[d] = model().fit(X[idx][:, c], y)
        self._compile()
        # 자체 확인: numpy 트리 계산 == sklearn
        sample = X[rng.choice(len(X), 2000, replace=False)].astype(np.float64)
        for i, d in enumerate(self.on):
            ref = self.models[d].decision_function(sample[:, [F[f] for f in DET[d]]])
            mine = np.array([self._raw(v)[i] for v in sample])
            assert np.allclose(ref, mine, atol=1e-6), d
        self.reset()

    def _compile(self):
        # 켜진 탐지기의 모든 트리를 한 배열로 합침. 특징 번호는 32개 전체 벡터 기준.
        self.on = list(self.models)
        feat, thr, left, right, val, roots, owner, base = [], [], [], [], [], [], [], []
        off = 0
        for i, d in enumerate(self.on):
            m = self.models[d]
            cmap = np.array([F[f] for f in DET[d]])
            base.append(float(np.ravel(m._baseline_prediction)[0]))
            for (tree,) in m._predictors:
                nd = tree.nodes
                n = len(nd)
                ids = np.arange(n) + off
                leaf = nd["is_leaf"].astype(bool)
                feat.append(np.where(leaf, 0, cmap[nd["feature_idx"]]))
                thr.append(nd["num_threshold"])
                left.append(np.where(leaf, ids, nd["left"] + off))
                right.append(np.where(leaf, ids, nd["right"] + off))
                val.append(nd["value"])
                roots.append(off); owner.append(i)
                off += n
        self.t_feat, self.t_thr = np.concatenate(feat), np.concatenate(thr)
        self.t_left, self.t_right = np.concatenate(left), np.concatenate(right)
        self.t_val = np.concatenate(val)
        self.t_roots, self.t_owner = np.array(roots), np.array(owner)
        self.t_base = np.array(base)
        self.t_depth = 9  # max_depth=8 -> 잎까지 최대 8번 이동

    def _raw(self, v):
        node = self.t_roots
        for _ in range(self.t_depth):
            node = np.where(v[self.t_feat[node]] <= self.t_thr[node], self.t_left[node], self.t_right[node])
        return np.bincount(self.t_owner, weights=self.t_val[node], minlength=len(self.on)) + self.t_base

    def reset(self):
        self.s = State()
        self.buf = {d: deque(maxlen=self.choice[d][0][0]) for d in self.on}
        self.pbuf = {d: deque(maxlen=self.choice[d][0][2] + 1) for d in self.on}

    def step(self, x):
        if x["respawn"]:
            self.reset()
        v = np.array(frame_feats(x, self.s), dtype=np.float32).astype(np.float64)  # 학습 캐시와 같은 float32
        raw = self._raw(v)
        alert, score = False, -100.0
        for i, d in enumerate(self.on):
            (w, m, h), th = self.choice[d]
            b = self.buf[d]
            b.append(raw[i])
            p = sorted(b, reverse=True)[m - 1] if len(b) >= m else -np.inf
            self.pbuf[d].append(p)
            e = max(self.pbuf[d])
            alert |= e >= th
            score = max(score, e - th)
        return int(alert), float(score)
