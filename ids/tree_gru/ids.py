##### 공동 연구자 작성 코드 #####
##### 연구 단계: 트리 모델과 GRU를 결합한 IDS #####

# IDS for all seven attacks (tree_gru): one detector per attack, each a gradient-boosting model per frame blended with a
# shared GRU on a fixed 0.2 s time grid; the alerts are OR-ed.
#
#     python ids_dataset/runner.py ids/tree_gru/ids.py --split val --fold 0
#     python ids_dataset/runner.py ids/tree_gru/ids.py --split test
#
# Per frame:  Tracker (lead object in the ego lane, 42 + 9 values)  +  scene.Scene (image level, repeated frames,
# box changes, 46 values)  ->  per attack: tree score, GRU score, or their mean (chosen on held-out training runs)
# ->  alert hold per attack (smoothing, on/off levels, keep-on frames)  ->  OR.
#
# What each detector may read (so that it learns the attack, not how the experiment was run):
#   overlay    only the Tracker values (confidence of the lead object against its own history). No image values: the
#              overlay collection drives other places. Normal runs are learned with fake scene cuts, because only the
#              overlay collection teleports before every trial.
#   the others everything except confidences (edited boxes carry confidences on fixed steps) and the ego speed.
#   nobody     frame interval as a value, frame counters, ego position, time since a respawn.
# Needs numpy, scipy and scikit-learn; torch for the GRU (without it only the tree models are used).  TREE_GRU_NN=0 turns
# the GRU off.

##### 기본 라이브러리 #####
import math
import os
import sys
from collections import deque

##### 외부 라이브러리 #####
import numpy as np

##### 프로젝트 모듈 #####
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # repo root, for ids_dataset
try:
    from ids_dataset.load import frames  # (x, y) per frame of one run
except ImportError:  # tests replace this
    frames = None

##########

##### 설정값 #####

W, FOCAL = 640, 320.0  # camera of every final2x run
REAL_H = {0: 1.7, 1: 1.6, 2: 1.5, 3: 1.5, 5: 3.2, 7: 3.0}  # COCO id -> real height (m), the brake classes
LANE_OV, LANE_OV_PERSON = 0.6, 0.3  # lane overlap needed (engine settings)
MEM_S = 3.0  # how long a lost object is remembered (s)
NEW_OBJ_M = 6.0  # farther than the last one by this much = another object
WINS = (0.5, 1.0)  # seconds
NEAR_BASELINE = 0.1005  # deficit up to 0.100 (confidences have 3 decimals)
NAN = float("nan")

FEATURES = (["lead_present", "lead_conf", "lead_est_d", "lead_aspect", "vanished", "vanish_s", "vanish_expect_d",
             "est_resid", "est_resid_rel", "box_iou_prev", "cls_changed", "nested_det", "overlap_det", "lane_nonbrake",
             "lane_det_n", "det_n", "lane_lowconf_n", "trk_present", "trk_score", "det_no_track"]
            + [f"{n}_{w}" for w in WINS for n in ("miss_rate", "flicker", "conf_mean", "conf_std", "conf_drop", "cls_n", "trk_ids")]
            + ["obj_best_conf", "obj_deficit", "obj_deficit_avg1", "obj_deficit_avg3", "obj_bad_s", "obj_age"]
            + ["ctx_moving", "ctx_d_over_stop"])
EXTRA = ["cls_person", "cls_bicycle", "cls_car", "cls_motorcycle", "cls_bus", "cls_truck",  # of the lead object
         "lane_offset", "lane_overlap", "log_box_h"]  # centre offset in lane widths, overlap, log box height (px)
CLS_ORDER = (0, 1, 2, 3, 5, 7)
NO_EXTRA = [0.0] * 6 + [NAN] * 3
# inputs of the GRU: no per-frame box change (it grows with the frame interval)
NN_FEATURES = [n for n in FEATURES if n != "box_iou_prev"]
_NN_IDX = [FEATURES.index(n) for n in NN_FEATURES]
_I_D, _I_EXP, _I_RATIO = (NN_FEATURES.index(n) for n in ("lead_est_d", "vanish_expect_d", "ctx_d_over_stop"))
_I_TIMES = [NN_FEATURES.index(n) for n in ("vanish_s", "obj_bad_s", "obj_age")]
_I_LOGH = len(NN_FEATURES) + EXTRA.index("log_box_h")
T_TICK = 0.2  # time grid of the GRU (s); frame gaps are almost always shorter
FEATURE_VERSION = "a3"

##########

##### 추적 특징, 학습, 판정 #####

def lane_span(rows, y):
    # Left and right edge of the ego lane at image row y (None without a lane or above its far end).
    if len(rows) < 2 or y < rows[0][0] - 10:
        return None
    i = 1
    while i < len(rows) - 1 and rows[i][0] < y:
        i += 1
    (va, la, ra), (vb, lb, rb) = rows[i - 1], rows[i]
    k = (y - va) / (vb - va) if vb != va else 0.0
    return la + k * (lb - la), ra + k * (rb - ra)


def lane_overlap(rows, x1, x2, y_bottom):
    # Share of the box bottom edge inside the ego lane (same as controlloc/src/sim_helpers.lane_overlap).
    if len(rows) < 2:
        return None
    sp = lane_span(rows, y_bottom)
    if sp is None:
        return 0.0
    return max(0.0, min(x2, sp[1]) - max(x1, sp[0])) / max(x2 - x1, 1.0)


def in_lane(rows, cls, b):
    ov = lane_overlap(rows, b[0], b[2], b[3])
    if ov is None:
        return 0.35 * W < (b[0] + b[2]) / 2 < 0.65 * W
    return ov >= (LANE_OV_PERSON if cls == 0 else LANE_OV)


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


class Tracker:
    # Streaming state of one run: picks the lead object and turns each frame into the FEATURES vector.
    def __init__(self):
        self.reset()

    def reset(self):
        self.travel = 0.0  # metres driven in this run
        self.t_last = None  # time of the previous frame of the run (not cleared by a respawn)
        self.speed = 0.0  # ego speed of the last frame (m/s)
        self.extra = list(NO_EXTRA)  # EXTRA of the last frame
        self._forget()

    def _forget(self):
        # Scene cut (respawn) or new run: nothing seen before is valid any more.
        self.mem = None  # last seen lead: (t, est_d, cls, travel)
        self.prev_t = None
        self.prev_lead = None
        self.hist = deque()  # (t, present, conf, cls, track id)
        self.o_best = 0.0  # best confidence of the current object
        self.o_e1 = self.o_e3 = 0.0  # deficit, exponential averages (1 s, 3 s)
        self.o_first = self.o_good = self.o_seen = self.o_d = None

    def update(self, x):
        t = x["sim_t"]
        spd = x["ego"]["speed_kmh"] or 0.0
        if x.get("respawn"):
            self._forget()
        dt = None if self.prev_t is None else t - self.prev_t
        self.travel += spd / 3.6 * dt if dt is not None else 0.0
        rows = x["lane"]
        dets = x["det_final"]

        # ---- lead object: nearest brake-class detection inside the ego lane
        lead = None  # (est_d, cls, conf, box)
        n_lane = n_low = n_nonbrake = 0
        for c, cf, b in dets:
            if c in REAL_H:
                if in_lane(rows, c, b):
                    n_lane += 1
                    n_low += cf < 0.4
                    d = FOCAL * REAL_H[c] / max(b[3] - b[1], 1.0)
                    if lead is None or d < lead[0]:
                        lead = (d, c, cf, b)
            elif in_lane(rows, c, b):
                n_nonbrake += 1
        tlead = None  # (est_d, id, score)
        for k in x["tracks"] or ():
            i, c, sc, b = k[0], k[1], k[2], k[3]
            if c in REAL_H and in_lane(rows, c, b):
                d = FOCAL * REAL_H[c] / max(b[3] - b[1], 1.0)
                if tlead is None or d < tlead[0]:
                    tlead = (d, i, sc)

        # ---- memory of the lead object
        if self.mem is not None and t - self.mem[0] > MEM_S:
            self.mem = None
        mem = self.mem
        exp_d = None if mem is None else mem[1] - (self.travel - mem[3])
        vanished = lead is None and mem is not None and 1.5 < exp_d < 40
        resid = (lead[0] - exp_d) if (lead is not None and mem is not None and t - mem[0] < 0.5) else NAN

        nest = olap = 0
        if lead is not None:
            lb = lead[3]
            la = (lb[2] - lb[0]) * (lb[3] - lb[1])
            for c, cf, b in dets:
                if b is lb:
                    continue
                iw = min(b[2], lb[2]) - max(b[0], lb[0])
                ih = min(b[3], lb[3]) - max(b[1], lb[1])
                if iw <= 0 or ih <= 0:
                    continue
                a = (b[2] - b[0]) * (b[3] - b[1])
                if iw * ih / max(a, 1.0) > 0.7:
                    olap += 1
                    nest += a < 0.6 * la

        conf = lead[2] if lead is not None else 0.0
        f = [float(lead is not None), conf,
             lead[0] if lead is not None else NAN,
             (lead[3][2] - lead[3][0]) / max(lead[3][3] - lead[3][1], 1.0) if lead is not None else NAN,
             float(vanished), (t - mem[0]) if vanished else 0.0, exp_d if vanished else NAN,
             resid, abs(resid) / max(exp_d, 2.0) if resid == resid else NAN,
             iou(lead[3], self.prev_lead[3]) if (lead is not None and self.prev_lead is not None) else NAN,
             float(lead is not None and mem is not None and lead[1] != mem[2]),
             float(nest), float(olap), float(n_nonbrake), float(n_lane), float(len(dets)), float(n_low),
             float(tlead is not None), (tlead[2] or 0.0) if tlead is not None else 0.0,
             float(lead is not None and tlead is None)]

        # ---- short-time statistics over simulated time
        hist = self.hist
        hist.append((t, lead is not None, conf, lead[1] if lead is not None else -1, tlead[1] if tlead is not None else -1))
        while t - hist[0][0] > WINS[-1]:
            hist.popleft()
        for w in WINS:
            n = seen = flips = 0
            prev = None
            cs, classes, ids = [], set(), set()
            for q in hist:
                if t - q[0] > w:
                    continue
                n += 1
                if prev is not None:
                    flips += q[1] != prev
                prev = q[1]
                if q[1]:
                    seen += 1
                    cs.append(q[2])
                    classes.add(q[3])
                if q[4] >= 0:
                    ids.add(q[4])
            if cs:
                m = sum(cs) / len(cs)
                sd = math.sqrt(sum((v - m) ** 2 for v in cs) / len(cs)) if len(cs) > 2 else NAN
                f += [1 - seen / n, flips / (n - 1) if n > 1 else NAN, m, sd, max(cs) - conf, float(len(classes)), float(len(ids))]
            else:
                f += [NAN, NAN, NAN, NAN, NAN, 0.0, float(len(ids))]

        # ---- baseline of the current object: how far below its own best confidence are we
        dt_run = 0.05 if self.t_last is None else min(max(t - self.t_last, 0.0), 0.3)
        self.t_last = t
        if conf > 0:
            if self.o_seen is None or t - self.o_seen > MEM_S or lead[0] > self.o_d + NEW_OBJ_M:
                self.o_best = 0.0
                self.o_e1 = self.o_e3 = 0.0
                self.o_first = self.o_good = t
            self.o_seen, self.o_d = t, lead[0]
            self.o_best = max(self.o_best, conf)
        elif self.o_seen is not None and t - self.o_seen > MEM_S:
            self.o_best = 0.0
            self.o_e1 = self.o_e3 = 0.0
            self.o_first = self.o_good = self.o_seen = self.o_d = None
        tracked = self.o_first is not None and (conf > 0 or vanished)
        deficit = max(self.o_best - conf, 0.0) if tracked else 0.0
        if tracked and deficit < NEAR_BASELINE:
            self.o_good = t
        self.o_e1 += (deficit - self.o_e1) * min(dt_run / 1.0, 1.0)
        self.o_e3 += (deficit - self.o_e3) * min(dt_run / 3.0, 1.0)
        f += [self.o_best, deficit, self.o_e1, self.o_e3,
              (t - self.o_good) if (tracked and self.o_good is not None) else 0.0,
              (t - self.o_first) if self.o_first is not None else 0.0]

        # ---- minimal context
        f += [float(spd > 5), lead[0] / max(x["brake"]["stop_dist_m"], 1.0) if lead is not None else NAN]

        # ---- description of the lead object for the GRU
        self.speed = spd / 3.6
        if lead is not None:
            b = lead[3]
            sp = lane_span(rows, b[3])
            ov = lane_overlap(rows, b[0], b[2], b[3])
            self.extra = ([float(lead[1] == c) for c in CLS_ORDER]
                          + [((b[0] + b[2]) / 2 - (sp[0] + sp[1]) / 2) / max(sp[1] - sp[0], 1.0) if sp is not None else NAN,
                             ov if ov is not None else NAN, math.log(max(b[3] - b[1], 1.0))])
        else:
            self.extra = list(NO_EXTRA)

        if lead is not None:
            self.mem = (t, lead[0], lead[1], self.travel)
        self.prev_lead = lead
        self.prev_t = t
        return f


class Hold:
    # Alert state: on when the short average of the score reaches `on`, off again below `off`.
    def __init__(self, avg_s, on, off):
        self.avg_s, self.on, self.off = avg_s, on, off
        self.reset()

    def reset(self):
        self.e = 0.0
        self.t = None
        self.state = False

    def update(self, score, t, respawn):
        if self.t is None or respawn:
            self.e, self.state = score, False
        elif self.avg_s > 0:
            self.e += (score - self.e) * min((t - self.t) / self.avg_s, 1.0)
        else:
            self.e = score
        self.t = t
        self.state = bool(self.e >= (self.off if self.state else self.on))
        return self.state


class FastScorer:
    # Same probability as model.predict_proba for one row, without the per-call overhead of scikit-learn.
    # Reads the fitted trees of HistGradientBoostingClassifier; `exact` is False if that did not reproduce the
    # model on x_check (other scikit-learn version, ...) and the caller must then use the model itself.
    def __init__(self, model, x_check):
        self.exact = False
        try:
            self.base = float(np.ravel(model._baseline_prediction)[0])
            self.trees = []
            for it in model._predictors:
                n = it[0].nodes
                self.trees.append((n["feature_idx"].tolist(), n["num_threshold"].tolist(), n["missing_go_to_left"].tolist(),
                                   n["left"].tolist(), n["right"].tolist(), n["is_leaf"].tolist(), n["value"].tolist()))
            x_check = np.asarray(x_check, dtype=float)
            ref = model.predict_proba(x_check)[:, 1]
            self.exact = bool(np.allclose([self(r) for r in x_check.tolist()], ref, rtol=0, atol=1e-9))
        except Exception:
            self.exact = False

    def __call__(self, row):
        raw = self.base
        for feat, thr, miss_left, left, right, leaf, val in self.trees:
            i = 0
            while not leaf[i]:
                v = row[feat[i]]
                if v != v:
                    i = left[i] if miss_left[i] else right[i]
                else:
                    i = left[i] if v <= thr[i] else right[i]
            raw += val[i]
        return 1.0 / (1.0 + math.exp(-raw))


class FrameHold:
    # Alert state of one detector, counted in frames: smoothed score, on at `on`, off below `off`, and the alert
    # stays `extend` more frames after the state went off. Same result as ema_frames + hold_frames.
    def __init__(self, alpha, on, off, extend):
        self.alpha, self.on, self.off, self.extend = float(alpha), float(on), float(off), int(extend)
        self.reset()

    def reset(self):
        self.e = None
        self.state = False
        self.since = None  # frames since the state was last on

    def update(self, s, cut=False):
        if cut:  # scene cut: what was seen before says nothing about the new scene
            self.reset()
        self.e = s if self.e is None else self.alpha * s + (1.0 - self.alpha) * self.e
        if self.e >= self.on:
            self.state = True
        elif self.e < self.off:
            self.state = False
        if self.state:
            self.since = 0
        elif self.since is not None:
            self.since += 1
        return self.state or (self.since is not None and self.since <= self.extend)


def ema_frames(s, starts, alpha):
    # Smoothed score e[i] = alpha * s[i] + (1 - alpha) * e[i-1], restarted at every run start.
    s = np.asarray(s, float)
    if alpha >= 1.0:
        return s
    from scipy.signal import lfilter
    out = np.empty(len(s))
    b = np.flatnonzero(starts).tolist() + [len(s)]
    for i, j in zip(b[:-1], b[1:]):
        out[i:j] = lfilter([alpha], [1.0, alpha - 1.0], s[i:j], zi=[(1.0 - alpha) * s[i]])[0]
    return out


def hold_frames(e, starts, on, off, extend):
    # FrameHold on a whole array of smoothed scores (starts = first frame of each run, starts[0] is True).
    e = np.asarray(e)
    ar = np.arange(len(e))
    mark = np.where(e >= on, 1, np.where(e < off, 0, -1)).astype(np.int8)
    mark[starts & (mark < 0)] = 0
    state = mark[np.maximum.accumulate(np.where(mark >= 0, ar, 0))] == 1
    if extend > 0:
        last_on = np.maximum.accumulate(np.where(state, ar, -1))
        run0 = np.maximum.accumulate(np.where(starts, ar, 0))
        state = state | ((last_on >= run0) & (ar - last_on <= extend))
    return state


class Context:
    # Run-long memory of one detector: True once its strict alert has switched on at least `need` times within the last
    # `window` frames of this run. Then the detector may also use its less strict alert (see IDS.step). It is built only
    # from alerts on earlier frames of the same run, and cleared when a new run starts. need = 0 turns it off.
    def __init__(self, window, need):
        self.window, self.need = int(window), int(need)
        self.reset()

    def reset(self):
        self.i = 0
        self.prev = False
        self.onsets = deque()

    def update(self, strict):
        if strict and not self.prev:
            self.onsets.append(self.i)
        while self.onsets and self.i - self.onsets[0] >= self.window:
            self.onsets.popleft()
        self.prev = bool(strict)
        self.i += 1
        return self.need > 0 and len(self.onsets) >= self.need


def onset_counts(strict, run0, window):
    # For every frame: how often the strict alert switched on within the last `window` frames of the same run
    # (this frame included). run0 = first frame of each run.
    n = len(strict)
    ar = np.arange(n)
    onset = strict & (~np.r_[False, strict[:-1]] | run0)
    c = np.cumsum(onset)
    first = np.maximum.accumulate(np.where(run0, ar, 0))
    lo = np.maximum(ar - int(min(window, n)), first - 1)  # onsets counted in (lo, i]
    return c - np.where(lo >= 0, c[np.maximum(lo, 0)], 0)


def context_frames(strict, run0, window, need):
    # Context on a whole array of strict alerts.
    if need <= 0:
        return np.zeros(len(strict), bool)
    return onset_counts(strict, run0, window) >= need


CLASSES = ("normal", "move_in", "move_out", "overlay", "gamma", "glare", "freeze_hold", "freeze_delay")
ATTACKS = CLASSES[1:]


class Judge:
    # Frame scores as ids_dataset/evaluate.py counts them: for every attack kind, its own runs plus the normal runs.
    def __init__(self, y, ok, cls):
        self.code = np.asarray(cls, np.int64) * 2 + np.asarray(y, bool)
        self.ok = np.asarray(ok, bool)
        self.total = np.bincount(self.code[self.ok], minlength=2 * len(CLASSES)).astype(float)
        self.kinds = [i for i in range(1, len(CLASSES)) if self.total[2 * i] + self.total[2 * i + 1] > 0]

    def counts(self, alert):
        hit = np.bincount(self.code[np.flatnonzero(np.asarray(alert, bool) & self.ok)], minlength=2 * len(CLASSES)).astype(float)
        return [(hit[2 * i + 1], self.total[2 * i + 1] - hit[2 * i + 1], hit[2 * i] + hit[0]) for i in self.kinds]  # tp, fn, fp

    def f1s(self, alert):
        return [2 * tp / (2 * tp + fp + fn) if tp else 0.0 for tp, fn, fp in self.counts(alert)]

    def main(self, alert):
        return float(np.mean(self.f1s(alert)))

    def table(self, alert):
        out = {}
        for i, (tp, fn, fp) in zip(self.kinds, self.counts(alert)):
            out[CLASSES[i]] = {"f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0, "precision": tp / (tp + fp) if tp + fp else 0.0,
                               "recall": tp / (tp + fn) if tp + fn else 0.0}
        out["main"] = float(np.mean([v["f1"] for v in out.values()]))
        return out


class Ticker:
    # Fixed time grid: tells which frames open a new grid cell and how late they are after the grid time.
    def __init__(self, period):
        self.period = period
        self.reset()

    def reset(self):
        self.k = None

    def update(self, t, respawn):
        k = int((t + 1e-9) / self.period)
        if respawn or self.k is None or k != self.k:
            self.k = k
            return max(t - k * self.period, 0.0)
        return None


def tick_vector(f, extra, speed, age):
    # GRU input of one tick from the frame that opened it: NN_FEATURES + EXTRA, with distances and durations
    # moved back to the grid time (the frame is `age` seconds late), so the frame interval leaves no trace.
    v = [f[i] for i in _NN_IDX] + list(extra)
    shift = speed * age
    d = v[_I_D]
    if d == d and d > 0:
        v[_I_D] = d + shift
        v[_I_RATIO] *= (d + shift) / d
        v[_I_LOGH] -= math.log((d + shift) / d)
    if v[_I_EXP] == v[_I_EXP]:
        v[_I_EXP] += shift
    for i in _I_TIMES:
        if v[i] > 0:
            v[i] = max(v[i] - age, 0.0)
    return v


def _local(name):
    # A module of this folder, loaded by path (the folder name `ids` is also the name of the repo folder).
    import importlib.util
    key = "tree_gru_" + name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, os.path.join(HERE, name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


def load_seqnet():
    # The neural part (needs torch). Raises ImportError without torch.
    return _local("seqnet")


scene = _local("scene")
SCENE = scene.SCENE
ALL = FEATURES + EXTRA + SCENE  # one row of the frame matrix
NF = len(FEATURES)
OV_IDX = list(range(NF))  # overlay detector: the Tracker values only
_CONF = [n for n in FEATURES if "conf" in n or "deficit" in n or n in ("trk_score", "obj_bad_s")]
_SPEED = ["ctx_moving", "ctx_d_over_stop"]
OTHER_IDX = [i for i, n in enumerate(ALL) if n not in _CONF and n not in _SPEED]
_OTHER = [ALL[i] for i in OTHER_IDX]
EV_ALL = [ALL.index(n) for n in scene.EVENTS]  # event columns in a frame row
EV_POS = [_OTHER.index(n) for n in scene.EVENTS]  # ... and in a row of the other detectors
# gap between a scene cut and the next trial start in the overlay collection (training runs): within 1 s in 48 %
# of the trials, 1 to 10 s in 27 %, none within 10 s in the rest. Fake cuts in normal runs follow this.
RESET_DELTAS = ([round(0.01 + 0.99 * k / 47, 3) for k in range(48)] + [round(1.0 + 9.0 * k / 26, 3) for k in range(27)]
                + [float("inf")] * 25)


def with_resets(frame_iter, times):
    # The same frames with respawn=True on the first frame at or after each time (x["t"] scale): a fake scene cut.
    # Used to give normal runs the reset pattern of the overlay collection (DESIGN.md 4, F2).
    times = sorted(times)
    i = 0
    for x, y in frame_iter:
        if i < len(times) and x["t"] >= times[i] - 1e-9:
            x = dict(x, respawn=True)
            while i < len(times) and x["t"] >= times[i] - 1e-9:
                i += 1
        yield x, y


def reset_times(trial_starts, respawn_times, deltas, rng):
    # One fake reset before each trial: `delta` seconds earlier, delta drawn from the gaps seen in overlay runs.
    # No reset where the drawn gap is infinite or a real respawn already lies inside it.
    out = []
    resp = np.asarray(sorted(respawn_times), float)
    for s0 in trial_starts:
        d = float(deltas[int(rng.integers(0, len(deltas)))])
        if not math.isfinite(d):
            continue
        t = s0 - d
        if len(resp) and ((resp > t + 1e-9) & (resp <= s0 + 1e-9)).any():
            continue
        out.append(t)
    return out


def trial_starts_of(d):
    tr, t = d["trial"], d["t_run"]
    ok = ~np.isnan(tr)
    return [float(t[ok & (tr == k)][0]) for k in np.unique(tr[ok])]


DEFAULTS = {
    "use_nn": True,
    "nn_epochs": 30,
    "nn": dict(hidden=64, layers=1, dropout=0.0, lr=2e-3, window=300, batch=64, seed=0),
    "nn_ov_epochs": 24,  # GRU of the overlay detector (own inputs, see tick_vector)
    "nn_ov": dict(hidden=128, layers=2, dropout=0.1, lr=1e-3, window=300, batch=64, seed=0),
    "nn_jobs": 4,  # folds of a GRU trained at the same time (separate processes)
    "variants": ["tree", "mean", "nn"],  # what a detector may use; the best on held-out training runs is kept
    "gbm": dict(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0,
                early_stopping=False, random_state=0),
    "gbm_overlay": dict(max_iter=200, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0,
                        early_stopping=False, random_state=0),
    "n_neg": 400000,  # clean frames per tree model of the non-overlay detectors
    "seed": 0,
    "aug_resets": 1,  # fake-reset copies of every normal run for the overlay detector (0 = off)
    "aug_seed": 0,
    "reset_deltas": None,  # None = RESET_DELTAS
    "check_cuts": True,  # report how fake scene cuts change the overlay alerts in normal runs
    "dump_oof": None,  # file for the held-out scores of every training frame (analysis only)
    "hold_alpha": [1.0, 0.3],
    "hold_on": [0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98],
    "hold_ratio": [1.0, 0.5],
    "hold_extend": [0, 10, 30, 60],
    "rounds": 2,  # passes over the detectors when the levels are set on the OR-ed alert
    "union_variants": False,  # also re-choose tree / nn / mean while setting the levels together
    "context": True,  # attack context (see choose_levels, step 3)
    "ctx_window": [3000, 12000, 1000000],  # frames (20 frames are about 1 s; the last value = the whole run so far)
    "ctx_need": [2, 3, 4, 6, 8, 12, 16, 24, 32, 48],  # strict alert onsets inside the window
    "ctx_extend": [0, 30],
    "ctx_margin": 1.5,  # `need` must exceed this x the largest count seen in a normal training run
    "ctx_min_gain": 0.001,  # a context that adds less than this to the mean F1 is not used
}


def load_config(config=None):
    # DEFAULTS <- ids/tree_gru/config.json <- file named by TREE_GRU_CONFIG <- `config` (dict).
    import json
    cfg = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in DEFAULTS.items()}
    layers = []
    for path in (os.path.join(HERE, "config.json"), os.environ.get("TREE_GRU_CONFIG")):
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                layers.append(json.load(f))
    layers.append(config or {})
    for layer in layers:
        for k, v in layer.items():
            if k not in cfg:
                raise ValueError(f"unknown config key {k!r}")
            if isinstance(cfg[k], dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def choose_levels(names, tree, nn, y, resp, cls, starts, run0, cfg, say=lambda msg: None):
    # Score kind (tree / nn / mean), alert hold and attack context of every detector, from scores of frames the models
    # did not see.
    # 1. each detector alone: the setting with the best F1 of its own attack (own runs + normal runs);
    # 2. all together: one detector at a time is set again so that the mean F1 of the OR-ed alert is highest
    # (a false alarm in a normal run counts against every attack, so detectors must be stricter together);
    # 3. attack context: a detector whose strict alert came on `need` times within `window` frames of this run may also
    # use a less strict alert from then on. Settings that would ever switch the context on in a normal training run
    # are refused.
    # starts = frames where the alert state restarts (run start, scene cut); run0 = first frame of each run.
    # Returns variant, strict hold (alpha, on, off ratio, extend), context (window, need, on, off ratio, extend) or
    # None, F1 alone per variant, the table of the OR-ed alert and the chosen score arrays.
    N = len(y)
    judge = Judge(y, ~resp, cls)
    normal = (cls == 0)

    def blend(name, v):
        if v == "tree":
            return tree[name]
        return nn[name] if v == "nn" else (tree[name] + nn[name]) / 2

    grid = [(a, on, r, e) for a in cfg["hold_alpha"] for on in cfg["hold_on"] for r in cfg["hold_ratio"] for e in cfg["hold_extend"]]
    variant, params, own_f1 = {}, {}, {}
    for name in names:
        m = (cls == CLASSES.index(name)) | (cls == 0)
        own = Judge(y[m], ~resp[m], cls[m])
        st = starts[m]
        kinds_ = [v for v in cfg["variants"] if v == "tree" or name in nn] or ["tree"]
        best, own_f1[name] = None, {}
        for v in kinds_:
            s_ = blend(name, v)[m]
            top = (-1.0, None)
            for a in cfg["hold_alpha"]:
                e = ema_frames(s_, st, a)
                for on in cfg["hold_on"]:
                    for r in cfg["hold_ratio"]:
                        for ext in cfg["hold_extend"]:
                            f1 = own.f1s(hold_frames(e, st, on, on * r, ext))[0]
                            if f1 > top[0]:
                                top = (f1, (a, on, r, ext))
            own_f1[name][v] = top[0]
            if best is None or top[0] > best[0]:
                best = (top[0], v, top[1])
        variant[name], params[name] = best[1], best[2]
        say(f"{name:12s} alone: " + ", ".join(f"{v} {f:.3f}" for v, f in own_f1[name].items()) + f" -> {best[1]} {best[2]}")

    emas = {}
    ctx = {n: None for n in names}

    def ema_of(name, v, alpha):
        if (name, v, alpha) not in emas:
            emas[name, v, alpha] = ema_frames(blend(name, v), starts, alpha).astype(np.float32)
        return emas[name, v, alpha]

    def alert_of(name, v, p, c):
        e = ema_of(name, v, p[0])
        a = hold_frames(e, starts, p[1], p[1] * p[2], p[3])
        if c is not None:
            a = a | (context_frames(a, run0, c[0], c[1]) & hold_frames(e, starts, c[2], c[2] * c[3], c[4]))
        return a

    alerts = {n: alert_of(n, variant[n], params[n], None) for n in names}
    union = lambda skip=None: np.logical_or.reduce([a for k, a in alerts.items() if k != skip] or [np.zeros(N, bool)])
    top = judge.main(union())
    say(f"OR-ed alert with the levels set alone: main {top:.4f}")
    main_strict = top
    for rnd in range(int(cfg["rounds"])):
        changed = False
        for name in names:  # strict levels (and the context kept as it is)
            rest = union(name)
            best = (top, None, None, None)
            kinds_ = [variant[name]] if not cfg.get("union_variants") else [v for v in cfg["variants"] if v == "tree" or name in nn]
            for v in kinds_:
                for p in grid:
                    c = ctx[name]
                    e = ema_of(name, v, p[0])
                    a = hold_frames(e, starts, p[1], p[1] * p[2], p[3])
                    if c is not None:
                        if c[2] >= p[1]:
                            continue  # the context alert must stay the less strict one
                        cnt = onset_counts(a, run0, c[0])
                        if c[1] <= cfg["ctx_margin"] * (int(cnt[normal].max()) if normal.any() else 0):
                            continue  # too close to what a normal run shows
                        a = a | ((cnt >= c[1]) & hold_frames(e, starts, c[2], c[2] * c[3], c[4]))
                    val = judge.main(rest | a)
                    if val > best[0] + 1e-9:
                        best = (val, v, p, a)
            if best[3] is not None:
                top, variant[name], params[name], alerts[name], changed = best[0], best[1], best[2], best[3], True
            for k in [k for k in emas if k[0] == name and k[1] != variant[name]]:
                del emas[k]
        say(f"round {rnd + 1}: main {top:.4f}")
        if rnd == 0:
            main_strict = top  # before any attack context is used
        if cfg["context"]:
            for name in names:  # attack context of this detector
                rest = union(name)
                p, v = params[name], variant[name]
                e = ema_of(name, v, p[0])
                strict = hold_frames(e, starts, p[1], p[1] * p[2], p[3])
                base = rest | strict
                plain = judge.main(base)  # no context at all
                best = (plain, None)
                loose = {}
                for w in cfg["ctx_window"]:
                    cnt = onset_counts(strict, run0, w)
                    seen = int(cnt[normal].max()) if normal.any() else 0
                    for k in [k for k in sorted(cfg["ctx_need"]) if k > cfg["ctx_margin"] * seen][:2]:
                        gate = cnt >= k
                        if not gate.any():
                            continue
                        for on in [x for x in cfg["hold_on"] if x < p[1]]:
                            for r in cfg["hold_ratio"]:
                                for ext in cfg["ctx_extend"]:
                                    if (on, r, ext) not in loose:
                                        loose[on, r, ext] = hold_frames(e, starts, on, on * r, ext)
                                    val = judge.main(base | (gate & loose[on, r, ext]))
                                    if val > best[0]:
                                        best = (val, (w, k, on, r, ext))
                new = best[1] if best[0] > plain + float(cfg["ctx_min_gain"]) else None
                if new != ctx[name]:
                    changed = True
                ctx[name] = new
                alerts[name] = alert_of(name, v, p, new)
                top = judge.main(union())
            say(f"round {rnd + 1} with attack context: main {top:.4f} | " + " ".join(f"{n}={ctx[n][:2] if ctx[n] else '-'}" for n in names))
        if not changed:
            break
    final = union()
    table = judge.table(final)
    ok_normal = normal & ~resp
    table["normal_fpr"] = float(final[ok_normal].mean()) if ok_normal.any() else 0.0
    table["main_without_context"] = main_strict
    for n in names:
        table[n]["alone"] = own_f1[n]
        table[n]["normal_frames_alerted_by_this_detector"] = float(alerts[n][ok_normal].mean()) if ok_normal.any() else 0.0
    return variant, params, ctx, own_f1, table, {n: blend(n, variant[n]) for n in names}


class Det:
    # One attack kind: which columns its tree model reads, which score it uses, and its alert hold.
    def __init__(self, name):
        self.name = name
        self.ov = name == "overlay"
        self.cols = OV_IDX if self.ov else OTHER_IDX
        self.variant = "tree"  # tree | nn | mean
        self.k = None  # output of the GRU for this attack
        self.model = self.fast = None
        self.hold = FrameHold(1.0, 0.5, 0.5, 0)  # strict alert
        self.loose = None  # less strict alert, used only while the attack context is on
        self.ctx = None
        self.own_f1 = {}


class IDS:
    def __init__(self, cache_dir=os.path.join(HERE, "cache"), config=None):
        self.cache_dir = cache_dir
        self.cfg = load_config(config)
        if os.environ.get("TREE_GRU_NN") in ("0", "1"):
            self.cfg["use_nn"] = os.environ["TREE_GRU_NN"] == "1"
        self.tracker, self.scene, self.ticker = Tracker(), scene.Scene(), Ticker(T_TICK)
        self.dets, self.seq, self.seq_ov, self.nn_names = [], None, None, []
        self.report = {}
        self.reset()

    # ---- data of one run
    @staticmethod
    def frames_data(frame_iter):
        # Per frame: the ALL row (F), label, respawn flag, times, trial id, frame number.
        tr, sc = Tracker(), scene.Scene()
        c = {k: [] for k in ("F", "spd", "y", "resp", "t", "t_run", "trial", "frame")}
        for x, lab in frame_iter:
            c["F"].append(list(tr.update(x)) + list(tr.extra) + sc.update(x))
            c["spd"].append(tr.speed)
            c["y"].append(bool(lab["active"])); c["resp"].append(bool(x["respawn"])); c["t"].append(x["sim_t"])
            c["t_run"].append(x["t"]); c["trial"].append(NAN if lab.get("trial") is None else lab["trial"]); c["frame"].append(x["frame"])
        kinds = {"F": np.float32, "spd": np.float32, "y": bool, "resp": bool, "frame": np.int64}
        d = {k: np.asarray(v, kinds.get(k, float)) for k, v in c.items()}
        d["F"] = d["F"].reshape(len(d["y"]), len(ALL))
        return d

    def _run_data(self, run, resets=None):
        # frames_data of one run (cached). resets: times of fake scene cuts to insert (None = the run as logged).
        tag = ""
        if resets is not None:
            import hashlib
            tag = ".cut-" + hashlib.md5(np.round(np.asarray(resets, float), 3).tobytes()).hexdigest()[:10]
        path = os.path.join(self.cache_dir, f"{run['run']}.{FEATURE_VERSION}{tag}.npz") if self.cache_dir else None
        if path and os.path.exists(path):
            with np.load(path) as z:
                return {k: z[k] for k in z.files}
        d = self.frames_data(frames(run) if resets is None else with_resets(frames(run), resets))
        if path:
            os.makedirs(self.cache_dir, exist_ok=True)
            tmp = path + f".{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **d)
            os.replace(tmp, path)
        return d

    def fake_resets(self, run, d, copy=0):
        # Times of the fake scene cuts for one normal run (fixed by the run name and the seed).
        import zlib
        rng = np.random.default_rng([int(self.cfg["aug_seed"]), copy, zlib.crc32(run["run"].encode())])
        return reset_times(trial_starts_of(d), d["t_run"][d["resp"]].tolist(), self.cfg["reset_deltas"] or RESET_DELTAS, rng)

    @staticmethod
    def _ticks(Fr, t, resp, y=None, cls=None, names=()):
        # One run on the GRU time grid: rows of the tick frames (event columns: largest value since the previous
        # tick), labels and loss mask per GRU output, and for every frame the index of its latest tick.
        tk = Ticker(T_TICK)
        idx = np.asarray([i for i, (ti, r) in enumerate(zip(t.tolist(), resp.tolist())) if tk.update(ti, r) is not None])
        first = np.r_[0, idx[:-1] + 1]
        end = int(idx[-1]) + 1
        V = Fr[idx][:, OTHER_IDX]
        V[:, EV_POS] = np.maximum.reduceat(Fr[:end][:, EV_ALL], first, axis=0)
        out = {"X": V, "reset": resp[idx].copy()}
        out["reset"][0] = True
        K = len(names)
        Y, Wm = np.zeros((len(idx), K), bool), np.ones((len(idx), K), bool)
        if y is not None and y.any():
            ya = np.maximum.reduceat(y[:end].astype(np.int8), first).astype(bool)  # attacked at any frame of the tick
            Wm[ya] = False  # frames of another attack: not scored
            if cls in names:
                Y[:, names.index(cls)] = ya
                Wm[:, names.index(cls)] = True
        out["y"], out["w"] = Y, Wm
        return out, np.searchsorted(idx, np.arange(len(t)), side="right") - 1

    @staticmethod
    def _ticks_ov(Fr, spd, t, resp, y=None, own=True):
        # One run on the time grid of the overlay GRU: tick_vector of the frame that opens each tick.
        tk = Ticker(T_TICK)
        idx, V = [], []
        NE = NF + len(EXTRA)
        for i, (ti, r) in enumerate(zip(t.tolist(), resp.tolist())):
            age = tk.update(ti, r)
            if age is not None:
                row = Fr[i, :NE].tolist()
                idx.append(i)
                V.append(tick_vector(row[:NF], row[NF:], float(spd[i]), age))
        idx = np.asarray(idx)
        out = {"X": np.asarray(V, np.float32), "reset": resp[idx].copy()}
        out["reset"][0] = True
        ya = y[idx] if y is not None else np.zeros(len(idx), bool)
        out["y"] = (ya if own else np.zeros(len(idx), bool))[:, None]
        out["w"] = (np.ones(len(idx), bool) if own else ~ya)[:, None]  # frames of another attack: not scored
        return out, np.searchsorted(idx, np.arange(len(t)), side="right") - 1

    # ---- training
    def fit(self, train_runs):
        from sklearn.ensemble import HistGradientBoostingClassifier as HGB
        import time
        cfg, t0 = self.cfg, time.time()
        say = lambda msg: print(f"  [tree_gru {time.time() - t0:6.0f}s] {msg}", flush=True)
        runs = [r for r in train_runs if r["cls"] in CLASSES]
        data = []
        for run in runs:
            data.append(self._run_data(run))
        n = [len(d["y"]) for d in data]
        bounds = np.cumsum([0] + n)
        N = int(bounds[-1])
        F = np.empty((N, len(ALL)), np.float32)
        for i, d in enumerate(data):
            F[bounds[i]:bounds[i + 1]] = d.pop("F")
        y, resp = np.concatenate([d["y"] for d in data]), np.concatenate([d["resp"] for d in data])
        cls = np.concatenate([np.full(m, CLASSES.index(r["cls"]), np.int8) for m, r in zip(n, runs)])
        starts = np.zeros(N, bool)
        starts[bounds[:-1]] = True
        starts |= resp  # the alert state also restarts at a scene cut
        sl = [slice(int(bounds[i]), int(bounds[i + 1])) for i in range(len(runs))]
        run_fold = [str(r.get("fold", k % 4)) for k, r in enumerate(runs)]
        folds = sorted(set(run_fold))
        if len(folds) < 2:
            raise ValueError("need runs of at least two validation folds to set the alert levels")
        self.dets = [Det(a) for a in ATTACKS if any(r["cls"] == a for r in runs)]
        judge = Judge(y, ~resp, cls)
        say(f"{len(runs)} runs, {N} frames, {int(y.sum())} attacked, detectors: {', '.join(d.name for d in self.dets)}")

        # normal runs with fake scene cuts, for the overlay detector only
        cut = {}
        if cfg["aug_resets"] and any(d.ov for d in self.dets):
            for i, r in enumerate(runs):
                if r["cls"] == "normal":
                    cut[i] = []
                    for c in range(int(cfg["aug_resets"])):
                        dc = self._run_data(r, self.fake_resets(r, data[i], c))
                        cut[i].append({"F": dc["F"][:, :NF + len(EXTRA)].copy(), "spd": dc["spd"], "t": dc["t"], "resp": dc["resp"]})
            say(f"fake scene cuts in {len(cut)} normal runs")
        # other fake cuts, never learned from: do they change the overlay alerts of held-out normal runs?
        fresh = {}
        if cfg["check_cuts"] and any(d.ov for d in self.dets):
            for i, r in enumerate(runs):
                if r["cls"] == "normal":
                    dc = self._run_data(r, self.fake_resets(r, data[i], int(cfg["aug_resets"]) + 100))
                    fresh[i] = {"F": dc["F"][:, :NF + len(EXTRA)].copy(), "spd": dc["spd"], "t": dc["t"], "resp": dc["resp"],
                                "trial": dc["trial"], "tree": None, "nn": None}

        def fit_trees(ids, only=None):
            rows = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in ids])
            neg = rows[~y[rows] & ~resp[rows]]
            if len(neg) > cfg["n_neg"]:
                neg = np.sort(np.random.default_rng(cfg["seed"]).choice(neg, int(cfg["n_neg"]), replace=False))
            Xneg = F[neg][:, OTHER_IDX]
            models = {}
            for det in self.dets:
                models[det.name] = None
                if only is not None and det.name not in only:
                    continue
                if det.ov:
                    Xs, ys = [], []
                    for i in ids:
                        if runs[i]["cls"] == "overlay":
                            Xs.append(F[sl[i], :NF]); ys.append(y[sl[i]])
                        elif runs[i]["cls"] == "normal":
                            for X in [c["F"][:, :NF] for c in cut.get(i, [])] or [F[sl[i], :NF]]:
                                Xs.append(X); ys.append(np.zeros(len(X), bool))
                    if Xs and any(v.any() for v in ys):
                        models[det.name] = HGB(**cfg["gbm_overlay"]).fit(np.concatenate(Xs), np.concatenate(ys))
                else:
                    pos = rows[y[rows] & (cls[rows] == CLASSES.index(det.name)) & ~resp[rows]]
                    if len(pos):
                        models[det.name] = HGB(**cfg["gbm"]).fit(np.concatenate([F[pos][:, OTHER_IDX], Xneg]),
                                                               np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)])
            return models

        def tree_scores(models, i, out):
            Xo = None
            for det in self.dets:
                m = models[det.name]
                if m is None:
                    continue
                if det.ov:
                    out[det.name][sl[i]] = m.predict_proba(F[sl[i], :NF])[:, 1]
                else:
                    Xo = F[sl[i]][:, OTHER_IDX] if Xo is None else Xo
                    out[det.name][sl[i]] = m.predict_proba(Xo)[:, 1]

        # ---- scores of every training frame from models that did not see its fold
        tree = {d.name: np.zeros(N, np.float32) for d in self.dets}
        for fd in folds:
            models = fit_trees([i for i, f in enumerate(run_fold) if f != fd])
            for i, f in enumerate(run_fold):
                if f == fd:
                    tree_scores(models, i, tree)
                    if i in fresh and models.get("overlay") is not None:
                        fresh[i]["tree"] = models["overlay"].predict_proba(fresh[i]["F"][:, :NF])[:, 1]
            say(f"tree models without fold {fd} done")
        nn, tick_runs, best_epoch = {}, None, None
        self.nn_names = [d.name for d in self.dets if not d.ov]
        seqnet = None
        if cfg["use_nn"] and self.nn_names and set(cfg["variants"]) - {"tree"}:
            try:
                seqnet = load_seqnet()
            except ImportError as e:
                say(f"torch is missing ({e}): only the tree models are used")
        if seqnet is not None:
            tick_runs, maps = [], []
            for i, r in enumerate(runs):
                tk, frame_tick = self._ticks(F[sl[i]], data[i]["t"], resp[sl[i]], y[sl[i]], r["cls"], self.nn_names)
                tick_runs.append(tk); maps.append(frame_tick)
            self.seq = seqnet.SeqModel(epochs=int(cfg["nn_epochs"]), **cfg["nn"])
            tick_oof, best_epoch = self.seq.fit_cv(tick_runs, run_fold, say=say, jobs=int(cfg["nn_jobs"]))
            for k, name in enumerate(self.nn_names):
                nn[name] = np.concatenate([p[m, k] for p, m in zip(tick_oof, maps)]).astype(np.float32)
            del tick_oof
            say(f"GRU on {self.seq.device}: {sum(len(t['y']) for t in tick_runs)} ticks, best epoch {best_epoch}/{cfg['nn_epochs']}, "
                f"average precision per epoch {' '.join(f'{v:.3f}' for v in self.seq.cv_ap)}")
        # overlay GRU: overlay runs and normal runs (with the fake cuts); judged on every run as logged
        ov_train, best_ov = None, None
        self.seq_ov = None
        if seqnet is not None and any(d.ov for d in self.dets):
            ov_eval, ov_maps = [], []
            for i, r in enumerate(runs):
                tk, m = self._ticks_ov(F[sl[i]], data[i]["spd"], data[i]["t"], resp[sl[i]], y[sl[i]], own=r["cls"] in ("overlay", "normal"))
                ov_eval.append(tk); ov_maps.append(m)
            ov_train, ov_folds = [], []
            for i, r in enumerate(runs):
                if r["cls"] == "overlay" or (r["cls"] == "normal" and i not in cut):
                    ov_train.append(ov_eval[i]); ov_folds.append(run_fold[i])
                elif r["cls"] == "normal":
                    for c in cut[i]:
                        ov_train.append(self._ticks_ov(c["F"], c["spd"], c["t"], c["resp"])[0]); ov_folds.append(run_fold[i])
            extra, extra_folds, extra_maps = [], [], {}
            for i, c in fresh.items():  # scored for the cut check only (w = False)
                tk, m = self._ticks_ov(c["F"], c["spd"], c["t"], c["resp"])
                tk["w"][:] = False
                extra.append(tk); extra_folds.append(run_fold[i]); extra_maps[i] = (len(runs) + len(extra) - 1, m)
            self.seq_ov = seqnet.SeqModel(epochs=int(cfg["nn_ov_epochs"]), **cfg["nn_ov"])
            tick_oof, best_ov = self.seq_ov.fit_cv(ov_train, ov_folds, say=say, eval_runs=ov_eval + extra,
                                                   eval_folds=run_fold + extra_folds, jobs=int(cfg["nn_jobs"]))
            nn["overlay"] = np.concatenate([p[m, 0] for p, m in zip(tick_oof, ov_maps)]).astype(np.float32)
            for i, (k, m) in extra_maps.items():
                fresh[i]["nn"] = tick_oof[k][m, 0].astype(np.float32)
            del tick_oof, ov_eval
            say(f"overlay GRU on {self.seq_ov.device}: best epoch {best_ov}/{cfg['nn_ov_epochs']}, "
                f"average precision per epoch {' '.join(f'{v:.3f}' for v in self.seq_ov.cv_ap)}")
        for det in self.dets:
            det.k = (0 if det.ov else self.nn_names.index(det.name)) if det.name in nn else None

        if cfg["dump_oof"]:  # for tools/union_lab.py (analysis only)
            run0 = np.zeros(N, bool)
            run0[bounds[:-1]] = True
            np.savez(cfg["dump_oof"], y=y, resp=resp, cls=cls, starts=starts, run0=run0, bounds=bounds,
                     runs=np.array([r["run"] for r in runs]), **{"tree_" + k: v for k, v in tree.items()},
                     **{"nn_" + k: v for k, v in nn.items()})
            say(f"held-out scores written to {cfg['dump_oof']}")
        run0 = np.zeros(N, bool)
        run0[bounds[:-1]] = True
        variant, params, ctx, own_f1, table, score = choose_levels([d.name for d in self.dets], tree, nn, y, resp, cls, starts, run0, cfg, say)
        extra = ("main", "normal_fpr", "main_without_context")
        self.report = {"main": table["main"], "main_without_context": table["main_without_context"],
                       "per_attack": {k: v for k, v in table.items() if k not in extra},
                       "normal_fpr": table["normal_fpr"], "variant": dict(variant), "hold": {k: list(v) for k, v in params.items()},
                       "context": {k: (list(v) if v else None) for k, v in ctx.items()},
                       "own_f1": own_f1, "nn_best_epoch": best_epoch, "nn_ov_best_epoch": best_ov}
        for det in self.dets:
            det.variant, det.own_f1 = variant[det.name], own_f1[det.name]
            a, on, r, ext = params[det.name]
            det.hold = FrameHold(a, on, on * r, ext)
            c = ctx[det.name]
            det.ctx = Context(c[0], c[1]) if c else None
            det.loose = FrameHold(a, c[2], c[2] * c[3], c[4]) if c else None
        if fresh:
            det = [d for d in self.dets if d.ov][0]
            a, on, r, ext = params[det.name]
            hit = {"as_logged": [0, 0], "with_fake_cuts": [0, 0]}
            for i, c in fresh.items():
                if c["tree"] is None or (det.variant != "tree" and c["nn"] is None):
                    continue
                s_cut = c["tree"] if det.variant == "tree" else c["nn"] if det.variant == "nn" else (c["tree"] + c["nn"]) / 2
                for key, s_, trial, rp in (("as_logged", score[det.name][sl[i]], data[i]["trial"], resp[sl[i]]),
                                           ("with_fake_cuts", s_cut, c["trial"], c["resp"])):
                    st1 = np.asarray(rp, bool).copy()
                    st1[0] = True
                    al = hold_frames(ema_frames(s_, st1, a), st1, on, on * r, ext)
                    m = ~np.isnan(trial) & ~rp
                    hit[key][0] += int(al[m].sum()); hit[key][1] += int(m.sum())
            self.report["cut_check"] = {k: v[0] / max(v[1], 1) for k, v in hit.items()}
            say("overlay alerts in the trials of held-out normal runs: as logged %.4f, with fake scene cuts %.4f"
                % (self.report["cut_check"]["as_logged"], self.report["cut_check"]["with_fake_cuts"]))
        del score, tree, nn

        # ---- final models on every run
        need = [d.name for d in self.dets if d.variant != "nn"]
        models = fit_trees(list(range(len(runs))), only=need)
        rng = np.random.default_rng(0)
        check = np.sort(rng.choice(N, size=min(1000, N), replace=False))
        for det in self.dets:
            det.model = models[det.name]
            if det.model is not None:
                det.fast = FastScorer(det.model, F[check][:, det.cols])
            elif det.variant != "nn":
                det.variant = "off"  # no attacked frame to learn from
        if any(d.variant in ("nn", "mean") and not d.ov for d in self.dets):
            self.seq.fit(tick_runs, best_epoch)
        else:
            self.seq = None
        if any(d.variant in ("nn", "mean") and d.ov for d in self.dets):
            self.seq_ov.fit(ov_train, best_ov)
        else:
            self.seq_ov = None
        self.reset()
        say("held-out training runs: main %.4f | " % table["main"]
            + " ".join(f"{k} {v['f1']:.3f}" for k, v in self.report["per_attack"].items())
            + f" | without attack context {table['main_without_context']:.4f} | normal frames with alert {table['normal_fpr']:.4%}"
            + " | " + " ".join(f"{d.name}={d.variant}" for d in self.dets)
            + " | fast scorer " + ("on" if all(d.fast is None or d.fast.exact for d in self.dets) else "off"))

    # ---- whole-run scoring (same numbers as stepping through the run)
    def score_data(self, d):
        # Score of every detector for every frame of one run given as frames_data.
        F = d["F"]
        out, p_nn, p_ov = {}, None, None
        if self.seq is not None:
            tk, frame_tick = self._ticks(F, d["t"], d["resp"], names=self.nn_names)
            p_nn = self.seq.predict(tk["X"], tk["reset"])[frame_tick]
        if self.seq_ov is not None:
            tk, frame_tick = self._ticks_ov(F, d["spd"], d["t"], d["resp"])
            p_ov = self.seq_ov.predict(tk["X"], tk["reset"])[frame_tick]
        for det in self.dets:
            if det.variant == "off":
                continue
            s = det.model.predict_proba(F[:, det.cols])[:, 1] if det.variant != "nn" else None
            if det.variant != "tree":
                q = (p_ov if det.ov else p_nn)[:, det.k].astype(float)
                s = q if s is None else (s + q) / 2
            out[det.name] = s
        return out

    def alert_data(self, d, scores=None):
        scores = self.score_data(d) if scores is None else scores
        starts = np.asarray(d["resp"], bool).copy()
        starts[0] = True
        out = np.zeros(len(d["y"]), bool)
        run0 = np.r_[True, np.zeros(len(d["y"]) - 1, bool)]
        for det in self.dets:
            if det.name in scores:
                h = det.hold
                e = ema_frames(scores[det.name], starts, h.alpha)
                a = hold_frames(e, starts, h.on, h.off, h.extend)
                if det.ctx is not None:
                    g = det.loose
                    a = a | (context_frames(a, run0, det.ctx.window, det.ctx.need) & hold_frames(e, starts, g.on, g.off, g.extend))
                out |= a
        return out

    # ---- running
    def reset(self):
        self.tracker.reset()
        self.scene.reset()
        self.ticker.reset()
        for det in self.dets:
            det.hold.reset()
            if det.ctx is not None:
                det.ctx.reset()
                det.loose.reset()
        self.p_nn = self.p_ov = None
        self.first = True  # the next frame is the first of a run
        self.ev = [0.0] * len(EV_POS)
        self.last = {}
        if self.seq is not None:
            self.seq.start()
        if self.seq_ov is not None:
            self.seq_ov.start()

    def step(self, x):
        # same float32 values as the stored training rows: a tree split often sits exactly on such a value
        f = np.asarray(list(self.tracker.update(x)) + list(self.tracker.extra) + self.scene.update(x), np.float32).tolist()
        fo = [f[i] for i in OTHER_IDX]
        resp = bool(x["respawn"])
        if self.seq is not None or self.seq_ov is not None:
            ev = self.ev
            for j, p in enumerate(EV_POS):
                if fo[p] > ev[j]:
                    ev[j] = fo[p]
            age = self.ticker.update(x["sim_t"], resp)
            if age is not None:
                if self.seq is not None:
                    vec = list(fo)
                    for j, p in enumerate(EV_POS):
                        vec[p] = ev[j]
                    self.p_nn = self.seq.step(vec, resp or self.first)
                if self.seq_ov is not None:
                    self.p_ov = self.seq_ov.step(tick_vector(f[:NF], f[NF:NF + len(EXTRA)], float(np.float32(self.tracker.speed)), age),
                                                 resp or self.first)
                self.ev = [0.0] * len(EV_POS)
        self.first = False
        alert, top = False, 0.0
        for det in self.dets:
            if det.variant == "off":
                continue
            s = None
            if det.variant != "nn":
                row = f if det.ov else fo
                s = det.fast(row) if det.fast.exact else float(det.model.predict_proba(np.asarray([row[:NF] if det.ov else row]))[0, 1])
            if det.variant != "tree":
                q = float((self.p_ov if det.ov else self.p_nn)[det.k])
                s = q if s is None else (s + q) / 2
            self.last[det.name] = s
            strict = det.hold.update(s, resp)
            if det.ctx is not None:  # less strict alert once this attack was seen repeatedly
                loose = det.loose.update(s, resp)
                if det.ctx.update(strict) and loose:
                    strict = True
            if strict:
                alert = True
            top = max(top, det.hold.e / det.hold.on)
        return int(alert), float(top)
