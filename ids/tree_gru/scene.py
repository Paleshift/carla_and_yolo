##### 공동 연구자 작성 코드 #####
##### 연구 단계: IDS 화면과 상자 변화 특징 #####

# Frame-level features for the image attacks (gamma, glare, freeze) and the box attacks (move_in, move_out).
#
# One Scene per run: update(x) turns the frame into the SCENE vector using this and earlier frames only.
# Nothing here reads a confidence value, a time stamp, the ego speed or the ego position:
#   - confidences of edited boxes sit on fixed steps in this collection (a trace of the experiment code, not of the attack),
#   - frame intervals differ between attacked and clean frames because of how the collection logs them.
# Windows are therefore counted in frames.

##### 기본 라이브러리 #####
import math
import statistics
from collections import deque

##########

##### 설정값 #####

NAN = float("nan")
FOCAL = 320.0
REAL_H = {0: 1.7, 1: 1.6, 2: 1.5, 3: 1.5, 5: 3.2, 7: 3.0}  # COCO id -> real height (m), the brake classes
LANE_OV, LANE_OV_PERSON = 0.6, 0.3
W = 640
MED_N, MED_STEP = 120, 6  # recent level = median of every 6th of the last 120 frames
DIFF_N = 15  # frames for the usual frame-to-frame image change
KEY_N = 40  # frames searched for a replayed image
REPLAY_MIN = 2  # repeated frames in a row, at one lag, that make a replay
CAP_SINCE = 250
CAP_RUN = 200
YOUNG_F = 12  # frames a box counts as newly appeared
MATCH_IOU = 0.3
RIGID_TOL, RIGID_DX = 0.25, 0.5  # box size unchanged within TOL px while its centre moved at least DX px

IMG_ABS = ["luma_mean", "luma_std", "sat_frac", "dark_frac", "lap_mean", "lap_cell_max"]
IMG_DELTA = ["luma_mean", "luma_std", "lap_mean", "sat_frac"]  # change against the previous frame
IMG_LEVEL = IMG_DELTA + ["dark_frac", "lap_cell_max", "bg_ratio", "rg_ratio"]  # change against the recent level
SCENE = (IMG_ABS + ["lap_peak_ratio", "bg_ratio", "rg_ratio"]
         + [f"d1_{n}" for n in IMG_DELTA] + [f"dm_{n}" for n in IMG_LEVEL] + ["diff_rel"]
         + ["same_run", "det_same", "replay_lag", "replay_run", "replay_since", "replay_last_lag", "replay_last_run", "jump_since_replay"]
         + ["n_rel", "n_lane", "n_new", "n_gone", "new_lane_d", "gone_lane_d", "young_lane_n", "young_lane_d",
            "rigid_max_dx", "rigid_n", "frozen_n", "matched_n"]
         + ["lead_d", "lead_w", "lead_h", "lead_dx", "lead_dw", "lead_dh", "lead_iou", "lead_rigid", "rigid_run",
            "lead_age_f", "lead_first_d", "lead_center_off"])
# columns where a value inside a GRU tick must not be lost: the tick takes their largest value since the previous tick
EVENTS = ["same_run", "det_same", "replay_run", "n_new", "n_gone", "lead_rigid", "rigid_run", "rigid_max_dx", "rigid_n", "young_lane_n"]

##########

##### 특징 계산 #####

def lane_span(rows, y):
    if len(rows) < 2 or y < rows[0][0] - 10:
        return None
    i = 1
    while i < len(rows) - 1 and rows[i][0] < y:
        i += 1
    (va, la, ra), (vb, lb, rb) = rows[i - 1], rows[i]
    k = (y - va) / (vb - va) if vb != va else 0.0
    return la + k * (lb - la), ra + k * (rb - ra)


def in_lane(rows, cls, b):
    if len(rows) < 2:
        return 0.35 * W < (b[0] + b[2]) / 2 < 0.65 * W
    sp = lane_span(rows, b[3])
    if sp is None:
        return False
    ov = max(0.0, min(b[2], sp[1]) - max(b[0], sp[0])) / max(b[2] - b[0], 1.0)
    return ov >= (LANE_OV_PERSON if cls == 0 else LANE_OV)


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


class Scene:
    def __init__(self):
        self.reset()

    def reset(self):
        # New run or scene cut: nothing seen before is comparable any more.
        self.i = 0  # frames since the reset
        self.prev_img = None  # IMG_DELTA values of the previous frame
        self.levels = deque(maxlen=MED_N)  # IMG_DELTA values of earlier frames
        self.diffs = deque(maxlen=DIFF_N)
        self.keys = deque()  # (frame index, image key) of the last KEY_N frames
        self.key_at = {}  # image key -> latest frame index
        self.prev_lag = None
        self.replay_run = 0
        self.since = CAP_SINCE
        self.last_lag = 0
        self.last_run = 0
        self.jump = NAN
        self.same_run = 0
        self.prev_det = None
        self.objs = None  # boxes of the previous frame: (box, est_d, in lane, age, first_d)
        self.rigid_run = 0

    def update(self, x):
        if x["respawn"]:
            self.reset()
        im = x["img"]
        out = [float(im[n]) for n in IMG_ABS]
        bgr = im["bgr_mean"]
        out += [im["lap_cell_max"] / max(im["lap_mean"], 1e-6), bgr[0] / max(bgr[1], 1e-6), bgr[2] / max(bgr[1], 1e-6)]

        # ---- image level against the previous frame and the recent level
        cur = [float(im[n]) for n in IMG_DELTA] + [float(im["dark_frac"]), float(im["lap_cell_max"]), out[7], out[8]]
        if self.prev_img is None:
            out += [NAN] * (len(IMG_DELTA) + len(IMG_LEVEL))
        else:
            out += [c - p for c, p in zip(cur[:len(IMG_DELTA)], self.prev_img)]
            sample = list(self.levels)[::-1][::MED_STEP]
            out += [c - statistics.median(s[k] for s in sample) for k, c in enumerate(cur)]
        self.prev_img = cur
        self.levels.append(cur)
        diff = im.get("diff_prev")
        if diff is None or not self.diffs:
            diff_rel = NAN
        else:
            diff_rel = math.log((diff + 0.5) / (statistics.median(self.diffs) + 0.5))
        if diff is not None:
            self.diffs.append(diff)
        out.append(diff_rel)

        # ---- repeated frames: frozen (same as the previous frame) or replayed (same as a frame some frames back)
        self.same_run = min(self.same_run + 1, CAP_RUN) if diff == 0 else 0
        det = x["det_final"]
        det_same = 1.0 if (self.prev_det is not None and det and det == self.prev_det) else 0.0
        self.prev_det = det
        key = (im["luma_mean"], im["luma_std"], im["lap_mean"], im["lap_cell_max"], im["sat_frac"], im["dark_frac"], bgr[0], bgr[1], bgr[2])
        at = self.key_at.get(key)
        lag = self.i - at if at is not None and 2 <= self.i - at <= KEY_N else None
        self.replay_run = 0 if lag is None else (min(self.replay_run + 1, CAP_RUN) if lag == self.prev_lag else 1)
        self.prev_lag = lag
        if self.replay_run >= REPLAY_MIN:
            self.since, self.last_lag, self.last_run, self.jump = 0, lag, self.replay_run, 0.0
        elif self.since < CAP_SINCE:
            self.since += 1
            if self.since >= CAP_SINCE:
                self.jump = NAN
            elif diff_rel == diff_rel and self.replay_run == 0:
                self.jump = max(self.jump, diff_rel)
        self.keys.append((self.i, key))
        self.key_at[key] = self.i
        if len(self.keys) > KEY_N:
            old_i, old_key = self.keys.popleft()
            if self.key_at.get(old_key) == old_i:
                del self.key_at[old_key]
        out += [float(self.same_run), det_same, float(lag or 0), float(self.replay_run), float(self.since),
                float(self.last_lag), float(self.last_run), self.jump]

        # ---- boxes of the brake classes against the previous frame
        rows = x["lane"]
        cur_objs = []
        for c, _conf, b in det:
            if c in REAL_H:
                cur_objs.append([b, REAL_H[c] * FOCAL / max(b[3] - b[1], 1.0), in_lane(rows, c, b), 0, None, None])
        prev = self.objs
        n_new = n_gone = 0
        new_lane_d = gone_lane_d = NAN
        rigid_n, rigid_max, frozen_n, matched_n = 0, 0.0, 0, 0
        if prev is not None:
            pairs = sorted(((iou(o[0], p[0]), a, k) for a, o in enumerate(cur_objs) for k, p in enumerate(prev)), reverse=True)
            used_c, used_p = set(), set()
            for v, a, k in pairs:
                if v < MATCH_IOU:
                    break
                if a in used_c or k in used_p:
                    continue
                used_c.add(a); used_p.add(k)
                o, p = cur_objs[a], prev[k]
                b, pb = o[0], p[0]
                dx = (b[0] + b[2] - pb[0] - pb[2]) / 2
                dw, dh = (b[2] - b[0]) - (pb[2] - pb[0]), (b[3] - b[1]) - (pb[3] - pb[1])
                frozen = abs(dw) < RIGID_TOL and abs(dh) < RIGID_TOL  # a detector never repeats a box size exactly
                rigid = frozen and abs(dx) >= RIGID_DX
                matched_n += 1
                frozen_n += frozen
                o[3], o[4], o[5] = min(p[3] + 1, CAP_SINCE), p[4], (dx, dw, dh, v, rigid)
                if rigid:
                    rigid_n += 1
                    rigid_max = max(rigid_max, abs(dx))
            for a, o in enumerate(cur_objs):
                if a not in used_c:
                    n_new += 1
                    if o[2] and not o[1] >= new_lane_d:
                        new_lane_d = o[1]
            for k, p in enumerate(prev):
                if k not in used_p:
                    n_gone += 1
                    if p[2] and not p[1] >= gone_lane_d:
                        gone_lane_d = p[1]
        for o in cur_objs:
            if o[4] is None:
                o[4] = o[1]  # distance at first sight
        self.objs = cur_objs
        lane_objs = [o for o in cur_objs if o[2]]
        young = [o[1] for o in lane_objs if o[3] < YOUNG_F]
        out += [float(len(cur_objs)), float(len(lane_objs)), float(n_new), float(n_gone), new_lane_d, gone_lane_d,
                float(len(young)), min(young) if young else NAN, rigid_max, float(rigid_n), float(frozen_n), float(matched_n)]
        if lane_objs:
            lead = min(lane_objs, key=lambda o: o[1])
            b = lead[0]
            m = lead[5]
            rigid = bool(m and m[4])
            self.rigid_run = min(self.rigid_run + 1, CAP_RUN) if rigid else 0
            out += [lead[1], b[2] - b[0], b[3] - b[1]]
            out += [m[0], m[1], m[2], m[3]] if m else [NAN] * 4
            out += [float(rigid), float(self.rigid_run), float(lead[3]), lead[4], abs((b[0] + b[2]) / 2 - W / 2) / (W / 2)]
        else:
            self.rigid_run = 0
            out += [NAN] * 7 + [0.0, 0.0, NAN, NAN, NAN]
        self.i += 1
        return out
