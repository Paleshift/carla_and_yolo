##### 공동 연구자 작성 코드 #####
##### 연구 단계: IDS 특징 추출 #####

# 트리 분류기 IDS의 프레임 특징 32개 (x만 사용, 인과적, respawn에서 State를 새로 만듦).
#
# frame_feats(x, state) -> 길이 32 리스트. ids.py의 fit(캐시 생성)과 step이 같은 함수를 쓴다.

##### 기본 라이브러리 #####
from collections import deque

##########

##### 설정값 #####

FEATS = ["dp", "dp0", "dp0_run", "same_det", "luma_mean", "luma_std", "sat_frac", "n_det", "n_tracks", "d_ntracks",
         "h_ratio", "front_conf", "conf_drop_1s", "front_trk_score", "miss_05", "flicker_05", "since_vanish",
         "vanish_dist", "front_dist", "new_near", "new_near_dist", "lat_run", "steer_abs", "speed",
         "dp_max3", "hr_min3", "sat_mean5", "dtr_min10", "dp_max10", "seen_run", "seen_before_vanish", "n_lane"]
F = {k: i for i, k in enumerate(FEATS)}
HEIGHT_M = {0: 1.7, 1: 1.6, 2: 1.5, 3: 1.5, 5: 3.2, 7: 3.0}  # COCO class -> real height
FAR = 50.0
DT = 0.05  # nominal frame time; real frame intervals are NOT used (overlay attack frames run slower = leak)

##########

##### 특징 계산 #####

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u > 0 else 0.0


def est_dist(cls, b):
    h = b[3] - b[1]
    return 320.0 * HEIGHT_M[cls] / h if h > 0 else FAR


def in_lane(cls, b, lane):
    # box overlaps the projected ego lane: car >= 0.6 of box width, person >= 0.3
    w = b[2] - b[0]
    if w <= 0:
        return False
    if not lane:  # shortcut: no lane projection -> middle 30-70 % of the 640-px image
        return 192 <= (b[0] + b[2]) / 2 <= 448
    row = min(lane, key=lambda r: abs(r[0] - b[3]))
    ov = (min(b[2], row[2]) - max(b[0], row[1])) / w
    return ov >= (0.3 if cls == 0 else 0.6)


def front_track(tracks):
    # largest track whose centre is in the middle 30-70 % of the image (same as the frame/glare analysis)
    best = None
    for t in tracks or []:
        b = t[3]
        if 192 <= (b[0] + b[2]) / 2 <= 448 and (best is None or b[3] - b[1] > best[3][3] - best[3][1]):
            best = t
    return best


class State:
    # history needed for the causal features; rebuilt after every respawn
    def __init__(self):
        self.prev = None  # previous label row
        self.dp0_run = 0
        self.dets5 = deque(maxlen=5)  # road boxes of the previous 5 frames
        self.lat = []  # previous frame boxes: (box, run, direction)
        self.conf20 = deque(maxlen=20)
        self.pres10 = deque(maxlen=10)
        self.since = 40
        self.seen, self.seen_before = 0, 0  # frames the front object was seen in a row / before it last vanished
        self.last_dist = FAR
        self.dp3, self.dp10 = deque(maxlen=3), deque(maxlen=10)
        self.hr3, self.sat5, self.dtr10 = deque(maxlen=3), deque(maxlen=5), deque(maxlen=10)


def frame_feats(r, s):
    f = [0.0] * len(FEATS)
    img = r.get("img") or {}
    p = s.prev
    dp = img.get("diff_prev")
    dp = 0.0 if dp is None or p is None else float(dp)  # first frame after a cut has no previous image
    f[F["dp"]] = dp
    f[F["dp0"]] = 1.0 if (p is not None and dp == 0.0) else 0.0
    s.dp0_run = s.dp0_run + 1 if f[F["dp0"]] else 0
    f[F["dp0_run"]] = min(s.dp0_run, 50)
    det = r.get("det_final") or []
    f[F["same_det"]] = 1.0 if (p is not None and det and det == (p.get("det_final") or [])) else 0.0
    f[F["luma_mean"]] = float(img.get("luma_mean") or 0.0)
    f[F["luma_std"]] = float(img.get("luma_std") or 0.0)
    f[F["sat_frac"]] = float(img.get("sat_frac") or 0.0)
    tracks = r.get("tracks") or []
    f[F["n_det"]], f[F["n_tracks"]] = len(det), len(tracks)
    f[F["d_ntracks"]] = len(tracks) - len((p or {}).get("tracks") or []) if p is not None else 0.0

    hr = 1.0
    a, b = front_track(tracks), front_track((p or {}).get("tracks"))
    if a and b and b[3][3] - b[3][1] > 0:
        hr = (a[3][3] - a[3][1]) / (b[3][3] - b[3][1])
    f[F["h_ratio"]] = hr
    f[F["front_trk_score"]] = float(a[2]) if a else 0.0

    ego = r.get("ego") or {}
    lane = r.get("lane") or []
    speed = float(ego.get("speed_kmh") or 0.0)
    f[F["speed"]] = speed
    f[F["steer_abs"]] = abs(float(ego.get("steer") or 0.0))
    road = [(d[0], d[1], d[2]) for d in det if d[0] in HEIGHT_M]
    lane_road = [(c, cf, bx, est_dist(c, bx)) for c, cf, bx in road if in_lane(c, bx, lane)]

    # overlay: front (nearest in-lane) object over time
    fr = min(lane_road, key=lambda x: x[3]) if lane_road else None
    conf = fr[1] if fr else 0.0
    s.conf20.append(conf)
    f[F["front_conf"]] = conf
    f[F["conf_drop_1s"]] = max(s.conf20) - conf
    s.pres10.append(1 if fr else 0)
    pr = list(s.pres10)
    f[F["miss_05"]] = 1.0 - sum(pr) / len(pr)
    f[F["flicker_05"]] = sum(1 for x, y in zip(pr, pr[1:]) if x != y)
    if fr:
        s.since, s.last_dist = 0, fr[3]
        s.seen = min(s.seen + 1, 100)
    else:
        s.since = min(s.since + 1, 40)
        if s.seen:
            s.seen_before, s.seen = s.seen, 0
    f[F["seen_run"]] = s.seen
    f[F["seen_before_vanish"]] = 0 if fr else s.seen_before  # a long-seen object that vanishes is suspicious
    f[F["n_lane"]] = len(lane_road)
    f[F["since_vanish"]] = s.since
    f[F["vanish_dist"]] = max(0.0, min(FAR, s.last_dist - speed / 3.6 * DT * s.since))
    f[F["front_dist"]] = min(FAR, fr[3]) if fr else FAR

    # move_in: an in-lane box within 14 m with no similar box (IoU >= 0.3) in the previous 5 frames
    nd = FAR
    for c, cf, bx, dist in lane_road:
        if dist <= 14 and not any(iou(bx, ob) >= 0.3 for prev in s.dets5 for ob in prev):
            nd = min(nd, dist)
    f[F["new_near"]] = 1.0 if nd < FAR else 0.0
    f[F["new_near_dist"]] = nd
    s.dets5.append([bx for _, _, bx in road])

    # move_out: same box (IoU >= 0.3), height within 10 %, shifted 8-30 % of its width the same way, N frames in a row
    cur, best = [], 0
    for c, cf, bx in road:
        run, dirn = 0, 0
        m = max(s.lat, key=lambda x: iou(bx, x[0]), default=None)
        if m is not None and iou(bx, m[0]) >= 0.3:
            pb, prun, pdir = m
            pw, ph, h = pb[2] - pb[0], pb[3] - pb[1], bx[3] - bx[1]
            if pw > 0 and ph > 0 and abs(h / ph - 1) <= 0.1:
                dx = ((bx[0] + bx[2]) - (pb[0] + pb[2])) / 2 / pw
                if 0.08 <= abs(dx) <= 0.30:
                    dirn = 1 if dx > 0 else -1
                    if prun > 0 and pdir == dirn:
                        run = prun + 1
                    elif in_lane(c, pb, lane) and est_dist(c, pb) <= 25:
                        run = 1
        cur.append((bx, run, dirn))
        best = max(best, run)
    s.lat = cur
    f[F["lat_run"]] = min(best, 50)

    # short windows over spiky onset signals
    s.dp3.append(dp); s.dp10.append(dp); s.hr3.append(hr); s.sat5.append(f[F["sat_frac"]]); s.dtr10.append(f[F["d_ntracks"]])
    f[F["dp_max3"]], f[F["dp_max10"]] = max(s.dp3), max(s.dp10)
    f[F["hr_min3"]] = min(s.hr3)
    f[F["sat_mean5"]] = sum(s.sat5) / len(s.sat5)
    f[F["dtr_min10"]] = min(s.dtr10)
    s.prev = r
    return f
