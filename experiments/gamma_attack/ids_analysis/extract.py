##### 공동 연구자 작성 코드 #####
##### 연구 단계: 감마 실험 표 추출 #####

# Compact per-frame + per-trial tables from ids-v1 runs (gamma + normal baseline).
#
# Usage: python extract.py <out_dir> <run_dir>...
# Writes <out_dir>/<run>.frames.pkl and <run>.trials.pkl (pandas). Only label keys a car could know
# are used as IDS candidates; ground-truth keys (attack.*, obstacle_det, det_clean, obstacle) are kept
# in separate columns prefixed gt_ for analysis only.

##### 기본 라이브러리 #####
import json, lzma, os, sys
from multiprocessing import Pool

##### 외부 라이브러리 #####
import numpy as np, pandas as pd

##########

##### 설정값 #####

PERSON, CAR_CLS = 0, {2, 3, 5, 7}

##########

##### 프레임과 시도 표 추출 #####

def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def frame_row(r):
    img = r.get("img") or {}
    bgr = img.get("bgr_mean") or [np.nan] * 3
    det = r.get("det_final") or []
    confs = [d[1] for d in det]
    road = [d for d in det if d[0] == PERSON or d[0] in CAR_CLS]
    tracks = r.get("tracks") or []
    ego, brk = r.get("ego") or {}, r.get("brake") or {}
    att = r.get("attack") or {}
    prm = att.get("params") or {}
    obs = r.get("obstacle") or {}
    od = r.get("obstacle_det") or {}
    oa, oc = od.get("attacked") or {}, od.get("clean") or {}
    tr = r.get("trial") or {}
    return dict(
        frame=r["frame"], t=r["t"], respawn=bool(r.get("respawn")),
        # --- IDS input candidates -------------------------------------------------
        luma_mean=img.get("luma_mean"), luma_std=img.get("luma_std"), sat_frac=img.get("sat_frac"),
        dark_frac=img.get("dark_frac"), b=bgr[0], g=bgr[1], r=bgr[2], lap_mean=img.get("lap_mean"),
        lap_cell_max=img.get("lap_cell_max"), diff_prev=img.get("diff_prev"),
        n_det=len(det), n_road=len(road), conf_mean=float(np.mean(confs)) if confs else np.nan,
        conf_max=max(confs) if confs else np.nan,
        conf_road_mean=float(np.mean([d[1] for d in road])) if road else np.nan,
        area_road=sum(area(d[2]) for d in road),
        n_tracks=len(tracks), n_tracks_coast=sum(1 for t in tracks if t[4] > 0),
        speed=ego.get("speed_kmh"), throttle=ego.get("throttle"), brake_cmd=ego.get("brake"),
        autopilot=ego.get("autopilot"), braking=brk.get("braking"), stop_dist=brk.get("stop_dist_m"),
        n_danger=len(brk.get("danger") or []),
        danger_min_m=min((d[2] for d in brk.get("danger") or []), default=np.nan),
        n_coll=len(r.get("collisions") or []),
        # --- ground truth (analysis only) -------------------------------------------
        gt_active=bool(att.get("active")), gt_window=bool(att.get("window")), gt_tick=att.get("tick"),
        gt_contrast=prm.get("contrast"), gt_trial_t=tr.get("t") if tr else np.nan,
        gt_gap=obs.get("gap_m"), gt_kind=obs.get("kind"), gt_obs_vis=r.get("obstacle_visible"),
        gt_obs_conf_att=oa.get("conf"), gt_obs_iou_att=oa.get("iou"),
        gt_obs_conf_clean=oc.get("conf"), gt_obs_iou_clean=oc.get("iou"),
    )


def one(args):
    out, run = args
    name = os.path.basename(run.rstrip("/"))
    rows = []
    with lzma.open(os.path.join(run, "labels.jsonl.xz"), "rt") as f:
        for line in f:
            rows.append(frame_row(json.loads(line)))
    df = pd.DataFrame(rows)
    df.insert(0, "run", name)
    df.to_pickle(os.path.join(out, name + ".frames.pkl"))
    s = json.load(open(os.path.join(run, "summary.json")))
    keep = ["t", "result", "kind", "braked", "speed_at_spawn_kmh", "spawn_gap_m", "brake_gap_m", "stop_gap_m",
            "min_gap_m", "frames_to_effect", "window_frames_open", "window_obstacle_visible",
            "window_obstacle_visible_clean", "gamma_contrast", "blind_start_gap", "blind_start_spd",
            "blind_start_t", "blind_start_braking"]
    tr = pd.DataFrame([{k: x.get(k) for k in keep} for x in s["controlloc"]["trials"]])
    tr.insert(0, "run", name)
    tr.to_pickle(os.path.join(out, name + ".trials.pkl"))
    return name, len(df), len(tr)


if __name__ == "__main__":
    out = sys.argv[1]
    with Pool(min(12, len(sys.argv) - 2)) as p:
        for res in p.imap_unordered(one, [(out, r) for r in sys.argv[2:]]):
            print(*res, flush=True)
