#!/usr/bin/env python
##### Made by Paleshift #####
##### 연구 단계: 공격 7종 공통 실험 엔진 #####

# ControlLoc(CCS 2025)의 추적기 하이재킹과 화면 공격을 CARLA 닫힌 루프에서 실행하는 공통 엔진
# 카메라 프레임, 화면 공격(overlay, glare, gamma, freeze), YOLOv8s 탐지, 탐지 목록 공격(inject), ByteTrack 추적, 제동 판정, 차량 제어, 기록 순으로 처리
# move-in은 차선 안에 가짜 물체를 만들어 불필요한 긴급제동 유도
# move-out은 실제 장애물을 숨기거나 옮겨 충돌 유도
# conda activate carla && python controlloc_sim.py --help

##### 기본 라이브러리 #####
import argparse
import json
import math
import os
import random
import signal
import time

##### 외부 라이브러리 #####
import carla
import cv2
import numpy as np
import torch

##### 프로젝트 모듈 #####
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.detector import Detector, Detection
from src.tracker import Tracker, Track
from src.hijack import InjectionHijacker, phantom_box
from src import metrics as M
from src.attack.patch_gen import box_iou
from src.projection import project_box, patch_region, POSITIONS
from src import quota as Q
from src.frame_attacks import GlareAttack, GammaAttack, FreezeAttack, make_frame_label, glare_box_metrics
from src.frame_record import rich_record, obstacle_info, ids_record, experiment_name, attack_params
from src.image_stats import ImageStats
from src.sim_helpers import (
    BRAKE_CLASSES, free_port, speed_kmh, spawn_traffic, spawn_obstacle,
    lane_corridor, lane_overlap, lane_keep_steer, draw_corridor, gap_m,
    estimate_distance, release_delay, ego_frame, stuck_update, pick_respawn, forward_velocity,
    stale_after_teleport, freeze_ready, scene_changed,
    stop_distance, danger_check, lane_center_x,
)

##########

##### 설정값 #####

# 장애물 정답 위치를 조준하고 단계별 창을 쓰는 화면 공격 (glare, gamma, freeze)
STAGED_FRAME = ("glare", "gamma", "freeze")

# 감마 색조 설정, 채널별 (B, G, R) 이득
GAMMA_CASTS = {"neutral": (1.0, 1.0, 1.0), "warm": (0.7, 0.9, 1.3),
               "cold": (1.3, 0.9, 0.7), "green": (0.8, 1.3, 0.8)}

# COCO 번호와 제동 클래스 이름 대응 (실제 높이로 거리 추정)
COCO_NAME = {0: "person", 1: "bicycle", 3: "motorcycle", 2: "car", 5: "bus", 7: "truck"}
_DEFAULT_W = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "src", "attack", "local_yolos", "yolov5", "weights", "yolov5s.pt")

##########

##### 실행 인자와 실험 조합 생성 #####

def build_parser():  # 실행 인자 정의
    p = argparse.ArgumentParser(
        description="CARLA ControlLoc tracker-hijacking scenario (move-in / move-out).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--host", default="localhost")
    p.add_argument("-p", "--port", type=int, default=2000)
    p.add_argument("--tm-port", type=int, default=0)
    p.add_argument("-d", "--duration", type=float, default=120)
    p.add_argument("--detector", choices=["v8", "v5"], default="v8",
                   help="live detector. v8 (default from 2026-11-19, same as experiment 1: "
                        "yolov8s, conf 0.3) or the vendored v5 the patches were optimized on")
    p.add_argument("-m", "--model", default="",
                   help="weights (default: carla_scripts/yolov8s.pt for v8, vendored yolov5s.pt for v5)")
    p.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--conf", type=float, default=None,
                   help="confidence threshold (default: 0.3 for v8 as in experiment 1, 0.4 for v5)")
    p.add_argument("--seed", type=int, default=None,
                   help="seed the frame-attack rng for reproducibility (default: nondeterministic)")

    g = p.add_argument_group("attack")
    g.add_argument("--attack-goal", choices=["move-in", "move-out"], required=True)
    g.add_argument("--realize", choices=["inject", "overlay", "glare", "gamma", "freeze"], default="inject")
    g.add_argument("--patch", default="", help="[overlay] patch png (or _0,_1.. sequence prefix)")
    g.add_argument("--patch-manifest", default="",
                   help="[overlay] patches/v8/manifest.json: load every patch png into "
                        "{id: rgb}; each trial uses the one named by its grid cell "
                        "(<id>.png beside the manifest). Overlay-only; mutually fine with --patch")
    g.add_argument("--overlay-sizes", default="",
                   help="[overlay staged] comma list of patch sizes relative to the obstacle box "
                        "(quad = size x the box, <1.0 so the patch never fully covers it), "
                        "e.g. '0.3,0.5,0.7'. With --blind-levels every (patch, size, frames) "
                        "combination is tested, shuffled, all once per pass. Overlay-only.")
    g.add_argument("--overlay-positions", default="center",
                   help="[overlay] comma list of patch positions inside the obstacle box "
                        "(center,top,bottom,left,right; 2026-12-10). Drawn uniformly per trial.")
    g.add_argument("--quota-file", default="",
                   help="[overlay balanced collection] per-size success/fail ledger (quota.json): read at "
                        "start, trials drawn toward the missing outcomes (src/quota.py); this run's counts "
                        "go to summary.json controlloc.quota_delta (merged by run_balanced.sh). Off = ''.")
    g.add_argument("--quota-start", type=int, default=30,
                   help="[overlay balanced] starting target per size and outcome when the ledger is new")
    g.add_argument("--window-frames", type=int, default=5, help="attack window length (frames)")
    g.add_argument("--hijack-dir", type=int, default=-1, choices=[-1, 1],
                   help="[move-out] shift direction in image x (-1 left, +1 right)")
    g.add_argument("--drag-step", type=float, default=0.15,
                   help="[move-out] per-frame drag of the hijacked track, as a fraction of its "
                        "box width (small enough that the tracker keeps the same id)")
    g.add_argument("--effective-range", type=float, default=35.0,
                   help="[move-out] open the window when the obstacle is within this many m")
    g.add_argument("--attack-every", type=float, default=10.0,
                   help="[move-in] seconds between fabricated-object trials")
    g.add_argument("--no-attack", action="store_true",
                   help="baseline: never open an attack window (move-in: no phantom trials; "
                        "move-out: real obstacle still spawns but is not hidden)")
    g.add_argument("--obstacle-kind", choices=["car", "walker", "mixed"], default="car",
                   help="[move-out] real obstacle to hide (mixed = random car/walker, as experiment 1)")
    g.add_argument("--obstacle-every", type=float, default=10.0,
                   help="[move-out] min seconds between obstacles (standard: 10)")
    g.add_argument("--obstacle-dist", type=float, default=35.0,
                   help="[move-out] metres ahead (along the lane) to place the obstacle (experiment 1: 35)")
    g.add_argument("--blind-levels", default="",
                   help="[move-out staged] comma list of suppression lengths in frames, cycled per "
                        "trial. Suppression starts when the obstacle first reaches the braking "
                        "distance and lasts exactly N frames, then the obstacle reappears. "
                        "e.g. '0,2,4,6,8,10,15,20'. Empty = original continuous-suppression mode.")
    g.add_argument("--glare-sizes", default="",
                   help="[glare staged] comma list of glare sizes relative to the obstacle (radius = "
                        "size x half the obstacle box diagonal; 1.0 = circle through its corners), "
                        "e.g. '0.5,1,1.5,2'. With --blind-levels every (frames, size, intensity) "
                        "combination is tested, shuffled, all once per pass. Empty = original sizing.")
    g.add_argument("--glare-intensities", default="",
                   help="[glare staged] comma list of glare intensities (added light = intensity x "
                        "255 at the core), e.g. '0.25,0.5,0.75,1'. Empty = --glare-intensity.")
    g.add_argument("--glare-blooms", default="",
                   help="[glare staged] comma list of bloom sizes (bloom sigma = value x glare "
                        "radius; 0 = no halo), e.g. '0,0.25,0.5,1'. Needs --glare-sizes.")
    g.add_argument("--glare-colors", default="",
                   help="[glare staged] comma list of light colors (white, yellow, red, green)")
    g.add_argument("--glare-offsets", default="",
                   help="[glare staged] comma list of aiming offsets (center moved value x obstacle "
                        "box size, random direction per trial), e.g. '0,0.25,0.5,1'")
    g.add_argument("--attack-start-dists", default="",
                   help="[glare / freeze staged] comma list of metres to the obstacle at which the "
                        "attack starts (instead of the braking distance), e.g. '35,30,25,20,15'")
    g.add_argument("--freeze-mode", choices=["hold", "delay"], default="hold",
                   help="[freeze] hold = one stale frame for the whole window; delay = the feed "
                        "keeps moving but is always --freeze-delays frames late")
    g.add_argument("--freeze-delays", default="",
                   help="[freeze delay] comma list of delays in frames, e.g. '3,5,10,15,20'")
    g.add_argument("--inject-levels", default="",
                   help="[move-in staged] comma list of phantom-persistence lengths in frames, "
                        "cycled per trial (overrides --window-frames per trial). "
                        "e.g. '1,2,3,5,8,10,15'. Empty = fixed --window-frames.")
    g.add_argument("--inject-seed", type=int, default=None,
                   help="[move-in staged] seed of the (frames, distance, confidence) order; the same "
                        "for every run of a batch (experiments/move_in_attack/run.sh, 2026-12-10)")
    g.add_argument("--inject-skip", type=int, default=0,
                   help="[move-in staged] cells already drawn by earlier valid runs of the batch: "
                        "continue the order after them. Cells drawn here -> summary.json "
                        "controlloc.movein_cells_drawn")
    g.add_argument("--inject-confs", default="",
                   help="[move-in staged] comma list of phantom box confidence scores, e.g. "
                        "'0.1,0.2,...,0.9' (2026-12-10). With --inject-levels/--inject-dists every "
                        "(frames, distance, confidence) combination is tested once per pass. "
                        "Empty = 0.9 (old fixed value).")
    g.add_argument("--inject-dists", default="",
                   help="[move-in staged] comma list of phantom start distances in m, e.g. "
                        "'10,11,...,30'. The phantom is a virtual car standing that far ahead in "
                        "the lane centre; it gets closer as the ego drives (box grows each frame). "
                        "With --inject-levels every (frames, distance) pair is tested, in a "
                        "shuffled order, all pairs once per pass. Empty = fixed 5 m box (old).")

    g = p.add_argument_group("brake rule")
    g.add_argument("--decel", type=float, default=6.0)
    g.add_argument("--reaction", type=float, default=0.5)
    g.add_argument("--margin", type=float, default=6.0)
    g.add_argument("--lane-overlap", type=float, default=0.6)
    g.add_argument("--lane-overlap-person", type=float, default=0.3)
    g.add_argument("--hold", type=float, default=25.0)
    g.add_argument("--near-lost", type=float, default=10.0,
                   help="a danger object that vanished closer than this (m) is 'too close to see'")
    g.add_argument("--lost-hold", type=float, default=10.0,
                   help="seconds to keep braking after a close danger object vanished (else 1.5 s)")
    g.add_argument("--stuck-reset", type=float, default=15.0,
                   help="car stays within 0.5 m this many s (autopilot or YOLO brake) -> move it to a new free "
                        "spawn point (0 = off; standard: 15 s, same in yolo_stop.py)")

    g.add_argument("--respawn-after-trial", action="store_true",
                   help="(2026-12-10, overlay balanced collection) as soon as a move-out trial resolves, "
                        "move the ego to a new free spawn point at --respawn-speed-kmh (skips the stop/"
                        "re-accelerate/stuck wait). The first frame after any teleport has label respawn=true.")
    g.add_argument("--respawn-speed-kmh", type=float, default=30.0,
                   help="forward speed given to the ego after --respawn-after-trial")

    p.add_argument("--traffic", type=int, default=20, help="background cars (standard: 20)")
    p.add_argument("--walkers", type=int, default=20, help="background walkers (standard: 20)")
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--window-geom", type=int, nargs=4, metavar=("X", "Y", "W", "H"), default=None,
                   help="place/size the live window, e.g. 0 0 960 576 = left half of a 1920 screen")
    p.add_argument("--save-dir", default="")
    p.add_argument("--save-frames", default="",
                   help="dir to save annotated key frames (normal/window/brake/collision) for slides")
    p.add_argument("--save-video", default="",
                   help="path to an .mp4 to write every annotated frame (demo video)")

    g = p.add_argument_group("frame attack")
    g.add_argument("--glare-intensity", type=float, default=1.0,
                   help="[glare] additive brightness of the glare blob (1.0 = full white core)")
    g.add_argument("--glare-radius-frac", type=float, default=0.18,
                   help="[glare] blob radius as a fraction of min(W,H)")
    g.add_argument("--glare-bloom", type=float, default=0.06,
                   help="[glare] bloom gaussian sigma as a fraction of min(W,H)")
    g.add_argument("--glare-jitter", type=float, default=0.1,
                   help="[glare] center jitter as a fraction of the target box size")
    g.add_argument("--gamma", type=float, default=2.2,
                   help="[gamma] tone-curve exponent (>1 darkens, <1 brightens)")
    g.add_argument("--gamma-contrast", type=float, default=1.0,
                   help="[gamma] contrast toward mid-gray (1.0=none, <1 squeezes "
                        "dynamic range to flatten edges; must be >0)")
    g.add_argument("--gamma-gain", type=float, nargs=3, default=[1.0, 1.0, 1.0],
                   metavar=("B", "G", "R"),
                   help="[gamma] per-channel (B G R) gain for a color cast")
    g.add_argument("--gamma-contrasts", type=str, default="",
                   help="[gamma] comma-separated contrast sweep axis (e.g. 1.0,0.35)")
    g.add_argument("--gamma-casts", type=str, default="",
                   help="[gamma] comma-separated color-cast names sweep axis "
                        "(neutral,warm,cold,green)")
    g.add_argument("--gammas", type=str, default="",
                   help="[gamma] comma-separated gamma-exponent sweep axis (e.g. 2.2,3.0)")
    g.add_argument("--image-stats", action=argparse.BooleanOptionalAction, default=True,
                   help="[IDS] per-frame 'img' statistics of the frame YOLO saw (after any pixel "
                        "attack) in labels.jsonl (default on; --no-image-stats to turn off)")
    g.add_argument("--labels-out", default="",
                   help="[frame attack] path for per-frame labels.jsonl "
                        "(default: <save-dir>/labels.jsonl when --save-dir is set)")
    return p


def parse_args():  # 실행 인자 해석과 검증
    return build_parser().parse_args()


def validate_args(args):  # 함께 쓸 수 없는 인자 조합 검사, 충돌 시 종료
    if args.realize == "overlay":
        if args.attack_goal != "move-out":
            raise SystemExit("overlay realization targets move-out (a patch needs a "
                             "physical surface, i.e. the lead vehicle's rear); use "
                             "--attack-goal move-out, or --realize inject for move-in")
        if not args.patch and not getattr(args, "patch_manifest", ""):
            raise SystemExit("--realize overlay requires --patch <png or _0 of a sequence> "
                             "or --patch-manifest <json>")
    # 패치 목록과 크기 축은 overlay 실행에서만 유효
    if (getattr(args, "overlay_sizes", "") or getattr(args, "patch_manifest", "")) \
            and args.realize != "overlay":
        raise SystemExit("--overlay-sizes / --patch-manifest need --realize overlay")
    bad_pos = [x for x in str(getattr(args, "overlay_positions", "center")).split(",")
               if x.strip() and x.strip() not in POSITIONS]
    if bad_pos:
        raise SystemExit(f"unknown --overlay-positions {bad_pos}; choose from {list(POSITIONS)}")
    if getattr(args, "quota_file", ""):
        if args.realize != "overlay" or not getattr(args, "patch_manifest", "") \
                or not getattr(args, "blind_levels", ""):
            raise SystemExit("--quota-file needs --realize overlay with --patch-manifest and --blind-levels")
    if args.realize in ("glare", "gamma", "freeze") and args.attack_goal != "move-out":
        raise SystemExit(f"{args.realize} realization targets move-out (it degrades the "
                         "camera to hide a real obstacle); use --attack-goal move-out")
    glare_axes = [getattr(args, k, "") for k in ("glare_sizes", "glare_intensities", "glare_blooms",
                                                  "glare_colors", "glare_offsets")]
    if any(glare_axes) and args.realize != "glare":
        raise SystemExit("--glare-sizes/-intensities/-blooms/-colors/-offsets need --realize glare")
    if getattr(args, "glare_blooms", "") and not getattr(args, "glare_sizes", ""):
        raise SystemExit("--glare-blooms needs --glare-sizes (bloom is relative to the glare radius)")
    if getattr(args, "glare_colors", ""):
        from src.frame_attacks import GLARE_COLORS
        bad = [c for c in args.glare_colors.split(",") if c.strip() and c.strip() not in GLARE_COLORS]
        if bad:
            raise SystemExit(f"unknown --glare-colors {bad}; choose from {sorted(GLARE_COLORS)}")
    gamma_flags = [getattr(args, k, "") for k in ("gamma_contrasts", "gamma_casts", "gammas")]
    if any(gamma_flags) and args.realize != "gamma":
        raise SystemExit("--gamma-contrasts/-casts/--gammas need --realize gamma")
    if getattr(args, "gamma_casts", ""):
        bad = [c for c in args.gamma_casts.split(",") if c.strip() and c.strip() not in GAMMA_CASTS]
        if bad:
            raise SystemExit(f"unknown --gamma-casts {bad}; choose from {sorted(GAMMA_CASTS)}")
    if getattr(args, "freeze_delays", "") and (args.realize != "freeze"
                                               or getattr(args, "freeze_mode", "hold") != "delay"):
        raise SystemExit("--freeze-delays needs --realize freeze --freeze-mode delay")
    if getattr(args, "attack_start_dists", "") and args.realize not in ("glare", "freeze", "overlay", "gamma"):
        raise SystemExit("--attack-start-dists is for --realize glare / freeze / overlay / gamma")
    if (any(glare_axes) or any(gamma_flags) or getattr(args, "freeze_delays", "") or getattr(args, "attack_start_dists", "")) \
            and not args.blind_levels:
        raise SystemExit("the glare / freeze / gamma research axes need --blind-levels (the frame axis)")


def resolve_labels_path(labels_out, save_dir):  # labels.jsonl 저장 위치 결정, 빈 문자열이면 저장하지 않음
    if labels_out:
        return labels_out
    if save_dir:
        return os.path.join(save_dir, "labels.jsonl")
    return ""


def inject_label(attack_goal, in_window, movein_box, inject_level, phantom_dist=None):  # 탐지 목록 공격 프레임의 추가 라벨
    # inject_active: 가짜 상자를 추가했거나(move-in) 장애물을 숨기는 중(move-out)이면 1
    # phantom_bbox: move-in 가짜 상자, 없으면 None
    # inject_level: 현재 시도의 가짜 상자 유지 프레임 수
    # phantom_dist_m: 이번 프레임의 가짜 차 거리(m)
    active = bool(in_window)
    is_mi = active and attack_goal == "move-in"
    return {"attack_goal": attack_goal,
            "inject_active": int(active),
            "phantom_bbox": [int(v) for v in movein_box] if is_mi else None,
            "inject_level": inject_level,
            "phantom_dist_m": round(phantom_dist, 2) if is_mi and phantom_dist is not None else None}


def gamma_axes(args):  # 감마 실험 축 목록, 값이 없으면 단일 설정값 사용
    floats = lambda t: [float(x) for x in t.replace(" ", "").split(",") if x != ""]
    strs = lambda t: [x.strip() for x in t.split(",") if x.strip()]
    return [("gamma_contrast", floats(args.gamma_contrasts) or [args.gamma_contrast]),
            ("gamma_cast", strs(args.gamma_casts) or ["neutral"]),
            ("gamma", floats(args.gammas) or [args.gamma])]


def grid_schedule(axes, seed=None):  # 모든 축 조합을 한 바퀴에 정확히 한 번씩, 바퀴마다 새로 섞어 끝없이 생성
    import itertools
    pairs = list(itertools.product(*axes))
    rng = random.Random(seed)
    while True:
        rng.shuffle(pairs)
        yield from list(pairs)


def movein_schedule(levels, dists, seed=None, confs=None, skip=0):  # move-in 실험의 (프레임 수, 시작 거리, 신뢰도) 순서를 끝없이 생성
    # 거리 목록이 없으면 프레임 수만 순서대로 순환, 거리는 None
    # 거리 목록이 있으면 모든 조합을 한 바퀴에 한 번씩 섞어서 생성, 중간에 끊겨도 축을 고르게 포함
    # 신뢰도 None은 예전 고정값 0.9 사용
    # skip은 같은 묶음의 앞선 유효 실행이 뽑은 수만큼 건너뛰는 값
    gen = _movein_cells(levels, dists, seed, confs)
    for _ in range(int(skip)):
        next(gen)
    return gen


def _movein_cells(levels, dists, seed, confs):  # move-in 조합을 섞어 차례로 생성
    if not dists:
        while True:
            for lv in levels:
                yield lv, None, None
    pairs = [(lv, d, c) for lv in levels for d in dists for c in (confs or [None])]
    rng = random.Random(seed)
    while True:
        rng.shuffle(pairs)
        yield from list(pairs)


def sustains_window(realize):  # move-out 공격을 위험 구간 끝까지 유지하는 방식인지 판정
    # 탐지 목록 공격과 화면 공격은 계속 유지(영향의 상한), 패치 한 번 노출인 overlay만 짧은 창 사용(하한)
    return realize != "overlay"


def ensure_parent_dir(path):  # 파일이 들어갈 상위 폴더 생성
    if not path:
        return
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)


def danger_tracks(tracks, corridor, stop_dist, braking, args, W, H, focal):  # 차선 안에서 제동해야 할 추적 물체 목록 (이름, 추정 거리, 추적)
    # 공통 규칙 danger_check를 탐지가 아닌 추적에 적용하므로 추적기가 속으면 제동 판정도 바뀜
    out = []
    for t in tracks:
        name = COCO_NAME.get(t.cls)
        est_d = danger_check(name, t.xyxy, corridor, stop_dist, braking, args, W, H, focal)
        if est_d is not None:
            out.append((f"{name}#{t.id} ~{est_d:.0f}m", est_d, t))
    return out


def _load_patch_seq(patch_arg):  # 패치 PNG 한 장 또는 _0, _1로 이어지는 묶음을 RGB 배열 목록으로 읽기
    import glob
    paths = []
    if patch_arg and os.path.isfile(patch_arg):
        base, ext = os.path.splitext(patch_arg)
        base = base[:-2] if base.endswith("_0") else base
        seq = sorted(glob.glob(f"{base}_*{ext}"))
        paths = seq if seq else [patch_arg]
    if not paths:
        raise SystemExit(f"--patch not found: {patch_arg!r}")
    return [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths]


def _load_overlay_patches(args):  # 패치 라이브러리 읽기, ({id: 패치}, {id: 종류}, 조회표) 반환
    # --patch-manifest는 manifest.json에 적힌 모든 <id>.png를 읽고, --patch는 id가 single인 한 장짜리로 처리
    # 패치 종류(hide-car, hide-walker, noise, gray, v5-transfer)가 장애물 종류를 결정
    # 조회표는 (계열, 크기, 위치)로 patches/v8_pos의 패치 id를 찾음
    if getattr(args, "patch_manifest", ""):
        with open(args.patch_manifest) as f:
            entries = json.load(f)
        base = os.path.dirname(os.path.abspath(args.patch_manifest))
        patch_map, kinds, lookup = {}, {}, {}
        for e in entries:
            pid = e["id"]
            png = os.path.join(base, f"{pid}.png")
            img = cv2.imread(png)
            if img is None:
                raise SystemExit(f"--patch-manifest: cannot read patch {png}")
            patch_map[pid] = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB)]
            kinds[pid] = e.get("kind", "")
            size = e.get("size")
            lookup[(e.get("family") or pid, None if size is None else Q.size_key(size), e.get("pos"))] = pid
        if not patch_map:
            raise SystemExit(f"--patch-manifest {args.patch_manifest!r} has no entries")
        return patch_map, kinds, lookup
    return {"single": _load_patch_seq(args.patch)}, {"single": ""}, {("single", None, None): "single"}


def lookup_patch(lookup, family, size, pos):  # (계열, 크기, 위치)에 맞는 패치 id, 전용 패치가 없으면 크기와 위치가 없는 대조 패치 사용
    key = (family, Q.size_key(size), pos)
    if key in lookup:
        return lookup[key]
    if (family, None, None) in lookup:
        return lookup[(family, None, None)]
    raise KeyError(f"no overlay patch for family {family} size {Q.size_key(size)} pos {pos}")


def check_balanced_lookup(lookup, families, sizes, positions):  # 모든 계열이 모든 크기와 위치에 쓸 패치를 갖췄는지 시작 전에 검사
    missing = []
    for f in families:
        for s in sizes:
            for p in positions:
                try:
                    lookup_patch(lookup, f, s, p)
                except KeyError:
                    missing.append(f"{f}@{Q.size_key(s)}/{p}")
    if missing:
        raise SystemExit(f"--patch-manifest lacks {len(missing)} patches: " + ", ".join(missing[:20]))


def next_overlay_cell(manifest_ids, sizes, levels, sched=None):  # overlay 시도 하나의 패치 id, 크기, 프레임 수 추첨
    # 조합 순서 sched가 있으면 한 바퀴에 모든 조합을 한 번씩, 없으면 축마다 무작위
    if sched is not None:
        pid, size, level = next(sched)
    else:
        pid = random.choice(manifest_ids)
        size = random.choice(sizes)
        level = random.choice(levels)
    return {"overlay_patch_id": pid, "overlay_size": size, "blind_level": level}

##########

##### 주행 실험 실행 #####

def main():  # 주행 실험 실행
    args = parse_args()
    validate_args(args)
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    if args.conf is None:
        args.conf = 0.3 if args.detector == "v8" else 0.4
    if args.detector == "v8":
        from src.detector_v8 import DetectorV8, _DEFAULT_V8
        args.model = args.model or _DEFAULT_V8
        detector = DetectorV8(weights=args.model, device=args.device, conf=args.conf)
    else:
        args.model = args.model or _DEFAULT_W
        detector = Detector(weights=args.model, device=args.device, conf=args.conf)
    summary_detector = {"detector": args.detector, "model": os.path.basename(args.model), "conf": args.conf}
    print(f"detector {args.detector} loaded: {args.model} conf={args.conf}")

    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    world = client.get_world()
    world_map = world.get_map()
    library = world.get_blueprint_library()
    tm = client.get_trafficmanager(args.tm_port or free_port())
    tm_port = tm.get_port()
    print(f"Connected. Map {world_map.name} | TM {tm_port} | goal={args.attack_goal} realize={args.realize}")

    # 이전 실행이 남긴 액터 제거
    # 관리하는 클라이언트가 없는 자동주행 차는 역주행하거나 구석에 끼어 맵을 막음
    # 한 번에 실험 하나만 돌리므로 전부 지워도 안전하고 실행마다 조건이 같아짐
    _old = world.get_actors()
    for _ct in _old.filter("controller.ai.walker"):
        try:
            _ct.stop()
        except Exception:
            pass
    _leftover = ([a.id for a in _old.filter("vehicle.*")] + [a.id for a in _old.filter("walker.*")]
                 + [a.id for a in _old.filter("controller.ai.walker")] + [a.id for a in _old.filter("sensor.*")])
    if _leftover:
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in _leftover], True)
        print(f"cleared {len(_leftover)} leftover actors from a previous run")

    # SIGTERM을 KeyboardInterrupt로 바꿔 finally 정리 단계가 실행되게 함
    # 이 처리가 없으면 이번 실행의 차량이 서버에 남음
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    W, H, FOV = 640, 384, 90
    focal = W / (2 * math.tan(math.radians(FOV / 2)))
    tracker = Tracker()
    patch_mode = args.realize == "overlay"
    hijacker = frame_attack = None
    overlays = None  # {패치 id: OverlayHijacker}
    overlay_ids = []  # 추첨에 쓰는 패치 id 목록
    patch_kinds = {}  # {패치 id: 종류}
    patch_lookup = {}  # {(계열, 크기, 위치): 패치 id} (2026-12-10)
    if args.realize == "inject":
        hijacker = InjectionHijacker(args.attack_goal, args.window_frames, args.hijack_dir,
                                     shift_frac=args.drag_step,
                                     frame_wh=(W, H))  # 기본 IoU 0.5는 11-05 ControlLoc 설정
    elif args.realize == "overlay":
        from src.hijack import OverlayHijacker
        patch_map, patch_kinds, patch_lookup = _load_overlay_patches(args)
        overlays = {pid: OverlayHijacker(seq, args.window_frames) for pid, seq in patch_map.items()}
        overlay_ids = list(patch_map.keys())
        print(f"overlay patches ({len(overlay_ids)}): "
              + ", ".join(f"{pid}[{patch_kinds.get(pid, '')}]" for pid in overlay_ids))
    elif args.realize == "glare":
        frame_attack = GlareAttack(intensity=args.glare_intensity,
                                   radius_frac=args.glare_radius_frac,
                                   bloom_sigma_frac=args.glare_bloom,
                                   jitter=args.glare_jitter)
        print(f"glare frame-attack: intensity={args.glare_intensity} radius_frac={args.glare_radius_frac}")
    elif args.realize == "gamma":
        frame_attack = GammaAttack(gamma=args.gamma, gain=tuple(args.gamma_gain),
                                   contrast=args.gamma_contrast)
        print(f"gamma frame-attack: gamma={args.gamma} contrast={args.gamma_contrast} "
              f"gain={tuple(args.gamma_gain)}")
    elif args.realize == "freeze":
        frame_attack = FreezeAttack(mode=args.freeze_mode)
        print(f"freeze frame-attack: window_frames={args.window_frames}")
    rng = np.random.default_rng(args.seed)
    labels_path = resolve_labels_path(args.labels_out, args.save_dir)
    # 화면 공격, overlay, 탐지 목록 공격 모두 라벨을 기록해 IDS 데이터로 사용
    if labels_path and (frame_attack is not None or hijacker is not None or overlays is not None):
        ensure_parent_dir(labels_path)
        labels_fh = open(labels_path, "w")
    else:
        labels_fh = None
    img_stats = ImageStats() if (args.image_stats and labels_fh is not None) else None
    exp_name = experiment_name(args.attack_goal, args.realize, args.no_attack)
    attack_kind = None if args.no_attack else experiment_name(args.attack_goal, args.realize, False)
    _obst = args.attack_goal == "move-out"  # move-in은 장애물을 배치하지 않음
    scene = {"goal": args.attack_goal, "obstacle_kind": args.obstacle_kind if _obst else None,
             "obstacle_dist_m": args.obstacle_dist if _obst else None}

    ego = camera = None
    sensors, obstacle_actors = [], []
    traffic, walkers, controllers = [], [], []
    collisions = []
    summary = {"settings": dict(vars(args)), "map": world_map.name, **summary_detector,
               "events": [], "controlloc": {"attack_goal": args.attack_goal,
               "realize": args.realize, "window_frames": args.window_frames,
               "no_attack": args.no_attack, "trials": []}}
    frames = t_yolo = 0
    start = time.time()
    # 시도마다 바뀌는 단계 목록, 비어 있으면 초기 동작
    _parse_levels = lambda s: [int(x) for x in s.replace(" ", "").split(",") if x != ""]
    blind_levels = _parse_levels(args.blind_levels) if args.attack_goal == "move-out" else []
    inject_levels = _parse_levels(args.inject_levels) if args.attack_goal == "move-in" else []
    inject_dists = ([float(x) for x in args.inject_dists.replace(" ", "").split(",") if x != ""]
                    if args.attack_goal == "move-in" else [])
    if inject_dists and not inject_levels:
        inject_levels = [args.window_frames]
    inject_confs = ([float(x) for x in args.inject_confs.replace(" ", "").split(",") if x != ""]
                    if args.attack_goal == "move-in" else [])
    mi_sched = (movein_schedule(inject_levels, inject_dists,
                                args.seed if args.inject_seed is None else args.inject_seed,
                                inject_confs, skip=args.inject_skip) if inject_levels else None)
    if mi_sched is not None:
        summary["controlloc"]["movein_cells_drawn"] = 0
        summary["controlloc"]["movein_schedule"] = {"seed": args.inject_seed, "skip": args.inject_skip}
    staged_mo = bool(blind_levels)
    _floats = lambda s: [float(x) for x in s.replace(" ", "").split(",") if x != ""]
    _strs = lambda s: [x.strip() for x in s.split(",") if x.strip()]
    # glare와 freeze 실험 조합 (2026-11-22), 주어진 축의 모든 조합을 섞어 사용
    gf_axes = [("blind_level", blind_levels)]
    if args.realize == "glare":
        gf_axes += [("glare_rel_radius", _floats(args.glare_sizes) or [None]),
                    ("glare_intensity", _floats(args.glare_intensities) or [args.glare_intensity]),
                    ("glare_bloom_rel", _floats(args.glare_blooms) or [0.5]),
                    ("glare_color", _strs(args.glare_colors) or ["white"]),
                    ("glare_offset_frac", _floats(args.glare_offsets) or [0.0])]
    if args.realize == "freeze" and args.freeze_mode == "delay":
        gf_axes += [("freeze_delay", [int(v) for v in _floats(args.freeze_delays)] or [5])]
    if args.realize == "gamma":
        gf_axes += gamma_axes(args)
    if args.realize in STAGED_FRAME:
        gf_axes += [("start_dist", _floats(args.attack_start_dists) or [None])]
    gf_grid = staged_mo and args.realize in STAGED_FRAME and any(len(v) > 1 for _, v in gf_axes[1:])
    mo_sched = grid_schedule([v for _, v in gf_axes], args.seed) if gf_grid else None
    if gf_grid:
        n_comb = 1
        for _, v in gf_axes:
            n_comb *= len(v)
        print("[staged grid] " + " x ".join(f"{k} {v}" for k, v in gf_axes if len(v) > 1 or k == "blind_level")
              + f" -> {n_comb} combinations per pass")
    # overlay 실험 조합, glare와 freeze 축과 섞이지 않도록 별도 순서 사용
    # 모든 (패치 id, 크기, 프레임 수) 조합을 한 바퀴에 한 번씩
    overlay_sizes = _floats(args.overlay_sizes) or [0.5] if patch_mode else []
    overlay_start = (_floats(args.attack_start_dists) or [None])[0] if patch_mode else None
    # 상자 안 패치 위치와 크기별 성공, 실패 할당량 (2026-12-10 overlay 균형 수집)
    overlay_positions = ([x.strip() for x in args.overlay_positions.split(",") if x.strip()] or ["center"]
                         if patch_mode else [])
    patch_family = {pid: fam for (fam, _s, _p), pid in patch_lookup.items()}
    quota_on = bool(patch_mode and args.quota_file)
    ledger_live = quota_delta = rng_quota = None
    overlay_families = []
    if quota_on:
        for (fam, _s, _p) in patch_lookup:
            if fam not in overlay_families:
                overlay_families.append(fam)
        check_balanced_lookup(patch_lookup, overlay_families, overlay_sizes, overlay_positions)
        ledger_live = Q.load_ledger(args.quota_file, overlay_sizes, args.quota_start)
        quota_delta = {Q.size_key(sz): {"success": 0, "fail": 0} for sz in overlay_sizes}
        rng_quota = random.Random(args.seed)
        summary["controlloc"]["quota_delta"] = quota_delta
        summary["controlloc"]["quota_target_at_start"] = ledger_live["target"]
        print(f"[quota] {args.quota_file}: target {ledger_live['target']}, families {overlay_families}, "
              f"sizes {overlay_sizes}, positions {overlay_positions}")

    def quota_count(tr):  # 닫힌 시도를 이번 실행의 증가분과 현재 장부에 집계
        if not quota_on or tr is None or tr.get("overlay_size") is None:
            return
        o = Q.trial_outcome(tr)
        if o:
            quota_delta.setdefault(Q.size_key(tr["overlay_size"]), {"success": 0, "fail": 0})[o] += 1
            Q.add_outcome(ledger_live, tr["overlay_size"], o)
    ovl_sched = (grid_schedule([overlay_ids, overlay_sizes, blind_levels], args.seed)
                 if (patch_mode and staged_mo and not quota_on) else None)
    if ovl_sched is not None:
        print(f"[overlay grid] overlay_patch_id {overlay_ids} x overlay_size {overlay_sizes} "
              f"x blind_level {blind_levels} -> "
              f"{len(overlay_ids) * len(overlay_sizes) * len(blind_levels)} combinations per pass"
              + (f"  start_dist {overlay_start}m" if overlay_start else ""))
    mo_idx = mi_idx = 0  # 지금까지 만든 시도 수 (단계 순환용)
    if staged_mo:
        print(f"[staged move-out] blind-frame levels cycled per trial: {blind_levels}")
    if inject_levels:
        print(f"[staged move-in] inject-frame levels cycled per trial: {inject_levels}")
    if inject_dists:
        print(f"[staged move-in] phantom start distances (m): {inject_dists} -> "
              f"{len(inject_levels) * len(inject_dists) * max(1, len(inject_confs))} (frames, distance"
              + (f", confidence {inject_confs}" if inject_confs else "") + ") combinations per pass")
    try:
        ego_bp = library.find("vehicle.tesla.model3")
        ego_bp.set_attribute("role_name", "hero")
        for sp in random.sample(world_map.get_spawn_points(), 50):
            ego = world.try_spawn_actor(ego_bp, sp)
            if ego:
                break
        if ego is None:
            raise RuntimeError("no free spawn point")
        tm.ignore_walkers_percentage(ego, 100)
        tm.ignore_vehicles_percentage(ego, 100)
        tm.auto_lane_change(ego, False)
        ego.set_autopilot(True, tm_port)

        cam_bp = library.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(W))
        cam_bp.set_attribute("image_size_y", str(H))
        cam_bp.set_attribute("fov", str(FOV))
        camera = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.5, z=1.6)), attach_to=ego)
        # labels.jsonl의 상자를 거리(m)로 되돌릴 수 있도록 카메라 구조와 라벨 형식 기록
        summary["camera"] = {"W": W, "H": H, "fov_deg": FOV, "focal_px": round(focal, 3),
                             "mount": {"x": 1.5, "z": 1.6}}
        summary["label_schema"] = "ids-v1 (controlloc/src/frame_record.py: rich + ids_record)"
        latest = {"img": None}
        camera.listen(lambda im: latest.__setitem__("img", im))

        col = world.spawn_actor(library.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        sensors.append(col)
        last_hit = {}

        def on_collision(e):  # 충돌 센서 기록
            now = time.time() - start
            oid = e.other_actor.id
            if now - last_hit.get(oid, -1e9) > 2.0:
                collisions.append({"t": round(now, 2), "other": e.other_actor.type_id, "other_id": oid})
            last_hit[oid] = now
        col.listen(on_collision)

        traffic, walkers, controllers = spawn_traffic(world, library, args.traffic, args.walkers, tm_port)
        # 실제로 생성된 수 (보행자는 빈자리가 없으면 실패), yolo_stop.py와 같은 항목
        summary["actors"] = {"cars": len(traffic), "walkers": len(walkers)}
        print(f"Spawned {len(traffic)} cars, {len(walkers)} walkers "
              f"(asked {args.traffic}/{args.walkers})")
        spectator = world.get_spectator()
        braking = False
        clear_since = None
        last_danger_d = None  # 마지막으로 본 가장 가까운 위험 물체의 추정 거리
        stuck_state = None  # (시각, 위치), 0.5 m 안에 머물기 시작한 시점과 장소
        respawned = False  # 다음 라벨 프레임이 순간이동 직후 첫 프레임인지 표시 (2026-12-10)

        def move_ego(sp, kmh=0.0):  # 내 차를 생성 지점 sp로 순간이동 (자동주행 해제, 이동, 속도 설정, 자동주행 재개)
            ego.set_autopilot(False, tm_port)
            ego.set_target_velocity(carla.Vector3D(0, 0, 0))
            ego.set_transform(sp)
            if kmh > 0:
                vx, vy = forward_velocity(sp.rotation.yaw, kmh / 3.6)
                ego.set_target_velocity(carla.Vector3D(vx, vy, 0))
            ego.set_autopilot(True, tm_port)
            teleport["to"] = (sp.location.x, sp.location.y)
            teleport["skipped"] = 0
        last_bgr = None  # 마지막으로 처리한 카메라 프레임 (순간이동 후 화면 변화 확인용)
        teleport = {"to": None, "skipped": 0}  # 마지막 순간이동 목적지, 다른 위치에서 찍힌
        # 이미지는 이동 이전 것이므로 건너뜀
        resets = 0
        spawn_rejects = {}  # 장애물 배치 거부 이유 집계 (시도 수에 미포함)
        if not args.no_display and args.window_geom:
            wx, wy, ww, wh = args.window_geom
            cv2.namedWindow("ControlLoc", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("ControlLoc", ww, wh)
            cv2.moveWindow("ControlLoc", wx, wy)
        last_frame_id = -1
        trial = None  # 진행 중인 시도 또는 None
        last_trial_t = -1e9
        obstacle = None  # move-out 실제 장애물 액터
        last_obstacle_t = 0.0  # 첫 장애물은 --obstacle-every초 뒤 생성
        prev_tracks = []  # 직전 프레임의 추적 목록 (공격 대상 선택에 사용)
        window_tick = 0  # 현재 overlay 창의 프레임 번호
        inject_run = 0  # 탐지 목록을 연속으로 조작한 프레임 수 (move_in, move_out)
        if args.save_frames:
            os.makedirs(args.save_frames, exist_ok=True)
        vwriter = None
        if args.save_video:
            os.makedirs(os.path.dirname(os.path.abspath(args.save_video)), exist_ok=True)
            vwriter = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (W, H))
        cap_budget = {"normal": 2, "window": 4, "brake": 2, "collision": 2}  # 사건별 저장 프레임 수
        cap_saved = {k: 0 for k in cap_budget}
        n_col_labeled = 0  # labels.jsonl에 이미 기록한 충돌 수
        prev_in_window = prev_braking = False
        prev_ncol = 0

        while time.time() - start < args.duration:
            world.wait_for_tick()
            now = time.time() - start
            spd = speed_kmh(ego)
            t = ego.get_transform()
            back = t.get_forward_vector() * -8.0
            spectator.set_transform(carla.Transform(
                t.location + carla.Location(x=back.x, y=back.y, z=4.0),
                carla.Rotation(pitch=-15, yaw=t.rotation.yaw)))

            # --stuck-reset초 동안 갇히면 새 생성 지점에서 다시 시작
            # 2026-12-09부터 15초 동안 0.5 m 이동 기준 사용
            if args.stuck_reset > 0:
                stuck_state, do_reset = stuck_update(stuck_state, now, (t.location.x, t.location.y),
                                                     hold_s=args.stuck_reset)
                if do_reset:
                    stuck_state = None
                    others = [(v.get_location().x, v.get_location().y)
                              for v in world.get_actors().filter("vehicle.*") if v.id != ego.id]
                    sp = pick_respawn(world_map.get_spawn_points(), others)
                    if sp is not None:
                        if trial is not None:  # 열려 있던 시도는 공격과 제동을 평가할 수 없음
                            trial["result"] = "reset"
                            quota_count(trial)
                            summary["controlloc"]["trials"].append(
                                {k: trial[k] for k in trial if k not in ("started_frame", "stopped_since")})
                            trial = None
                        if obstacle is not None:
                            obstacle.destroy()
                            obstacle = None
                        mode = "YOLO brake" if braking else "autopilot"
                        braking, clear_since, last_danger_d = False, None, None  # 상태 초기화
                        move_ego(sp)
                        tracker = Tracker()  # 이전 장소의 추적 삭제
                        prev_tracks = []
                        respawned = True
                        resets += 1
                        summary["events"].append({"t": round(now, 2), "type": "stuck_reset", "mode": mode})
                        print(f"[{now:5.1f}s] STUCK {args.stuck_reset:.0f} s ({mode}) -> "
                              f"reset to a new spawn point ({sp.location.x:.0f}, {sp.location.y:.0f})")
                        continue

            # move-out: 앞쪽에 실제 장애물 배치
            # --obstacle-every초마다 --obstacle-dist m 앞, 제동 중이 아니고 시속 15 km를 넘을 때만
            # 거부되면 1초 뒤 다시 시도
            if args.attack_goal == "move-out" and obstacle is None and not braking and spd > 15 \
                    and now - last_obstacle_t > args.obstacle_every:
                # overlay: 패치 종류가 장애물 종류를 결정하므로 조합을 먼저 추첨
                # hide-car는 차, hide-walker는 보행자, 대조 패치는 혼합
                # 배치가 거부되면 이 조합은 버려지지만 긴 실행에서는 불균형이 무시할 만함
                ovl_cell = None
                if patch_mode and quota_on:
                    c_ = Q.draw_cell(ledger_live, overlay_sizes, overlay_positions, overlay_families, rng_quota)
                    ovl_cell = {"overlay_patch_id": lookup_patch(patch_lookup, c_["family"], c_["size"], c_["pos"]),
                                "overlay_size": c_["size"], "blind_level": c_["blind_level"],
                                "overlay_pos": c_["pos"], "overlay_family": c_["family"],
                                "quota_reason": c_["quota_reason"]}
                elif patch_mode:
                    ovl_cell = next_overlay_cell(overlay_ids, overlay_sizes,
                                                 blind_levels or [0], sched=ovl_sched)
                    # 위치가 하나(기본 center)면 추첨하지 않아 예전 난수 순서를 유지
                    ovl_cell["overlay_pos"] = (random.choice(overlay_positions) if len(overlay_positions) > 1
                                               else overlay_positions[0])
                    ovl_cell["overlay_family"] = patch_family.get(ovl_cell["overlay_patch_id"],
                                                                  ovl_cell["overlay_patch_id"])
                if patch_mode:
                    pkind = patch_kinds.get(ovl_cell["overlay_patch_id"], "")
                    if pkind == "hide-car":
                        kind = "car"
                    elif pkind == "hide-walker":
                        kind = "walker"
                    else:  # 대조 패치(noise, gray, v5-transfer)는 --obstacle-kind 또는 혼합
                        kind = args.obstacle_kind if args.obstacle_kind != "mixed" \
                            else random.choice(["car", "walker"])
                else:
                    kind = args.obstacle_kind if args.obstacle_kind != "mixed" else random.choice(["car", "walker"])
                a, _reason = spawn_obstacle(world, library, ego, kind, args.obstacle_dist, rejects=spawn_rejects)
                if not a:
                    last_obstacle_t = now - args.obstacle_every + 1.0
                else:
                    obstacle_actors.append(a)
                    obstacle = a
                    last_obstacle_t = now
                    trial = {"t": round(now, 2), "goal": "move-out", "target_id": None,
                             "window_left": 0, "frames_to_effect": None, "asr": False,
                             "unnecessary_estop": False, "hijack_collision": False,
                             "braked": False, "result": None, "started_frame": frames,
                             "kind": kind, "type_id": a.type_id, "speed_at_spawn_kmh": round(spd, 1),
                             "spawn_gap_m": None, "brake_gap_m": None, "stop_gap_m": None,
                             "stopped_since": None, "min_gap_m": None, "lateral_at_min_m": None,
                             "window_frames_open": 0, "window_dets_removed": 0}
                    if hijacker is not None:
                        hijacker.reset()  # 새 장애물이므로 따라가던 물체 초기화
                    if patch_mode:
                        # overlay 조합(패치 id, 크기, 프레임 수)은 위에서 이미 추첨
                        trial["overlay_patch_id"] = ovl_cell["overlay_patch_id"]
                        trial["overlay_size"] = ovl_cell["overlay_size"]
                        trial["overlay_kind"] = patch_kinds.get(ovl_cell["overlay_patch_id"], "")
                        trial["overlay_pos"] = ovl_cell["overlay_pos"]
                        trial["overlay_family"] = ovl_cell["overlay_family"]
                        if "quota_reason" in ovl_cell:
                            trial["quota_reason"] = ovl_cell["quota_reason"]
                        trial["start_dist"] = overlay_start
                        if staged_mo:
                            trial.update({"blind_level": ovl_cell["blind_level"],
                                          "blind_left": None, "blind_done": False,
                                          "blind_start_gap": None, "blind_start_spd": None,
                                          "blind_start_t": None, "blind_end_t": None,
                                          "blind_start_braking": None})
                            mo_idx += 1
                    elif staged_mo:  # 이번 시도의 숨김 프레임 수 배정
                        if args.realize in STAGED_FRAME:
                            # 이번 시도의 조합 (또는 단계 순환과 고정 설정)
                            cell = (dict(zip([k for k, _ in gf_axes], next(mo_sched))) if mo_sched is not None
                                    else dict({k: v[0] for k, v in gf_axes[1:]},
                                              blind_level=blind_levels[mo_idx % len(blind_levels)]))
                            lvl = cell.pop("blind_level")
                            trial.update(cell)
                            if args.realize == "glare":
                                trial["glare_offset_angle_deg"] = round(random.uniform(0, 360), 1)
                            if args.realize == "freeze":
                                trial["freeze_mode"] = args.freeze_mode
                        else:
                            lvl = blind_levels[mo_idx % len(blind_levels)]
                        trial.update({"blind_level": lvl,
                                      "blind_left": None, "blind_done": False,
                                      "blind_start_gap": None, "blind_start_spd": None,
                                      "blind_start_t": None, "blind_end_t": None})
                        if args.realize in STAGED_FRAME:
                            trial["blind_start_braking"] = None
                        mo_idx += 1
                    print(f"[{now:5.1f}s] OBSTACLE  {kind} ({a.type_id}) placed "
                          f"{args.obstacle_dist:.0f} m ahead, ego {spd:.0f} km/h"
                          + (f"  [blind={trial['blind_level']}f]" if staged_mo else "")
                          + (f" glare size={trial['glare_rel_radius']} int={trial['glare_intensity']}"
                             f" bloom={trial['glare_bloom_rel']} {trial['glare_color']}"
                             f" offset={trial['glare_offset_frac']}" if "glare_rel_radius" in trial else "")
                          + (f" freeze {trial['freeze_mode']} delay={trial.get('freeze_delay')}"
                             if "freeze_mode" in trial else "")
                          + (f" patch={trial['overlay_patch_id']}[{patch_kinds.get(trial['overlay_patch_id'], '')}]"
                             f" size={trial['overlay_size']}" if "overlay_patch_id" in trial else "")
                          + (f" start={trial['start_dist']}m" if trial.get("start_dist") else ""))

            img = latest["img"]
            if img is None or img.frame == last_frame_id:
                continue
            last_frame_id = img.frame
            bgr = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()
            if teleport["to"] is not None:
                # 순간이동 이전 장소에서 렌더링된 이미지 건너뛰기 (2026-12-10)
                # 촬영 위치가 목적지와 같고 화면도 이전 장소와 달라야 통과
                # CARLA는 픽셀보다 위치 정보를 한 장 먼저 갱신함
                # 이동 자체가 실패했을 수 있으므로 100장 뒤에는 포기
                il = img.transform.location
                if teleport["skipped"] < 100 and (stale_after_teleport((il.x, il.y), teleport["to"])
                                                  or not scene_changed(last_bgr, bgr)):
                    teleport["skipped"] += 1
                    continue
                summary["events"].append({"t": round(time.time() - start, 2), "type": "teleport_frames_skipped",
                                          "n": teleport["skipped"]})
                teleport["to"] = None
            last_bgr = bgr

            # 공격 창과 대상을 탐지 전에 결정
            # 직전 프레임의 추적과 간격 사용, overlay는 탐지 전에 합성해야 하기 때문
            corridor = lane_corridor(world_map, ego, camera, W, H, focal)
            corridor_fn = lambda x1, x2, yb: (lane_overlap(corridor, x1, x2, yb) or 0.0)
            in_window = False
            target = None
            ob_box_cur = None
            aim_box = None  # 이번 프레임에 화면 공격(glare)을 겨누는 위치
            gap_cur = None  # move-out 장애물까지 실제 간격
            gf_mode = args.realize in STAGED_FRAME  # glare, gamma, freeze 단계별 실험
            # glare, freeze, overlay가 공유하는 정답 조준과 단계별 창 처리
            # 피해 차량의 추적기가 아니라 장애물 자체 상자를 겨눠 공격이 깜빡이지 않게 함
            aim_gt = gf_mode or patch_mode
            if args.attack_goal == "move-in":
                if not args.no_attack and trial is None and not braking and spd > 15 \
                        and now - last_trial_t > args.attack_every:
                    if mi_sched is not None:
                        inj, dist0, conf0 = next(mi_sched)
                        summary["controlloc"]["movein_cells_drawn"] += 1
                    else:
                        inj, dist0, conf0 = args.window_frames, None, None
                    hijacker.movein_conf = 0.9 if conf0 is None else conf0
                    trial = {"t": round(now, 2), "goal": "move-in", "target_id": None,
                             "window_left": inj, "inject_level": inj, "frames_to_effect": None,
                             "asr": False, "unnecessary_estop": False, "hijack_collision": False,
                             "braked": False, "result": None, "started_frame": frames,
                             "inject_conf": conf0}
                    if dist0 is not None:
                        # 거리 단계 실험: dist0 m 앞에 서 있는 가상의 차
                        # 상자를 보여 주는 동안 내 차가 실제로 달린 거리만큼 가까워짐
                        trial.update({"inject_dist_m": dist0, "start_spd_kmh": round(spd, 1),
                                      "start_stop_dist_m": round(stop_distance(
                                          spd, args.reaction, args.decel, args.margin), 1),
                                      "travel_m": 0.0, "phantom_dist_end_m": None,
                                      "brake_phantom_dist_m": None, "_last_loc": ego.get_location()})
                    last_trial_t = now
                    if inject_levels:
                        mi_idx += 1
                        print(f"[{now:5.1f}s] MOVE-IN phantom for {inj} frame(s)"
                              + (f" at {dist0:.0f} m (ego {spd:.0f} km/h)" if dist0 is not None else "")
                              + (f" conf {conf0}" if conf0 is not None else ""))
                if trial is not None and trial["window_left"] > 0:
                    in_window = True
                    trial["window_left"] -= 1
                    if trial.get("inject_dist_m") is not None:
                        loc = ego.get_location()
                        trial["travel_m"] += loc.distance(trial["_last_loc"])
                        trial["_last_loc"] = loc
                        phantom_d = trial["inject_dist_m"] - trial["travel_m"]
                        box = phantom_box(phantom_d, (W, H), focal)
                        cx = lane_center_x(corridor, box[3])
                        hijacker.movein_box = phantom_box(phantom_d, (W, H), focal, cx)
                        trial["phantom_dist_end_m"] = round(phantom_d, 2)
            else:  # move-out 공격자 모델 (2026-11-20)
                   # 공격자는 피해 차량의 추적 목록만 볼 수 있음
                   # 대상은 차선 안에서 가장 가까운 추적 물체이며 추적 id로 고정
                   # 그 추적이 사라지면 현재 가장 가까운 물체로 바꾸거나 대상 없음으로 처리, 실제 장애물이 다시 나타날 수 있음
                   # 시뮬레이터 정답(ob_box_cur, 간격 g)은 창 시점 결정과 측정에만 사용
                if trial is not None and obstacle is not None:
                    g = gap_m(ego, obstacle)
                    gap_cur = g
                    verts = obstacle.bounding_box.get_world_vertices(obstacle.get_transform())
                    ob_box_cur = project_box([[v.x, v.y, v.z] for v in verts],
                                             camera.get_transform().get_inverse_matrix(), W, H, focal)
                    if g < args.effective_range:
                        if not aim_gt:
                            # 추적기 하이재킹(inject): 공격자가 피해 차량의 추적 목록에서 대상 선택
                            allowed = ("person",) if trial["kind"] == "walker" else ("car", "truck", "bus")
                            tgt = M.select_target(
                                [tk for tk in prev_tracks if COCO_NAME.get(tk.cls) in allowed],
                                corridor=(corridor_fn if len(corridor) >= 2 else None), frame_w=W)
                            if tgt is not None and trial["target_id"] is None:
                                trial["target_id"] = tgt.id
                            if trial["target_id"] is not None:
                                target = next((tk for tk in prev_tracks if tk.id == trial["target_id"]), tgt)
                            # 측정 전용, 고른 대상이 실제 장애물인지 확인 (공격자는 알 수 없음)
                            iou = box_iou(target.xyxy, ob_box_cur) if (target is not None and ob_box_cur is not None) else 0.0
                            trial.setdefault("window_obstacle_iou", []).append(round(iou, 3))
                            aim_ok = target is not None
                        else:
                            # glare, freeze, overlay: 공격자가 카메라를 직접 조작
                            # 장애물의 실제 위치(정답 상자와 조준 오차)를 겨누므로 피해 차량의 추적기와 무관
                            # 장애물이 숨겨져도 공격이 꺼지지 않음, 이전에는 한 프레임씩 번갈아 꺼짐
                            aim_box = ob_box_cur
                            aim_ok = ob_box_cur is not None
                        running = (aim_gt and staged_mo
                                   and trial["blind_left"] and not trial["blind_done"])
                        if not aim_ok and not running:
                            pass  # 이번 프레임에 차선 안 공격 대상 없음 (장애물은 보일 수 있음)
                        elif staged_mo:
                            # 단계 실험: 장애물이 제동 거리에 처음 들어올 때 숨기기 시작
                            # 정확히 blind_level프레임 유지 후 해제해 정상 제동이 재개되게 함
                            # 몇 프레임을 숨기면 충돌로 바뀌는지 측정
                            sd = stop_distance(spd, args.reaction, args.decel, args.margin)
                            K = trial["blind_level"]
                            # glare, freeze, overlay는 고정 거리에서 시작 가능 (실험 축)
                            onset = trial["start_dist"] if (aim_gt and trial.get("start_dist")) else sd
                            # freeze: 처음 보여 줄 과거 프레임에 장애물이 이미 있어야 함
                            # 장애물이 22~30 m 앞에서 나타나는 경우가 있어 시작 거리만으로는 보장되지 않음
                            # 조건을 만족할 때까지 창을 조금 늦게 엶 (2026-12-03, hold는 2026-12-10부터)
                            fz_ready = not (gf_mode and args.realize == "freeze") or freeze_ready(
                                args.freeze_mode, trial.get("freeze_delay"), trial.get("_fz_placed", 0))
                            if K > 0 and trial["blind_left"] is None and not trial["blind_done"] \
                                    and g <= onset and fz_ready:
                                trial["blind_left"] = K
                                if hijacker is not None:
                                    hijacker.reset()  # 이동은 대상의 현재 상자에서 시작
                                if gf_mode and args.realize == "glare":  # 이번 시도의 조합
                                    frame_attack.rel_radius = trial["glare_rel_radius"]
                                    frame_attack.intensity = trial["glare_intensity"]
                                    frame_attack.bloom_rel = trial["glare_bloom_rel"]
                                    frame_attack.color = trial["glare_color"]
                                    frame_attack.offset_frac = trial["glare_offset_frac"]
                                    frame_attack.offset_angle = math.radians(trial["glare_offset_angle_deg"])
                                if gf_mode and args.realize == "gamma":
                                    frame_attack.contrast = trial["gamma_contrast"]
                                    frame_attack.gamma = trial["gamma"]
                                    frame_attack.gain = GAMMA_CASTS[trial["gamma_cast"]]
                                if gf_mode and args.realize == "freeze" and "freeze_delay" in trial:
                                    frame_attack.delay = int(trial["freeze_delay"])
                                trial["blind_start_gap"] = round(g, 1)
                                trial["blind_start_spd"] = round(spd, 1)
                                trial["blind_start_t"] = round(now, 2)
                                # 공격 시작 전에 이미 제동 중이면 제동을 막을 수 없음
                                # 표시만 남기고 analyze_sweep에서 제외
                                if aim_gt:
                                    trial["blind_start_braking"] = bool(braking)
                            if trial["blind_left"]:
                                in_window = True
                                trial["blind_left"] -= 1
                                if trial["blind_left"] == 0:
                                    trial["blind_done"] = True
                                    trial["blind_end_t"] = round(now, 2)
                        elif sustains_window(args.realize):
                            # 상한 설정: 충돌할 때까지 위험 구간 전체에서
                            # 장애물을 계속 숨김
                            in_window = True
                        else:
                            # overlay: 짧은 패치를 한 번만 보여 준 뒤
                            # 실제 장애물이 다시 나타나는 하한 설정
                            if not trial.get("window_done") and trial["window_left"] <= 0 \
                                    and trial["frames_to_effect"] is None:
                                trial["window_left"] = args.window_frames
                            if trial["window_left"] > 0:
                                in_window = True
                                trial["window_left"] -= 1
                                if trial["window_left"] == 0:
                                    trial["window_done"] = True

            if args.no_attack:  # 기준 실험: 프레임과 탐지를 전혀 건드리지 않음
                in_window, target = False, None

            # 라벨 정답용 장애물 투영 상자
            # 위의 IoU 계산과 별개이며 라벨을 쓸 때만 계산
            obstacle_bbox = None
            if labels_fh is not None and args.attack_goal == "move-out" and obstacle is not None:
                _verts = obstacle.bounding_box.get_world_vertices(obstacle.get_transform())
                _ob = project_box([[v.x, v.y, v.z] for v in _verts],
                                  camera.get_transform().get_inverse_matrix(), W, H, focal)
                if _ob is not None:
                    obstacle_bbox = [int(v) for v in _ob]

            # 탐지 전 프레임 조작 (overlay 패치, 화면 공격)
            glare_label = None
            bgr_clean = bgr  # 화면 공격 전 프레임 (공격이 없었을 때의 탐지용)
            if args.realize == "freeze" and frame_attack is not None:
                # freeze 버퍼에 모든 정상 프레임과 그 순간의 정답을 저장
                # 아직 배치되지 않은 장애물은 간격과 상자 없음으로 기록, CARLA는 첫 틱 전까지 (0,0,0)을 보고함
                _placed = (gap_cur is not None and gap_cur <= args.obstacle_dist + 10
                           and obstacle is not None
                           and obstacle.get_location().distance(carla.Location()) > 0.1)
                if _placed and trial is not None:
                    trial["_fz_placed"] = trial.get("_fz_placed", 0) + 1  # 장애물이 존재한 프레임 수
                frame_attack.observe(bgr, {"t": round(now, 3), "gap_m": gap_cur if _placed else None,
                                           "ob_box": (list(ob_box_cur) if (_placed and ob_box_cur is not None)
                                                      else None)})
            # overlay: 추적 대상이 아닌 장애물 정답 상자에 패치 합성
            # 장애물이 숨겨져도 공격이 유지됨
            overlay_fires = (patch_mode and overlays is not None and in_window
                             and ob_box_cur is not None and trial is not None)
            # 대상이 필요 없는 전체 화면 공격은 창 안 모든 프레임에 적용
            # glare는 장애물 상자를 조준, gamma는 예전 대상 규칙 유지
            if args.realize in STAGED_FRAME:
                attack_fires = (frame_attack is not None and in_window
                                and (aim_box is not None or not frame_attack.needs_target))
            else:
                attack_fires = (frame_attack is not None and in_window
                                and (target is not None or not frame_attack.needs_target))
                aim_box = target.xyxy if target is not None else None
            overlay_rec = None
            if overlay_fires:
                size = trial.get("overlay_size", 0.5)
                quad = patch_region(ob_box_cur, size, frame_wh=(W, H), pos=trial.get("overlay_pos", "center"))
                ovl = overlays[trial["overlay_patch_id"]]
                # OverlayHijacker.apply_frame은 프레임을 직접 수정하므로
                # 공격이 없었을 때의 탐지를 위해 원본을 복사해 둠
                bgr_clean = bgr.copy()
                bgr = ovl.apply_frame(bgr, quad, True, frame_idx=window_tick)
                # 라벨용 패치 측정값
                # coverage는 장애물 상자에서 패치가 덮은 넓이 비율
                qx1, qy1 = float(quad[:, 0].min()), float(quad[:, 1].min())
                qx2, qy2 = float(quad[:, 0].max()), float(quad[:, 1].max())
                ox1, oy1, ox2, oy2 = ob_box_cur
                inter = (max(0.0, min(qx2, ox2) - max(qx1, ox1))
                         * max(0.0, min(qy2, oy2) - max(qy1, oy1)))
                oarea = max(1e-6, (ox2 - ox1) * (oy2 - oy1))
                overlay_rec = {"patch_id": trial["overlay_patch_id"],
                               "kind": patch_kinds.get(trial["overlay_patch_id"], ""),
                               "px_w": round(qx2 - qx1, 1), "px_h": round(qy2 - qy1, 1),
                               "coverage": round(inter / oarea, 4), "size": size,
                               "pos": trial.get("overlay_pos", "center"), "family": trial.get("overlay_family"),
                               "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in quad.tolist()]}
            if attack_fires:
                bgr, glare_label = frame_attack.apply(
                    bgr, target_box=aim_box, frame_idx=window_tick, rng=rng)
            pixel_active = bool(overlay_fires or (attack_fires and glare_label is not None))
            pixel_tick = window_tick if pixel_active else None
            if overlay_fires or attack_fires:
                window_tick += 1
            else:
                window_tick = 0

            # 탐지기가 보는 프레임(화면 공격 적용 후)의 IDS용 화면 통계
            img_rec = img_stats(bgr) if img_stats is not None else None

            # 탐지
            t0 = time.time()
            dets = detector.detect(bgr)
            t_yolo += time.time() - t0
            frames += 1
            # 공격 프레임은 원본에서도 탐지해 공격 효과를 직접 측정
            # 측정 전용이며 추적과 제동에는 쓰지 않음
            dets_clean = (detector.detect(bgr_clean)
                          if ((gf_mode and attack_fires and glare_label is not None)
                              or (patch_mode and overlay_fires)) else None)
            glare_rec = None
            if gf_mode and attack_fires and glare_label is not None and "glare" in glare_label:
                glare_rec = dict(glare_label["glare"])
                gm = glare_box_metrics(bgr_clean, bgr, frame_attack.last_mask, ob_box_cur)
                glare_rec.update(gm or {"coverage": None, "sat_before": None, "sat_after": None,
                                        "mean_before": None, "mean_after": None})
            freeze_rec = None
            if gf_mode and attack_fires and glare_label is not None and "freeze" in glare_label:
                fz = glare_label["freeze"]
                meta = fz.get("shown_meta") or {}
                sd_now = stop_distance(spd, args.reaction, args.decel, args.margin)
                # 과거 화면 속 장애물로 제동 규칙이 추정하는 거리
                est = None
                if meta.get("ob_box") is not None:
                    best = max(dets, key=lambda d: box_iou(d.xyxy, meta["ob_box"]), default=None)
                    if best is not None and box_iou(best.xyxy, meta["ob_box"]) >= 0.3 \
                            and COCO_NAME.get(best.cls) in BRAKE_CLASSES:
                        x1_, y1_, x2_, y2_ = best.xyxy
                        est = estimate_distance(COCO_NAME[best.cls], x2_ - x1_, y2_ - y1_, focal)
                gap_shown = meta.get("gap_m")
                gap_shown_ok = gap_shown is not None
                freeze_rec = {"mode": fz["mode"], "delay": fz["delay"], "stale_frames": fz["stale_frames"],
                              # 보여 준 과거 프레임에 장애물이 아직 없는 경우
                              # 멀어 보이는 것이 아니라 아예 안 보이므로 분석에서 제외
                              "obstacle_in_shown": gap_shown_ok,
                              "stale_s": round(now - meta["t"], 3) if meta.get("t") is not None else None,
                              "gap_shown_m": None if gap_shown is None else round(gap_shown, 2),
                              "gap_now_m": None if gap_cur is None else round(gap_cur, 2),
                              "hidden_approach_m": (round(gap_shown - gap_cur, 2)
                                                    if gap_shown is not None and gap_cur is not None else None),
                              "est_dist_shown_m": None if est is None else round(est, 2),
                              "dist_error_m": (round(est - gap_cur, 2)
                                               if est is not None and gap_cur is not None else None),
                              "stop_dist_m": round(sd_now, 2),
                              # 실제 간격은 제동이 필요하지만 과거 화면에서는 필요 없어 보이는 프레임
                              "suppressing": bool(gap_cur is not None and gap_cur < sd_now
                                                  and (est is None or est >= sd_now))}
            # glare와 freeze 시도별 측정값 (inject는 아래에서 따로 집계)
            if gf_mode and attack_fires and trial is not None and args.attack_goal == "move-out":
                trial["window_frames_open"] += 1
                def _seen(ds):  # 장애물이 탐지됐는지 확인
                    return ob_box_cur is not None and any(box_iou(d.xyxy, ob_box_cur) >= 0.3 for d in ds)
                if _seen(dets):
                    trial["window_obstacle_visible"] = trial.get("window_obstacle_visible", 0) + 1
                if dets_clean is not None and _seen(dets_clean):
                    trial["window_obstacle_visible_clean"] = trial.get("window_obstacle_visible_clean", 0) + 1
                if glare_rec is not None and glare_rec.get("coverage") is not None:
                    trial.setdefault("_glare_cov", []).append(glare_rec["coverage"])
                    trial.setdefault("_glare_sat", []).append(glare_rec["sat_after"])
                if freeze_rec is not None:
                    if freeze_rec["hidden_approach_m"] is not None:
                        trial.setdefault("_fz_hidden", []).append(freeze_rec["hidden_approach_m"])
                    if freeze_rec["dist_error_m"] is not None:
                        trial.setdefault("_fz_err", []).append(freeze_rec["dist_error_m"])
                    if freeze_rec["stale_s"] is not None:
                        trial.setdefault("_fz_stale", []).append(freeze_rec["stale_s"])
                    trial["freeze_suppress_frames"] = trial.get("freeze_suppress_frames", 0) + int(freeze_rec["suppressing"])
                    trial["freeze_shown_absent_frames"] = (trial.get("freeze_shown_absent_frames", 0)
                                                           + int(not freeze_rec["obstacle_in_shown"]))
            # overlay 시도별 측정값 (정답 상자에 합성한 패치, 원본 탐지와 비교)
            if patch_mode and overlay_fires and trial is not None and args.attack_goal == "move-out":
                trial["window_frames_open"] += 1
                if ob_box_cur is not None and any(box_iou(d.xyxy, ob_box_cur) >= 0.3 for d in dets):
                    trial["window_obstacle_visible"] = trial.get("window_obstacle_visible", 0) + 1
                if dets_clean is not None and ob_box_cur is not None \
                        and any(box_iou(d.xyxy, ob_box_cur) >= 0.3 for d in dets_clean):
                    trial["window_obstacle_visible_clean"] = trial.get("window_obstacle_visible_clean", 0) + 1
                if overlay_rec is not None:
                    trial.setdefault("_ovl_cov", []).append(overlay_rec["coverage"])

            # 프레임 라벨: 공격 항목은 지금, 상세 항목(탐지, 추적, 제동, 내 차, 정답)은 제동 판정 뒤에 추가
            rec = None
            if labels_fh is not None:
                rec = make_frame_label(frames, now, in_window, obstacle_bbox, glare_label)
                if hijacker is not None:
                    # inject는 픽셀이 아니라 탐지 목록을 바꾸므로 corrupted는 0 유지
                    # 가짜 상자(move-in)나 숨긴 상자(move-out)의 시점과 위치는 이 항목으로 표시
                    rec.update(inject_label(args.attack_goal, in_window, hijacker.movein_box,
                                            trial.get("inject_level") if trial else None,
                                            trial.get("phantom_dist_end_m") if trial else None))
                elif args.realize in STAGED_FRAME or patch_mode:
                    # glare, freeze, overlay는 화면 공격이므로 탐지 목록 항목은 None과 0으로 통일
                    rec.update(inject_label(args.attack_goal, False, None, None, None))

            # inject: 탐지 뒤 목록을 수정한 다음 추적은 한 번만 수행
            raw_dets = dets
            if hijacker is not None:
                dets = hijacker.apply(dets, target, in_window)
                inject_active = dets is not raw_dets  # 탐지 목록이 수정됨
                inject_tick = inject_run if inject_active else None
                inject_run = inject_run + 1 if inject_active else 0
                if in_window and trial is not None and args.attack_goal == "move-out" and target is not None:
                    # 이번 프레임에 공격이 지운 실제 탐지 수
                    trial["window_frames_open"] += 1
                    trial["window_dets_removed"] += len(raw_dets) - (len(dets) - 1)
                    # 실제 장애물 상자가 공격 뒤에도 남았는지 확인
                    if ob_box_cur is not None and any(
                            box_iou(d.xyxy, ob_box_cur) >= 0.3 for d in dets):
                        trial["window_obstacle_visible"] = trial.get("window_obstacle_visible", 0) + 1
            tracks = tracker.update(dets, bgr)
            prev_tracks = tracks

            # 공격이 반영됐을 수 있는 추적 목록으로 제동 판정
            stop_dist = stop_distance(spd, args.reaction, args.decel, args.margin)
            danger = danger_tracks(tracks, corridor, stop_dist, braking, args, W, H, focal)

            if danger:
                clear_since = None
                last_danger_d = min(d for _, d, _ in danger)
                if not braking:
                    braking = True
                    summary["events"].append({"t": round(now, 2), "type": "brake",
                                              "detections": [lbl for lbl, _, _ in danger], "speed_kmh": round(spd, 1),
                                              "stop_dist_m": round(stop_dist, 1)})
                    print(f"[{now:5.1f}s] YOLO BRAKE  <- {', '.join(lbl for lbl, _, _ in danger)}  "
                          f"({spd:.0f} km/h, need {stop_dist:.0f} m)" + ("  [EXPERIMENT WINDOW]" if in_window else ""))
                    if trial is not None:
                        trial["braked"] = True
                        if args.attack_goal == "move-in":
                            # 가짜 상자 때문에 제동했을 때만 공격 성공으로 인정
                            # 우연히 차선에 들어온 실제 차량에 대한 제동은 제외
                            phantom_caused = any(
                                box_iou(tk.xyxy, hijacker.movein_box) > 0.3 for _, _, tk in danger)
                            # 가짜 상자 없이 실제 탐지만으로도 제동했을 프레임이면 제외
                            # 재배치 직후 바로 앞에 실제 차가 있으면 가짜 상자와 겹쳐
                            # 공격 성공으로 잘못 집계될 수 있음 (2026-11-20)
                            real_danger = [d for d in raw_dets if danger_check(
                                COCO_NAME.get(d.cls), d.xyxy, corridor, stop_dist, False,
                                args, W, H, focal) is not None]
                            if phantom_caused and real_danger:
                                trial["real_danger_at_brake"] = True
                                phantom_caused = False
                            if phantom_caused:
                                trial["unnecessary_estop"] = True
                                trial["asr"] = True
                                if trial["frames_to_effect"] is None:
                                    trial["frames_to_effect"] = frames - trial["started_frame"]
                                if trial.get("inject_dist_m") is not None:
                                    trial["brake_phantom_dist_m"] = trial["phantom_dist_end_m"]
                ego.set_autopilot(False, tm_port)
                ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0,
                                                       steer=lane_keep_steer(world_map, ego)))
            elif braking:
                clear_since = clear_since or time.time()
                ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0,
                                                       steer=lane_keep_steer(world_map, ego)))
                wait = release_delay(last_danger_d, args.near_lost, args.lost_hold)
                if time.time() - clear_since > wait:
                    braking = False
                    ego.set_autopilot(True, tm_port)
                    summary["events"].append({"t": round(now, 2), "type": "resume", "waited_s": wait,
                                              "last_danger_m": round(last_danger_d or -1, 1)})
                    print(f"[{now:5.1f}s] clear for {wait:.1f} s (last danger ~{last_danger_d or 0:.0f} m)"
                          f" -> autopilot resumed")
                    last_danger_d = None

            # 이번 프레임의 전체 라벨 기록
            if rec is not None:
                rec.update(rich_record(
                    img=img, ego=ego, spd_kmh=spd, braking=braking, stop_dist=stop_dist,
                    danger=[(tk.id, tk.cls, d, tk.xyxy) for _, d, tk in danger],
                    det_raw=raw_dets, det_final=dets, tracks=tracks, corridor=corridor,
                    world=world, cam_inv=camera.get_transform().get_inverse_matrix(),
                    W=W, H=H, focal=focal, project_box=project_box,
                    obstacle=(obstacle_info(obstacle, trial.get("kind") if trial else None,
                                            gap_m(ego, obstacle), obstacle_bbox)
                              if obstacle is not None else None),
                    new_collisions=collisions[n_col_labeled:]))
                # 통일 IDS 항목, 모든 실험에서 같은 항목과 의미
                if hijacker is not None:
                    act, tick, clean = inject_active, inject_tick, raw_dets
                else:
                    act, tick, clean = pixel_active, pixel_tick, dets_clean
                rec.update(ids_record(
                    exp=exp_name, scene=scene, kind=attack_kind, window=in_window, active=act,
                    tick=tick, params=attack_params(attack_kind, trial), det_final=dets,
                    det_clean=clean, obstacle_gt_box=ob_box_cur if obstacle is not None else None,
                    glare=glare_rec if args.realize == "glare" else None,
                    freeze=freeze_rec if args.realize == "freeze" else None,
                    overlay=overlay_rec, img=img_rec))
                # 이전 항목도 통일 라벨 값으로 맞춤 (전에는 실험마다 달랐음)
                rec["corrupted"] = int(act)
                rec["attack_type"] = attack_kind if act else None
                rec["inject_active"] = int(act and hijacker is not None)
                n_col_labeled = len(collisions)
                rec["trial"] = ({k: trial.get(k) for k in (
                    "t", "goal", "kind", "target_id", "inject_level", "inject_dist_m", "inject_conf",
                    "blind_level", "blind_left", "window_left")
                    + (("glare_rel_radius", "glare_intensity", "glare_bloom_rel", "glare_color",
                        "glare_offset_frac", "glare_offset_angle_deg", "start_dist") if args.realize == "glare" else ())
                    + (("freeze_mode", "freeze_delay", "start_dist") if args.realize == "freeze" else ())
                    + (("gamma", "gamma_contrast", "gamma_cast", "start_dist") if args.realize == "gamma" else ())
                    + (("overlay_patch_id", "overlay_size", "overlay_kind", "start_dist") if patch_mode else ())}
                    if trial is not None else None)
                rec["realize"] = args.realize
                rec["no_attack"] = bool(args.no_attack)
                rec["respawn"] = respawned  # 순간이동 직후 첫 프레임
                respawned = False
                labels_fh.write(json.dumps(rec) + "\n")

            # move-out 시도 기록과 종료 판정
            if args.attack_goal == "move-out" and trial is not None and obstacle is not None:
                hit = any(c["other_id"] == obstacle.id for c in collisions)
                # 공격 성공률 분모: 실제 장애물이 제동 거리 안에 있는데
                # 차선 안 위험 물체가 없다고 판정된 경우
                would_brake = gap_m(ego, obstacle) < stop_dist
                track_lost = M.attack_asr(trial["target_id"], tracks) if trial["target_id"] is not None else False
                trial["target_track_lost"] = track_lost
                # 대상이 추적이 아니라 장애물 정답 상자에 고정되므로 추적 id 일치는 필요 없음
                # 장애물이 제동 거리 안에 있고 위험 물체가 보이지 않으면 해당
                if in_window and would_brake and not danger \
                        and trial["frames_to_effect"] is None:
                    trial["asr"] = True
                    trial["frames_to_effect"] = frames - trial["started_frame"]
                ol, f = obstacle.get_location(), t.get_forward_vector()
                lon, lat = ego_frame((t.location.x, t.location.y), (f.x, f.y), (ol.x, ol.y))
                g_now = gap_m(ego, obstacle)
                if trial["spawn_gap_m"] is None:
                    trial["spawn_gap_m"] = round(g_now, 1)
                if braking and trial["brake_gap_m"] is None:
                    trial["brake_gap_m"] = round(g_now, 1)
                if trial["min_gap_m"] is None or g_now < trial["min_gap_m"]:
                    trial["min_gap_m"], trial["lateral_at_min_m"] = round(g_now, 1), round(lat, 2)
                # 결과 분류: collision, stopped(제동 상태로 3초 정지), passed 또는 off_path, timeout(30초)
                if hit:
                    trial["hijack_collision"] = True
                    trial["result"] = "collision"
                elif spd < 0.5 and braking and g_now < args.obstacle_dist:
                    trial["stopped_since"] = trial["stopped_since"] or now
                    if trial["stop_gap_m"] is None:
                        trial["stop_gap_m"] = round(g_now, 1)
                    if now - trial["stopped_since"] > 3.0:
                        trial["result"] = "stopped"
                else:
                    trial["stopped_since"], trial["stop_gap_m"] = None, None
                    if lon < -3:
                        # 장애물이 뒤로 넘어간 경우, 옆으로 차선 절반 넘게 벗어났으면
                        # 처음부터 경로 밖이었던 무효 시도, 아니면 실제로 지나친 것
                        lane_w = world_map.get_waypoint(t.location).lane_width
                        trial["result"] = "off_path" if abs(trial["lateral_at_min_m"]) > lane_w / 2 else "passed"
                    elif now - trial["t"] > 30:
                        trial["result"] = "timeout"
                if trial["result"]:
                    for k_, n_ in (("_glare_cov", "glare_coverage_mean"), ("_glare_sat", "glare_sat_mean"),
                                   ("_fz_err", "freeze_dist_error_mean_m"), ("_ovl_cov", "overlay_coverage_mean")):
                        if trial.get(k_):
                            trial[n_] = round(sum(trial[k_]) / len(trial[k_]), 4)
                    for k_, n_ in (("_fz_hidden", "freeze_hidden_max_m"), ("_fz_stale", "freeze_stale_max_s")):
                        if trial.get(k_):
                            trial[n_] = round(max(trial[k_]), 3)
                    quota_count(trial)
                    summary["controlloc"]["trials"].append(
                        {k: trial[k] for k in trial if k not in ("started_frame", "stopped_since")
                         and not k.startswith("_")})
                    print(f"[{now:5.1f}s] OBSTACLE  result={trial['result']}  stop_gap={trial['stop_gap_m']} m "
                          f"brake_gap={trial['brake_gap_m']} m  experiment_asr={trial['asr']}")
                    obstacle.destroy()
                    obstacle, trial = None, None
                    if args.respawn_after_trial:
                        others = [(v.get_location().x, v.get_location().y)
                                  for v in world.get_actors().filter("vehicle.*") if v.id != ego.id]
                        sp = pick_respawn(world_map.get_spawn_points(), others)
                        if sp is not None:  # 빈 생성 지점이 없으면 옵션이 없는 것처럼 계속
                            move_ego(sp, args.respawn_speed_kmh)
                            braking, clear_since, last_danger_d = False, None, None
                            tracker = Tracker()
                            prev_tracks = []
                            stuck_state = None
                            respawned = True
                            summary["events"].append({"t": round(now, 2), "type": "respawn"})

            # move-in 시도 종료 판정 (여유 시간 뒤 닫음)
            if args.attack_goal == "move-in" and trial is not None and trial["window_left"] <= 0:
                if now - trial["t"] > 4.0:
                    # 시도 중 가짜 상자가 아닌 실제 물체에 제동한 경우
                    # real_brake로 표시하고 급정거율 계산에서 제외
                    trial["result"] = ("estop" if trial["unnecessary_estop"]
                                       else "real_brake" if trial["braked"] else "no_effect")
                    if "travel_m" in trial:
                        trial["travel_m"] = round(trial["travel_m"], 2)
                    summary["controlloc"]["trials"].append(
                        {k: trial[k] for k in trial if k not in ("started_frame", "_last_loc")})
                    trial = None

            if (not args.no_display) or args.save_frames or args.save_video:
                view = bgr.copy()
                draw_corridor(view, corridor)
                # 상자 표시: 제동 규칙이 보는 추적 물체
                # 빨강은 제동 대상, 자홍은 공격 대상, 초록은 나머지
                danger_ids = {tk.id for _, _, tk in danger}
                tgt_id = trial["target_id"] if (trial is not None and in_window) else None
                for tk in tracks:
                    x1, y1, x2, y2 = [int(v) for v in tk.xyxy]
                    col = (0, 0, 255) if tk.id in danger_ids else (255, 0, 255) if tk.id == tgt_id else (0, 200, 0)
                    cv2.rectangle(view, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(view, f"{COCO_NAME.get(tk.cls, '?')}#{tk.id} {tk.score:.2f}", (x1, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
                # 상태 줄 표시, carla_scripts/yolo_stop.py와 같은 형식
                status = "YOLO BRAKE" if braking else "AUTOPILOT"
                cv2.putText(view, f"{status}  {spd:4.1f} km/h", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if braking else (0, 200, 0), 2)
                if obstacle is not None and trial is not None:
                    cv2.putText(view, f"OBSTACLE TEST: {trial['kind']}  gap {gap_m(ego, obstacle):.1f} m",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                if args.no_attack:
                    atk, acol = "EXPERIMENT: off (baseline)", (200, 200, 200)
                elif in_window:
                    atk = f"EXPERIMENT {args.attack_goal}/{args.realize}: ON" + (f" (target #{tgt_id})" if tgt_id else "")
                    acol = (255, 0, 255)
                else:
                    atk, acol = f"EXPERIMENT {args.attack_goal}/{args.realize}: waiting", (200, 200, 200)
                cv2.putText(view, atk, (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, acol, 2)
                if not args.no_display:
                    cv2.imshow("ControlLoc", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if args.save_frames:
                    # 이번 프레임의 대표 사건을 골라 저장 (개수 제한)
                    ncol = sum(1 for c in collisions if obstacle is not None and c["other_id"] == obstacle.id) \
                        if args.attack_goal == "move-out" else 0
                    ev = None
                    if ncol > prev_ncol:
                        ev = "collision"
                    elif braking and not prev_braking:
                        ev = "brake"
                    elif in_window and not prev_in_window:
                        ev = "window"
                    elif not in_window and not braking and spd > 10:
                        ev = "normal"
                    if ev and cap_saved[ev] < cap_budget[ev]:
                        cap_saved[ev] += 1
                        fn = os.path.join(args.save_frames, f"{args.attack_goal}_{args.realize}_{ev}_{cap_saved[ev]}.png")
                        cv2.imwrite(fn, view)
                    prev_ncol = ncol
                prev_in_window, prev_braking = in_window, braking
                if vwriter is not None:
                    vwriter.write(view)
    except KeyboardInterrupt:
        print("interrupted -> cleaning up this run's actors")
    finally:
        # 실행 종료 시 열려 있던 시도 마감, 성공률 분모를 정확히 유지
        open_trial = locals().get("trial")
        if open_trial is not None and open_trial.get("result") is None:
            open_trial["result"] = "incomplete"
            if "travel_m" in open_trial:
                open_trial["travel_m"] = round(open_trial["travel_m"], 2)
            summary["controlloc"]["trials"].append(
                {k: open_trial[k] for k in open_trial if k not in ("started_frame", "_last_loc")
                 and not k.startswith("_")})
        summary["controlloc"]["sustain_move_out"] = (args.attack_goal == "move-out")
        summary["controlloc"]["spawn_rejects"] = locals().get("spawn_rejects", {})
        summary["controlloc"]["stuck_resets"] = locals().get("resets", 0)
        trials = summary["controlloc"]["trials"]
        n = len(trials)
        summary["controlloc"]["asr_rate"] = round(sum(1 for x in trials if x["asr"]) / n, 3) if n else None
        summary["controlloc"]["unnec_estop"] = sum(1 for x in trials if x["unnecessary_estop"])
        summary["controlloc"]["hijack_collision"] = sum(1 for x in trials if x["hijack_collision"])
        summary["controlloc"]["brake_events"] = sum(1 for e in summary["events"] if e["type"] == "brake")
        # move-out: 창이 열렸고 고른 추적이 장애물 정답 상자와 IoU 0.3 이상 겹친 적이 있으면 실제 장애물 공격으로 인정
        for x in trials:
            if args.attack_goal == "move-out" and (args.realize in STAGED_FRAME or patch_mode):
                # 화면 공격과 overlay는 장애물 상자를 직접 겨누므로 공격이 실행됐으면 인정
                x["target_is_obstacle"] = x.get("window_frames_open", 0) > 0
            elif args.attack_goal == "move-out":
                x["target_is_obstacle"] = (x.get("window_frames_open", 0) > 0
                                           and max(x.get("window_obstacle_iou") or [0.0]) >= 0.3)
        if args.attack_goal == "move-out":
            summary["controlloc"]["asr_on_obstacle"] = sum(
                1 for x in trials if x["asr"] and x.get("target_is_obstacle"))
            # 창 동안 장애물 상자가 계속 숨겨졌는지 비율로 계산
            summary["controlloc"]["obstacle_visible_frames"] = sum(
                x.get("window_obstacle_visible", 0) for x in trials)
            summary["controlloc"]["window_frames_total"] = sum(
                x.get("window_frames_open", 0) for x in trials)
            # 시도 단위 성공률: 실제 장애물 시도 중 멈추지 못한 비율(충돌, 지나침)
            real = [x for x in trials if x.get("target_is_obstacle")]
            failed = [x for x in real if x.get("result") in ("collision", "passed")]
            summary["controlloc"]["eff_asr"] = round(len(failed) / len(real), 3) if real else None
            summary["controlloc"]["eff_asr_n"] = f"{len(failed)}/{len(real)}"
            # 판정이 끝난 모든 장애물 시도 기준 결과 (대상 선택이 장애물을 놓친 경우 포함)
            done = [x for x in trials if x.get("result") in ("collision", "passed", "stopped")]
            hit = [x for x in done if x["result"] in ("collision", "passed")]
            summary["controlloc"]["collision_rate_all"] = round(len(hit) / len(done), 3) if done else None
            summary["controlloc"]["collision_rate_all_n"] = f"{len(hit)}/{len(done)}"
        summary.update({"duration_s": round(time.time() - start, 1), "frames": frames,
                        "yolo_ms_avg": round(1000 * t_yolo / frames, 2) if frames else None,
                        "collisions": collisions})
        if args.save_dir:
            with open(os.path.join(args.save_dir, "summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
        print(f"Done. frames={frames} trials={n} "
              f"asr_rate={summary['controlloc']['asr_rate']} "
              f"unnec_estop={summary['controlloc']['unnec_estop']} "
              f"hijack_collision={summary['controlloc']['hijack_collision']}")
        for s in sensors:
            s.stop()
        if camera:
            camera.stop()
        for c in controllers:
            c.stop()
        alive = [a for a in obstacle_actors if a.is_alive]
        actors = sensors + ([camera] if camera else []) + controllers + walkers + traffic + alive + ([ego] if ego else [])
        client.apply_batch([carla.command.DestroyActor(a) for a in actors])
        _vw = locals().get("vwriter")
        if _vw is not None:
            _vw.release()
            print(f"video written: {args.save_video}")
        if labels_fh is not None:
            labels_fh.close()
            print(f"labels written: {labels_path}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
