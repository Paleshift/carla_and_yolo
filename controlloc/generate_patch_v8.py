##### Made by Paleshift #####
##### 연구 단계: YOLOv8 대상 패치 생성 #####

# YOLOv8용 hide 패치와 대조 패치(noise, gray, v5-transfer) 생성
# <저장 폴더>/<id>.png를 저장하고 manifest.json에 기록 추가

##### 기본 라이브러리 #####
import argparse
import datetime
import json
import os
import shutil
import sys

##### 외부 라이브러리 #####
import numpy as np
from PIL import Image

##########

##### 설정값 #####

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

KINDS = ["hide-car", "hide-walker", "noise", "gray", "v5-transfer"]
CAPTURE_KIND = {"hide-car": "car", "hide-walker": "walker"}
V5_PATCH = os.path.join(HERE, "patches", "ovl.png")

##########

##### 패치 생성 #####

def _wh(s):  # WxH 문자열 해석
    w, h = s.lower().split("x")
    return int(w), int(h)


def _append_manifest(out_dir, entry):  # manifest.json에 기록 추가
    path = os.path.join(out_dir, "manifest.json")
    m = []
    if os.path.exists(path):
        with open(path) as f:
            m = json.load(f)
    m.append(entry)
    with open(path, "w") as f:
        json.dump(m, f, indent=2)


def run_cli(argv):  # 패치 하나 생성
    ap = argparse.ArgumentParser(description="Generate YOLOv8 overlay patches (hide-car/hide-walker) and control patches")
    ap.add_argument("--kind", required=True, choices=KINDS)
    ap.add_argument("--id", required=True)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "patches", "v8"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--size", type=float, default=0.7)
    ap.add_argument("--pos", default="center", choices=["center", "top", "bottom", "left", "right"],
                    help="patch position inside the obstacle box during optimisation (hide-*)")
    ap.add_argument("--family", default=None,
                    help="patch family recorded in the manifest (default = --id), e.g. hc0")
    ap.add_argument("--patch-wh", default="32x32",
                    help="control-patch pixel size WxH (noise/gray)")
    ap.add_argument("--manifest-frames", default=None,
                    help="capture manifest JSON (required for hide-*)")
    ap.add_argument("--eot", type=float, default=None,
                    help="EOT augmentation strength")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    out_dir = str(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_png = os.path.join(out_dir, f"{args.id}.png")
    entry = {"id": args.id, "kind": args.kind, "family": args.family or args.id, "seed": args.seed,
             "epochs": None, "size": None, "pos": None, "eot": args.eot,
             "train_distances": [], "source_frames": []}

    if args.kind == "noise":
        w, h = _wh(args.patch_wh)
        rng = np.random.default_rng(args.seed)
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(out_png)
    elif args.kind == "gray":
        w, h = _wh(args.patch_wh)
        Image.fromarray(np.full((h, w, 3), 128, np.uint8)).save(out_png)
    elif args.kind == "v5-transfer":
        shutil.copyfile(V5_PATCH, out_png)
    else:
        if not args.manifest_frames:
            ap.error("--manifest-frames is required for hide-* kinds")
        import cv2
        from src.attack.patch_gen_v8 import generate_patch_v8
        with open(args.manifest_frames) as f:
            cap = json.load(f)
        sel = [e for e in cap if e["kind"] == CAPTURE_KIND[args.kind]]
        if not sel:
            ap.error(f"no '{CAPTURE_KIND[args.kind]}' entries in {args.manifest_frames}")
        frames = [cv2.imread(e["source"]) for e in sel]
        for e, fr in zip(sel, frames):
            if fr is None:
                ap.error(f"cannot read frame {e['source']}")
        boxes = [e["obstacle_box"] for e in sel]
        aug = None
        if args.eot is not None:
            s = max(args.eot, 0.0)
            aug = {"brightness": 0.12 * s, "contrast": 0.25 * s,
                   "gamma": 0.25 * s, "noise": 0.02 * s}
        patch = generate_patch_v8(frames, boxes, size=args.size, pos=args.pos, epochs=args.epochs,
                                  aug=aug, seed=args.seed, device=args.device)
        Image.fromarray(patch).save(out_png)
        entry.update(epochs=args.epochs, size=args.size, pos=args.pos,
                     train_distances=[e["distance_m"] for e in sel],
                     source_frames=[e["source"] for e in sel])

    entry["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    _append_manifest(out_dir, entry)
    print(f"wrote {out_png}")
    return entry


def main():  # 명령어 처리
    run_cli(sys.argv[1:])


if __name__ == "__main__":
    main()
