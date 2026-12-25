##### Made by Paleshift #####
##### 연구 단계: YOLOv5 대상 패치 생성 (v5-transfer 대조 패치) #####

# ControlLoc 방식으로 YOLOv5s를 속이는 패치 생성
# 이렇게 만든 ovl.png를 YOLOv8 실험의 v5-transfer 대조 패치로 사용
# python generate_patch.py --source frame.png --epochs 500 --car_loc 379 287 545 413 --patch_loc 440 373 513 431 --hijack_dir -1 --out my_patch.png

##### 기본 라이브러리 #####
import argparse
import json
import os
import sys
import time

##### 외부 라이브러리 #####
import cv2

##### 프로젝트 모듈 #####
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.attack.patch_gen import generate_patch

##########

##### 설정값 #####

PATCH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "patches")

##########

##### 패치 생성 #####

def main(argv=None):  # 명령어 처리
    ap = argparse.ArgumentParser(description="Generate ControlLoc adversarial patch(es) for a source frame", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", nargs="+", help="source image path(s); several = EoT frames")
    ap.add_argument("--car_loc", type=int, nargs=4, default=None, metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--fake_loc", type=int, nargs=4, default=None, metavar=("X1", "Y1", "X2", "Y2"),
                    help="fabricated box; computed with find_fake_loc if omitted")
    ap.add_argument("--patch_loc", type=int, nargs=4, default=None, metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--boxes-json", default=None,
                    help="distance-EoT manifest: JSON list of {source, car_loc, patch_loc, fake_loc?} "
                         "(one entry per frame, each box [x1,y1,x2,y2]). Overrides --source/--car_loc/--patch_loc.")
    ap.add_argument("--hijack_dir", type=int, default=-1, help="+1 right, -1 left")
    ap.add_argument("--n_patch_frames", type=int, default=1, help="1 for move, 3 for hide")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--eot-aug", type=float, default=0.0,
                    help="appearance-EoT strength (0=off; ~1.0 typical): per-epoch random "
                         "brightness/contrast/gamma/noise so the patch survives in-sim "
                         "lighting instead of overfitting the captured frames")
    ap.add_argument("--seed", type=int, default=None, help="reproducible patch optimisation")
    ap.add_argument("--out", default=None, help="output PNG name/path (default: patches/<timestamp>.png)")
    args = ap.parse_args(argv)

    if args.boxes_json:
        with open(args.boxes_json) as fh:
            manifest = json.load(fh)
        if not manifest:
            ap.error(f"empty manifest: {args.boxes_json}")
        sources = [e["source"] for e in manifest]
        car = [tuple(e["car_loc"]) for e in manifest]
        patch = [tuple(e["patch_loc"]) for e in manifest]
        fake = [tuple(e["fake_loc"]) if e.get("fake_loc") else None for e in manifest]
        if all(f is None for f in fake):
            fake = None
    else:
        if not args.source or args.car_loc is None or args.patch_loc is None:
            ap.error("without --boxes-json, --source, --car_loc and --patch_loc are required")
        sources = args.source
        car = tuple(args.car_loc)
        patch = tuple(args.patch_loc)
        fake = tuple(args.fake_loc) if args.fake_loc else None

    frames = []
    for s in sources:
        img = cv2.imread(s)
        if img is None:
            ap.error(f"cannot read source image: {s}")
        frames.append(img)

    s = max(args.eot_aug, 0.0)
    patches = generate_patch(frames, car, fake, patch, args.hijack_dir,
                             n_patch_frames=args.n_patch_frames, epochs=args.epochs,
                             aug_brightness=0.12 * s, aug_contrast=0.25 * s,
                             aug_gamma=0.25 * s, aug_noise=0.02 * s, seed=args.seed)

    out = args.out or time.strftime("patch_%Y%m%d_%H%M%S.png")
    if not os.path.dirname(out):
        out = os.path.join(PATCH_DIR, out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    stem, ext = os.path.splitext(out)
    ext = ext or ".png"
    paths = []
    for i, p in enumerate(patches):
        path = f"{stem}{ext}" if len(patches) == 1 else f"{stem}_{i}{ext}"
        cv2.imwrite(path, cv2.cvtColor(p, cv2.COLOR_RGB2BGR))
        paths.append(path)
    print("\n".join(paths))
    return paths


if __name__ == "__main__":
    main()
