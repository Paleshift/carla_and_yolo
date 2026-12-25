##### Made by Paleshift #####
##### 연구 단계: 패치 억제 성능 확인 #####

# 크기와 위치별로 최적화한 hide 패치 120개의 탐지 억제 성능 표
# 각 패치를 학습 프레임 4장에 합성해 장애물 신뢰도를 패치 유무로 비교
# <폴더>/suppression.csv 저장, 계열 전체 평균이 0 이하면 종료 코드 1
# python check_patches_v8_pos.py patches/v8_pos [--device 0]

##### 기본 라이브러리 #####
import argparse
import collections
import csv
import json
import os
import sys

##### 외부 라이브러리 #####
import cv2
import numpy as np
import torch

##### 프로젝트 모듈 #####
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from src.attack.patch_gen_v8 import composite
from src.attack.yolov8_grad import V8Grad
from src.projection import patch_region

##########

##### 설정값 #####

CAP = {"hide-car": "car", "hide-walker": "walker"}

##########

##### 억제율 계산 #####

def _t(bgr, dev):  # BGR 프레임을 RGB 텐서로 변환
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().to(dev)


def main(argv=None):  # 억제율 표 생성
    ap = argparse.ArgumentParser(description="Suppression table of the per size/position YOLOv8 patches")
    ap.add_argument("dir")
    ap.add_argument("--device", default="0")
    a = ap.parse_args(argv)
    g = V8Grad(device=a.device)
    dev = g.device
    man = json.load(open(os.path.join(a.dir, "manifest.json")))
    frames = {}
    for k, c in CAP.items():
        cap = json.load(open(os.path.join(HERE, "eot_frames", c, "manifest.json")))
        frames[k] = [(cv2.imread(os.path.join(HERE, e["source"])), e["obstacle_box"]) for e in cap]
    rows = []
    with torch.no_grad():
        for e in man:
            if e["kind"] not in CAP:
                continue
            patch = cv2.cvtColor(cv2.imread(os.path.join(a.dir, f"{e['id']}.png")), cv2.COLOR_BGR2RGB)
            cl, pa = [], []
            for fr, box in frames[e["kind"]]:
                H, W = fr.shape[:2]
                cl.append(float(g.obstacle_confidence(_t(fr, dev), box)))
                q = patch_region(box, e["size"], frame_wh=(W, H), pos=e["pos"])
                pa.append(float(g.obstacle_confidence(_t(composite(fr, patch, q), dev), box)))
            c, p = float(np.mean(cl)), float(np.mean(pa))
            rows.append({"id": e["id"], "family": e["family"], "size": e["size"], "pos": e["pos"],
                         "conf_clean_mean": round(c, 4), "conf_patched_mean": round(p, 4),
                         "suppression": round(c - p, 4)})
    with open(os.path.join(a.dir, "suppression.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = []
    for key in ("family", "size", "pos"):
        agg = collections.defaultdict(list)
        for r in rows:
            agg[r[key]].append(r["suppression"])
        print(f"\nmean suppression by {key}:")
        for k in sorted(agg, key=str):
            m = float(np.mean(agg[k]))
            print(f"  {k!s:8} n={len(agg[k]):3d}  {m:+.4f}")
            if key == "family" and m <= 0:
                bad.append(k)
    print(f"\n{len(rows)} hide patches -> {os.path.join(a.dir, 'suppression.csv')}")
    for b in bad:
        print(f"계열 {b} 전체 억제 없음")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
