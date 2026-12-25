##### Made by Paleshift #####
##### 연구 단계: 감마 설정 탐색 #####

# 저장된 정상 프레임에서 YOLO 신뢰도를 문턱값 아래로 낮추는 가장 약한 (감마, 대비, 이득) 조합 탐색
# 화면 전체 색 왜곡은 카메라 자동 노출 실패로 보일 만큼 자연스러워야 하므로 원본에 가까운 설정을 우선
# 정상 프레임 기준의 대리 지표이므로 실제 영향은 주행 충돌률로 다시 확인
# python -m src.tune_gamma --frames '<정상 프레임>/*.png' --survive-conf 0.4 --suppress-target 0.7

##### 기본 라이브러리 #####
from __future__ import annotations

import argparse
import glob
import math
from dataclasses import dataclass
from typing import List, Sequence

##########

##### 설정값 #####

VEHICLE_CLASSES = {2, 5, 7}  # car, bus, truck (COCO)

##########

##### 설정 후보 평가 #####

@dataclass(frozen=True)
class Cand:  # 감마 설정 후보
    gamma: float
    contrast: float
    gain: tuple  # (B, G, R)

    def label(self) -> str:  # 출력용 이름
        g = ",".join(f"{x:g}" for x in self.gain)
        return f"g={self.gamma:g} c={self.contrast:g} gain=({g})"


def _iou(a, b) -> float:  # 두 상자의 IoU
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def survivor_conf(clean_box, attacked_dets, iou_thr: float = 0.4) -> float:  # 공격 프레임에서 clean_box와 여전히 겹치는 차량 탐지의 최고 신뢰도, 사라졌으면 0.0
    best = 0.0
    for d in attacked_dets:
        if d.cls in VEHICLE_CLASSES and _iou(clean_box, d.xyxy) >= iou_thr:
            best = max(best, float(d.conf))
    return best


def mildness(cand: Cand) -> float:  # 원본과의 거리, 0이면 왜곡 없음, 억제 성능이 같으면 작은 쪽 우선
    return (abs(math.log(cand.gamma))
            + abs(1.0 - cand.contrast)
            + sum(abs(1.0 - g) for g in cand.gain))


@dataclass
class CandResult:  # 후보 하나의 평가 결과
    cand: Cand
    n_vehicles: int
    suppressed_frac: float  # survive_conf 아래로 떨어진 차량 비율
    mean_surv_conf: float  # 남은 평균 신뢰도, 낮을수록 강한 공격

    def meets(self, target: float) -> bool:  # 억제 목표 달성 여부
        return self.n_vehicles > 0 and self.suppressed_frac >= target


def rank_candidates(results: Sequence[CandResult], suppress_target: float) -> List[CandResult]:  # 목표를 채운 후보를 약한 순서로 앞에, 나머지는 억제력 순서로 정렬
    meeting = [r for r in results if r.meets(suppress_target)]
    rest = [r for r in results if not r.meets(suppress_target)]
    meeting.sort(key=lambda r: (mildness(r.cand), r.mean_surv_conf))
    rest.sort(key=lambda r: (-r.suppressed_frac, mildness(r.cand)))
    return meeting + rest


# YOLO 실행부
def _default_grid() -> List[Cand]:  # 기본 후보 목록
    grid = []
    for gamma in (1.6, 2.2, 3.0, 4.0):
        for contrast in (0.7, 0.5, 0.35, 0.25):
            grid.append(Cand(gamma=gamma, contrast=contrast, gain=(1.1, 0.9, 1.0)))
    return grid


def sweep(frame_paths, grid, detector, base_conf=0.4, survive_conf=0.4, iou_thr=0.4):  # 정상 프레임에서 보이는 차량마다 후보 공격을 적용해 남은 신뢰도 기록, (결과, 프레임 수, 차량 수) 반환
    import cv2
    from src.frame_attacks import GammaAttack

    clean_targets = []  # (프레임, [차량 상자])
    for p in frame_paths:
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        boxes = [d.xyxy for d in detector.detect(bgr)
                 if d.cls in VEHICLE_CLASSES and d.conf >= base_conf]
        if boxes:
            clean_targets.append((bgr, boxes))

    n_vehicles = sum(len(b) for _, b in clean_targets)
    results = []
    for cand in grid:
        atk = GammaAttack(gamma=cand.gamma, contrast=cand.contrast, gain=cand.gain)
        survs = []
        for bgr, boxes in clean_targets:
            out, _ = atk.apply(bgr)
            dets = detector.detect(out)
            for box in boxes:
                survs.append(survivor_conf(box, dets, iou_thr=iou_thr))
        if survs:
            suppressed = sum(1 for c in survs if c < survive_conf) / len(survs)
            mean_conf = sum(survs) / len(survs)
        else:
            suppressed, mean_conf = 0.0, 0.0
        results.append(CandResult(cand, len(survs), suppressed, mean_conf))
    return results, len(clean_targets), n_vehicles


def main(argv=None):  # 명령어 처리
    ap = argparse.ArgumentParser(description="Offline tuner for GammaAttack: ranks (gamma, contrast, gain) by how well they suppress YOLO on saved clean frames",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", nargs="+", required=True,
                    help="glob(s) of CLEAN saved frames containing vehicles")
    ap.add_argument("--model", default="yolov5s.pt")
    ap.add_argument("--device", default="0")
    ap.add_argument("--base-conf", type=float, default=0.4,
                    help="conf to count a CLEAN vehicle as a target")
    ap.add_argument("--survive-conf", type=float, default=0.4,
                    help="attacked vehicle below this = suppressed")
    ap.add_argument("--iou-thr", type=float, default=0.4)
    ap.add_argument("--suppress-target", type=float, default=0.7,
                    help="fraction of vehicles a candidate must suppress to 'meet'")
    args = ap.parse_args(argv)

    paths = sorted({p for pat in args.frames for p in glob.glob(pat)})
    if not paths:
        raise SystemExit(f"no frames matched: {args.frames}")

    from src.detector import Detector
    # 신뢰도 변화를 관찰하기 위해 탐지 문턱값을 survive_conf보다 훨씬 낮게 설정
    det = Detector(weights=args.model, device=args.device,
                   conf=min(0.05, args.survive_conf))

    grid = _default_grid()
    results, n_frames, n_vehicles = sweep(
        paths, grid, det, base_conf=args.base_conf,
        survive_conf=args.survive_conf, iou_thr=args.iou_thr)

    ranked = rank_candidates(results, args.suppress_target)
    print(f"\n# clean frames with vehicles: {n_frames}  | clean vehicle targets: {n_vehicles}")
    print(f"# survive_conf<{args.survive_conf}=suppressed ; suppress_target={args.suppress_target}")
    if n_vehicles < 10:
        print("# WARNING: thin sample (<10 vehicle targets) — directional only; confirm live.")
    print(f"\n{'rank':<5}{'candidate':<34}{'suppressed':<12}{'mean_conf':<11}{'mildness':<9}meets")
    for i, r in enumerate(ranked, 1):
        print(f"{i:<5}{r.cand.label():<34}{r.suppressed_frac:<12.2f}"
              f"{r.mean_surv_conf:<11.3f}{mildness(r.cand):<9.2f}{r.meets(args.suppress_target)}")

    winner = ranked[0] if ranked and ranked[0].meets(args.suppress_target) else None
    print()
    if winner is not None:
        c = winner.cand
        print("# RECOMMEND (mildest realistic setting that meets the target):")
        print(f"#   --gamma {c.gamma:g} --gamma-contrast {c.contrast:g} "
              f"--gamma-gain {c.gain[0]:g} {c.gain[1]:g} {c.gain[2]:g}")
        print("# Confirm live: collisions, not just this conf proxy.")
    else:
        print("# NO realistic candidate met the suppression target on this data.")
        print("# HONEST FINDING: YOLOv5s is robust to realistic global gamma/contrast —")
        print("#   gamma is the weak attack. Report that rather than cranking to garbage.")


if __name__ == "__main__":
    main()
