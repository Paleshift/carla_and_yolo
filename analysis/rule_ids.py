##### Made by Paleshift #####
##### 연구 단계: 단일 규칙 탐지 평가 #####

# 공격마다 규칙 하나로 테스트 25개 실행을 판정하고 공통 채점기로 채점
# 규칙은 차량이 실제로 아는 값만 사용, 신뢰도 값과 가로세로 비율은 실험 코드의 흔적이라 사용하지 않음
# overlay는 단일 규칙으로 잡히지 않아 제외, 학습형 IDS(ids/)에서만 다룸
# python analysis/rule_ids.py --out <결과 폴더>

##### 기본 라이브러리 #####
import argparse
import csv
import json
import os
import sys
from collections import deque
from multiprocessing import Pool

##### 프로젝트 모듈 #####
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "ids_dataset"), os.path.join(ROOT, "ids", "tree")]
from common import run_dir
from evaluate import evaluate
from features import HEIGHT_M, est_dist, in_lane
from load import frames, runs

##########

##### 설정값 #####

VEHICLES = {2, 3, 5, 7}  # car, motorcycle, bus, truck (COCO)

##########

##### 공격별 규칙 #####

def iou(a, b):  # 두 상자의 IoU
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


class ImageRule:  # 화면 통계 하나로 판정하는 규칙, 최근 window프레임 중 need프레임 이상이면 경보
    def __init__(self, judge, window=1, need=1):
        self.judge, self.window, self.need = judge, window, need

    def reset(self):
        self.recent = deque(maxlen=self.window)

    def step(self, x):
        hit, score = self.judge(x["img"])
        self.recent.append(hit)
        return int(sum(self.recent) >= self.need), score


class MoveInRule:  # 차선 안 14 m 이내에 새 차 상자가 나타나고, 직전 5프레임 그 자리에 비슷한 상자가 없으면 경보
    def reset(self):
        self.past = deque(maxlen=5)

    def step(self, x):
        if x["respawn"]:
            self.reset()
        found = [d for d in x["det_final"] if d[0] in HEIGHT_M]
        hit, score = 0, 0.0
        for cls, _, box in found:
            if cls not in VEHICLES or not in_lane(cls, box, x["lane"]) or est_dist(cls, box) >= 14:
                continue
            if len(self.past) == 5 and not any(iou(box, b) >= 0.3 for boxes in self.past for b in boxes):
                hit, score = 1, max(score, 14 - est_dist(cls, box))
        self.past.append([d[2] for d in found])
        return hit, score


class MoveOutRule:  # 차선 안 25 m 이내 물체가 높이를 유지한 채 폭의 8~30%씩 같은 방향으로 5프레임 연속 이동하면 경보
    def reset(self):
        self.prev = []  # (상자, 이동 방향, 연속 이동 횟수)

    def step(self, x):
        if x["respawn"]:
            self.reset()
        now, best = [], 0
        for cls, _, box in x["det_final"]:
            if cls not in HEIGHT_M or not in_lane(cls, box, x["lane"]) or est_dist(cls, box) > 25:
                continue
            side, count = 0, 0
            match = max(self.prev, key=lambda p: iou(box, p[0]), default=None)
            if match and iou(box, match[0]) >= 0.3:
                old = match[0]
                old_h, new_h = old[3] - old[1], box[3] - box[1]
                shift = (box[0] + box[2] - old[0] - old[2]) / 2
                if old_h > 0 and abs(new_h / old_h - 1) <= 0.10 and 0.08 <= abs(shift) / max(1.0, old[2] - old[0]) <= 0.30:
                    side = 1 if shift > 0 else -1
                    count = match[2] + 1 if match[1] == side else 1
            now.append((box, side, count))
            best = max(best, count)
        self.prev = now
        return int(best >= 5 and abs(x["ego"]["steer"]) < 0.05), best  # 회전 중의 옆 이동은 제외


def frame_change(img):  # 직전 화면과의 차이, 첫 프레임은 -1
    return -1.0 if img["diff_prev"] is None else img["diff_prev"]


RULES = {
    "freeze_hold": ImageRule(lambda img: (frame_change(img) == 0, -frame_change(img))),
    "freeze_delay": ImageRule(lambda img: (frame_change(img) > 23.8, frame_change(img))),
    "gamma": ImageRule(lambda img: (img["luma_std"] < 32.3 or img["luma_mean"] < 95.0,
                                    max(32.3 - img["luma_std"], 95.0 - img["luma_mean"]))),
    "glare": ImageRule(lambda img: (img["sat_frac"] > 0.0062, img["sat_frac"]), window=5, need=3),
    "move_out": MoveOutRule(),
    "move_in": MoveInRule(),
}

##########

##### 채점 #####

def dangerous_trials(run):  # 실제로 충돌하거나 급정거시킨 시도의 시작 시각
    with open(os.path.join(run_dir(run), "summary.json"), encoding="utf-8") as f:
        trials = json.load(f)["controlloc"]["trials"]
    return {round(t["t"], 2) for t in trials
            if t.get("unnecessary_estop") or t.get("hijack_collision") or t["result"] == "collision"}


def judge_run(r):  # 실행 하나를 프레임 순서대로 판정, (규칙별 예측 줄, 위험한 시도별 경보 여부) 반환
    danger = dangerous_trials(r) if r["cls"] in ("move_in", "move_out") else set()
    lines, caught = {k: [] for k in RULES}, {}
    for rule in RULES.values():
        rule.reset()
    for x, y in frames(r):
        for k, rule in RULES.items():
            alert, score = rule.step(x)
            lines[k].append([r["run"], x["frame"], alert, f"{score:.4f}"])
            if k == r["cls"] and y["active"] and not x["respawn"] and y["trial"] in danger:
                caught[y["trial"]] = caught.get(y["trial"], 0) or alert
    return lines, caught


def main():
    parser = argparse.ArgumentParser(description="Evaluate one detection rule per attack on the 25 test runs")
    parser.add_argument("--out", required=True, help="Folder for the prediction CSV files")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = runs("test")
    paths = {k: os.path.join(args.out, f"preds_{k}.csv") for k in RULES}
    files = {k: open(p, "w", newline="", encoding="utf-8") for k, p in paths.items()}
    writers = {k: csv.writer(f) for k, f in files.items()}
    for w in writers.values():
        w.writerow(["run", "frame", "alert", "score"])

    caught = {"move_in": [], "move_out": []}  # 실제로 위험했던 시도의 경보 여부
    with Pool(max(1, os.cpu_count() // 2)) as pool:
        for r, (lines, hits) in zip(rows, pool.imap(judge_run, rows)):
            for k, w in writers.items():
                w.writerows(lines[k])
            if r["cls"] in caught:
                caught[r["cls"]] += hits.values()
            print(r["run"], flush=True)
    for f in files.values():
        f.close()

    with Pool(3) as pool:  # 채점 하나가 메모리를 약 1 GB 쓰므로 3개씩 실행
        results = pool.starmap(evaluate, [(paths[k], rows) for k in RULES])
    for k, result in zip(RULES, results):
        own = result["per_attack"][k]
        line = (f"{k:<13} 시도 {100 * own['episode_recall']:.1f}%, F1 {own['f1']:.2f}, AUROC {own['auroc']:.2f}, "
                f"오경보 {result['normal_false_alarms_per_hour']:.1f}회/시간")
        if caught.get(k):
            line += f", 위험한 시도 {sum(caught[k])}/{len(caught[k])}"
        print(line)


if __name__ == "__main__":
    main()
