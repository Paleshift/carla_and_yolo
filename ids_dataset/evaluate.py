##### Made by Paleshift #####
##### 연구 단계: IDS 공통 채점 #####

# 모든 IDS가 똑같이 쓰는 테스트 채점기
# 보통은 runner.py가 예측과 채점을 한 번에 수행, 예측 CSV만 따로 채점할 때만 직접 실행
# python ids_dataset/evaluate.py preds.csv --split test
# python ids_dataset/evaluate.py preds.csv --split val --fold 0
#
# 예측 파일 형식: run,frame,alert[,score] (머리줄 필수)
# 채점 대상 실행의 모든 프레임에 한 줄씩 필요, 빠지거나 남는 줄이 있으면 오류
# alert는 0 또는 1, score는 선택 항목이며 클수록 공격 의심(AUROC 계산용)
# 경보는 그 프레임과 이전 프레임만 보고 결정, 미래 프레임 사용 금지
#
# 채점 규칙
# 정답은 attack.active, 순간이동 직후 프레임(respawn)은 채점에서 제외
# 공격 7종마다 그 공격의 테스트 실행과 normal 테스트 실행을 묶어 프레임 단위 정밀도, 재현율, F1, 오경보율 계산
# 시도 탐지율: 조작 프레임 중 한 번이라도 경보가 울리면 탐지로 판정
# 지연: 첫 조작 프레임부터 그 시도의 첫 경보까지 걸린 시간(초)
# normal 오경보: normal 실행에서 경보가 0에서 1로 켜진 횟수를 주행 시간으로 나눈 값
# main_score: 공격 7종 F1의 평균

##### 기본 라이브러리 #####
import argparse
import csv
import json
import os
import statistics
import sys
from collections import defaultdict

##### 프로젝트 모듈 #####
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ATTACKS, truth_rows
from load import runs

##########

##### 채점 함수 #####

def load_preds(path):  # 예측 CSV 읽기와 형식 검사
    preds, has_score = {}, None
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        need = {"run", "frame", "alert"}
        if not need <= set(rd.fieldnames or ()):
            sys.exit(f"예측 파일 머리줄에 {sorted(need)}가 있어야 함 (지금: {rd.fieldnames})")
        has_score = "score" in rd.fieldnames
        rows = list(rd)
        if has_score and any(r["score"] == "" for r in rows):
            has_score = False  # 점수가 빈 줄이 있으면 AUROC는 계산하지 않음
        for i, r in enumerate(rows, 2):
            a = r["alert"].strip()
            if a not in ("0", "1"):
                sys.exit(f"{i}번째 줄: alert는 0 또는 1이어야 함 (지금: {a!r})")
            k = (r["run"], int(r["frame"]))
            if k in preds:
                sys.exit(f"{i}번째 줄: 같은 프레임이 두 번 나옴 {k}")
            preds[k] = (a == "1", float(r["score"]) if has_score else None)
    return preds, has_score


def auroc(pos, neg):  # 순위합으로 AUROC 계산
    if not pos or not neg:
        return None
    allv = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + 1 + j) / 2
        rank_sum += avg * sum(1 for _, y in allv[i:j] if y)
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)


def evaluate(pred_path, run_rows):  # 예측 파일 채점
    preds, has_score = load_preds(pred_path)
    cnt = defaultdict(lambda: {"tp": 0, "fn": 0, "fp": 0, "tn": 0, "near_fp": 0, "near_neg": 0})
    pos_s, neg_s = defaultdict(list), defaultdict(list)
    episodes = {}  # (run, trial)별 [공격 종류, 첫 조작 시각, 첫 경보 시각]
    normal_onsets, normal_hours = 0, 0.0
    cur_run, prev_alert, t0, t1 = None, False, None, None
    missing = 0

    def close_run():  # 실행 하나의 주행 시간 마감
        nonlocal normal_hours
        if cur_run is not None and cur_cls == "normal":
            normal_hours += (t1 - t0) / 3600

    cur_cls = None
    for row in run_rows:
        for r in truth_rows(row):
            k = (r["run"], r["frame"])
            p = preds.pop(k, None)
            if p is None:
                missing += 1
                continue
            if r["run"] != cur_run:
                close_run()
                cur_run, cur_cls, prev_alert, t0 = r["run"], r["cls"], False, r["t"]
            t1 = r["t"]
            if r["respawn"]:
                continue
            alert, score = p
            c, act = r["cls"], r["active"]
            near = r["gap_m"] is not None and r["gap_m"] <= 35
            if act:
                cnt[c]["tp" if alert else "fn"] += 1
                if has_score:
                    pos_s[c].append(score)
                ek = (r["run"], r["trial"])
                e = episodes.setdefault(ek, [c, t1, None])
                if alert and e[2] is None:
                    e[2] = t1
            else:
                cnt[c]["fp" if alert else "tn"] += 1
                if near:
                    cnt[c]["near_neg"] += 1
                    cnt[c]["near_fp"] += alert
                if has_score:
                    neg_s[c].append(score)
            if c == "normal" and alert and not prev_alert:
                normal_onsets += 1
            prev_alert = alert
    close_run()
    if missing or preds:
        sys.exit(f"예측 파일이 채점 대상 프레임과 맞지 않음: 빠진 프레임 {missing}개, 대상에 없는 줄 {len(preds)}개")

    nm = cnt["normal"]
    out = {"per_attack": {}}
    for c in ATTACKS:
        a = cnt[c]
        tp, fn = a["tp"], a["fn"]
        fp, tn = a["fp"] + nm["fp"], a["tn"] + nm["tn"]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        eps = [e for e in episodes.values() if e[0] == c]
        det = [e for e in eps if e[2] is not None]
        nn = a["near_neg"] + nm["near_neg"]
        out["per_attack"][c] = {
            "frames_pos": tp + fn, "frames_neg": fp + tn, "precision": prec, "recall": rec, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "fpr_near_obstacle": (a["near_fp"] + nm["near_fp"]) / nn if nn else 0.0,
            "episodes": len(eps), "episode_recall": len(det) / len(eps) if eps else 0.0,
            "delay_median_s": statistics.median(e[2] - e[1] for e in det) if det else None,
            "auroc": auroc(pos_s[c], neg_s[c] + neg_s["normal"]) if has_score else None,
        }
    out["normal_false_alarms_per_hour"] = normal_onsets / normal_hours if normal_hours else 0.0
    out["normal_fpr"] = nm["fp"] / (nm["fp"] + nm["tn"]) if nm["fp"] + nm["tn"] else 0.0
    out["frames_scored"] = sum(v["tp"] + v["fn"] + v["fp"] + v["tn"] for v in cnt.values())
    out["runs"] = [r["run"] for r in run_rows]
    out["main_score"] = sum(v["f1"] for v in out["per_attack"].values()) / len(ATTACKS)
    return out


def eval_runs(split, fold=None):  # 채점 대상 실행 선택
    if split == "test":
        return runs("test")
    if fold is None:
        sys.exit("--split val에는 --fold 0~3이 필요함")
    return runs("val", fold=fold)


def show(o):  # 채점 결과 표 출력
    f = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"
    print(f'{"공격":13s}{"양성프레임":>10s}{"정밀도":>8s}{"재현율":>8s}{"F1":>7s}{"오경보율":>9s}'
          f'{"접근구간오경보":>13s}{"시도":>6s}{"시도탐지":>9s}{"지연중앙s":>9s}{"AUROC":>7s}')
    for c, v in o["per_attack"].items():
        print(f'{c:13s}{v["frames_pos"]:>10d}{f(v["precision"]):>8s}{f(v["recall"]):>8s}{f(v["f1"]):>7s}'
              f'{f(v["fpr"], 4):>9s}{f(v["fpr_near_obstacle"], 4):>13s}{v["episodes"]:>6d}'
              f'{f(v["episode_recall"]):>9s}{f(v["delay_median_s"], 2):>9s}{f(v["auroc"]):>7s}')
    print(f'\nnormal 오경보율 {o["normal_fpr"]:.4f}, normal 오경보 {o["normal_false_alarms_per_hour"]:.1f}회/시간')
    print(f'순위 점수(main_score, 공격 7종 F1 평균) = {o["main_score"]:.4f}')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("preds")
    ap.add_argument("--split", choices=("test", "val"), required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--json")
    a = ap.parse_args()
    res = evaluate(a.preds, eval_runs(a.split, a.fold))
    show(res)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fo:
            json.dump(res, fo, ensure_ascii=False, indent=1)
