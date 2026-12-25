##### Made by Paleshift #####
##### 연구 단계: IDS 결과 비교 #####

# ids/<이름>/out/의 result_test.json 또는 result_val0~3.json 평균을 읽어 main_score 순으로 출력
# python ids_dataset/leaderboard.py [test|val]

##### 기본 라이브러리 #####
import glob
import json
import os
import sys

##########

##### 설정값 #####

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

##########

##### 순위표 #####

def main(kind):  # IDS별 결과를 모아 순위표 출력
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "ids", "*", ""))):
        name = os.path.basename(os.path.dirname(d))
        files = [os.path.join(d, "out", "result_test.json")] if kind == "test" else \
            sorted(glob.glob(os.path.join(d, "out", "result_val[0-3].json")))
        res = [json.load(open(f, encoding="utf-8")) for f in files if os.path.exists(f)]
        if not res:
            continue
        avg = lambda k: sum(r[k] for r in res) / len(res)
        pa = {c: sum(r["per_attack"][c]["f1"] for r in res) / len(res) for c in res[0]["per_attack"]}
        rows.append((avg("main_score"), name, len(res), avg("normal_false_alarms_per_hour"), pa))
    if not rows:
        sys.exit(f"ids/*/out/에 {kind} 결과가 없음")
    cols = list(rows[0][4])
    print(f'{"이름":16s}{"점수":>8s}{"묶음":>5s}{"오경보/h":>9s}' + "".join(f"{c[:9]:>10s}" for c in cols))
    for sc, name, k, fa, pa in sorted(rows, reverse=True):
        print(f"{name:16s}{sc:8.4f}{k:5d}{fa:9.1f}" + "".join(f"{pa[c]:10.3f}" for c in cols))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test")
