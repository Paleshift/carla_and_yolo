##### Made by Paleshift #####
##### 연구 단계: move-in 조합 순서 이어가기 #####

# 1시간 실행 하나가 전체 1890개 조합(프레임, 거리, 신뢰도) 중 약 265개만 뽑으므로 실행끼리 같은 순서를 이어 쓰기 위한 상태 저장
# 묶음마다 시드 하나와 유효 실행이 뽑은 조합 수를 저장, 다음 실행은 그 뒤부터 계속
# 무효 실행은 병합하지 않음
# python -m src.sched_state get <state.json>
# python -m src.sched_state merge <state.json> <run>

##### 기본 라이브러리 #####
import json
import os
import random
import sys

##### 프로젝트 모듈 #####
from src.quota import save_ledger as _save_atomic

##########

##### 순서 상태 관리 #####

def load_state(path):  # 상태 읽기, 없으면 시드 생성
    path = str(path)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"seed": random.SystemRandom().randrange(1, 2**31), "drawn": 0, "merged_runs": []}


def main(argv=None):  # get과 merge 명령 처리
    argv = sys.argv[1:] if argv is None else argv
    cmd, path = argv[0], argv[1]
    st = load_state(path)
    if cmd == "get":
        if not os.path.exists(path):
            _save_atomic(path, st)
        print(st["seed"], st["drawn"])
        return 0
    if cmd == "merge":
        run = os.path.normpath(argv[2])
        rid = os.path.basename(run)
        if rid in st["merged_runs"]:
            print(f"{rid} already merged")
            return 0
        with open(os.path.join(run, "summary.json")) as f:
            n = int(json.load(f).get("controlloc", {}).get("movein_cells_drawn") or 0)
        st["drawn"] += n
        st["merged_runs"].append(rid)
        _save_atomic(path, st)
        print(f"merged {rid}: +{n} cells -> {st['drawn']} drawn")
        return 0
    print('get <state.json> prints "<seed> <drawn>"; merge <state.json> <run> adds movein_cells_drawn once')
    return 2


if __name__ == "__main__":
    sys.exit(main())
