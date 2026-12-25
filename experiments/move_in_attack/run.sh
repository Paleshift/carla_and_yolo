#!/usr/bin/env bash
##### Made by Paleshift #####
##### 연구 단계: move-in 로그 수집 #####

# 10~30 m 앞에 가상의 차를 1~10프레임 동안 신뢰도 0.1~0.9로 추가
# 10 x 21 x 9 = 1890개 조합을 섞어 한 번씩 사용, 순서는 유효한 실행끼리 이어짐 (movein_schedule.json)
# ./run.sh [CHUNKS=5]

HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../_common.sh"
N="${1:-5}"
# 묶음마다 조합 순서 하나를 유효한 실행끼리 이어 씀 (2026-12-10)
# 상태 파일에 시드와 이미 뽑은 조합 수 저장, 지우면 새 순서로 시작
STATE="${MOVEIN_STATE:-${RESULTS_DIR:-$HERE/results}/movein_schedule.json}"; mkdir -p "$(dirname "$STATE")"
LV=()
for i in $(seq 1 "$N"); do
  read -r SEED SKIP < <(cd "$ROOT/controlloc" && "$PY" -m src.sched_state get "$STATE")
  d="$(run_chunk "$HERE" "ids_move_in_${i}of${N}" "$ROOT/controlloc" \
    "$PY" -u controlloc_sim.py --attack-goal move-in --realize inject --attack-every "$EVERY" "${TRAFFIC[@]}" \
    --stuck-reset "$STUCK_S" --inject-levels "$(seq -s, 1 10)" --inject-dists "$(seq -s, 10 30)" \
    --inject-confs 0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9 --inject-seed "$SEED" --inject-skip "$SKIP" 3>&1 1>&2)"
  [ -n "$d" ] || continue
  LV+=("$d")
  ( cd "$ROOT/controlloc" && "$PY" -m src.sched_state merge "$STATE" "$d" ) >&2
done
analyze_levels "${RESULTS_DIR:-$HERE/results}/$(date +%Y%m%d_%H%M%S)_ids" "${LV[@]}"
echo "===== move_in done: ${#LV[@]}/$N valid chunks ====="; printf '%s\n' "${LV[@]}"
