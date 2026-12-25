#!/usr/bin/env bash
##### Made by Paleshift #####
##### 연구 단계: move-out 로그 수집 #####

# 실제 장애물이 제동 거리에 들어온 순간부터 1~50프레임 동안 상자를 옆으로 밀어 숨김
# ./run.sh [CHUNKS=5]

HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../_common.sh"
N="${1:-5}"
mapfile -t LV < <(run_chunks "$HERE" ids_move_out "$N" "$ROOT/controlloc" "${OBST[@]}" --realize inject \
  --blind-levels "$(seq -s, 1 50)")
analyze_levels "${RESULTS_DIR:-$HERE/results}/$(date +%Y%m%d_%H%M%S)_ids" "${LV[@]}"
echo "===== move_out done: ${#LV[@]}/$N valid chunks ====="; printf '%s\n' "${LV[@]}"
