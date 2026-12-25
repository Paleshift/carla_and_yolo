#!/usr/bin/env bash
##### Made by Paleshift #####
##### 연구 단계: 수집 전 전체 점검 #####

# 모든 실험을 CHECK_S초(기본 120초)씩 한 번 실행하고 라벨 형식이 같은지 검사
# 결과: _smoke/<시각>_check_all/<실험>/
# ./run_check_all.sh [CHECK_S=120]

H="$(cd "$(dirname "$0")" && pwd)"
S="${1:-120}"; TS="$(date +%Y%m%d_%H%M%S)"; OUT="$H/_smoke/${TS}_check_all"
export CHUNK_S="$S" REST_S=0
echo "===== check all start $(date '+%F %T') ${S}s each -> $OUT ====="
for e in normal move_in_attack move_out_attack gamma_attack glare_attack; do
  RESULTS_DIR="$OUT/$e" "$H/$e/run.sh" 1
done
RESULTS_DIR="$OUT/frame_attack" "$H/frame_attack/run.sh" 1 1
RESULTS_DIR="$OUT/overlay_attack" REST_S=0 "$H/overlay_attack/run_balanced.sh" check 1
mapfile -t RUNS < <(ls -d "$OUT"/*/*_ids_* "$OUT"/overlay_attack/check/*_ids_* 2>/dev/null | grep -v '\.' | while read -r d; do [ -e "$d/RUNNING" ] || echo "$d"; done)
"$HOME/miniforge3/envs/carla/bin/python" "$H/check_labels.py" "${RUNS[@]}" | tee "$OUT/check_labels.txt"
echo "===== check all done $(date '+%F %T') ====="
