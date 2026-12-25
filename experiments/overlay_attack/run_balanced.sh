#!/usr/bin/env bash
##### Made by Paleshift #####
##### 연구 단계: overlay 균형 수집 (최종 수집에 사용) #####

# 패치 크기 0.2~0.7과 상자 안 위치 5곳, 크기와 위치마다 따로 최적화한 패치(patches/v8_pos) 사용
# 크기마다 성공(충돌, 지나침)과 실패(정지)를 목표 수까지 모으고, 모두 채우면 목표를 30 올림 (quota.json, src/quota.py)
# 이 수집만 시도 간격 5초, 시도 종료 즉시 재배치, 휴식 3분, 나머지는 _common.sh와 동일
# ./run_balanced.sh [BATCH=bal_YYYYMMDD] [MAX_CHUNKS=24]   (같은 BATCH로 다시 실행하면 장부부터 이어서 수행)

export EVERY="${EVERY:-5}" REST_S="${REST_S:-180}"
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../_common.sh"
BATCH="${1:-bal_$(date +%Y%m%d)}"; MAX_CHUNKS="${2:-24}"
SIZES=0.2,0.3,0.4,0.5,0.6,0.7
export RESULTS_DIR="${RESULTS_DIR:-$HERE/results}/$BATCH"; mkdir -p "$RESULTS_DIR"
LEDGER="$RESULTS_DIR/quota.json"
echo "===== overlay balanced $BATCH start $(date '+%F %T') (max $MAX_CHUNKS runs, EVERY=$EVERY REST_S=$REST_S) ====="
DIRS=()
for i in $(seq 1 "$MAX_CHUNKS"); do
  d="$(run_chunk "$HERE" "ids_overlay_bal_${BATCH}_$i" "$ROOT/controlloc" "${OBST[@]}" --realize overlay \
      --attack-start-dists 25 --patch-manifest patches/v8_pos/manifest.json \
      --overlay-sizes "$SIZES" --overlay-positions center,top,bottom,left,right \
      --blind-levels 10,20,30,40,50,60,70,80 --quota-file "$LEDGER" --respawn-after-trial 3>&1 1>&2)"
  [ -n "$d" ] || continue
  DIRS+=("$d")
  ( cd "$ROOT/controlloc" && "$PY" -m src.quota merge "$LEDGER" "$d" --sizes "$SIZES" && "$PY" -m src.quota show "$LEDGER" )
done
# 이 묶음의 모든 유효 실행 (같은 BATCH로 앞서 실행한 결과 포함)
mapfile -t ALL < <(valid_runs "$RESULTS_DIR"/*_ids_overlay_bal_*)
( cd "$ROOT/controlloc" && "$PY" summarize_balanced.py "${ALL[@]}" --csv "$RESULTS_DIR/summary_size_pos.csv" ) \
    | tee "$RESULTS_DIR/summary_size_pos.txt"
analyze_levels "$RESULTS_DIR/$(date +%Y%m%d_%H%M%S)_bal" "${ALL[@]}"
echo "===== overlay balanced $BATCH done: ${#DIRS[@]}/$MAX_CHUNKS valid runs this call ====="
