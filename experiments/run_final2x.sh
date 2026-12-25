#!/usr/bin/env bash
##### Made by Paleshift #####
##### 연구 단계: 최종 로그 수집 (final2x, 유효한 1시간 실행 78개) #####

# 12월 1차 수집(39개)의 정확히 2배 수집 (2026-12-10 ~ 12-14)
# normal 12, move_in 10, move_out 10, overlay 10(균형 수집), gamma 12, glare 12, freeze hold 6, freeze delay 6
# 실험마다 유효 실행이 목표 수가 될 때까지 최대 TOPUP번 보충, 목표를 넘기지 않음
# 결과: <실험>/results/final2x_<날짜>/ (move_in 순서 상태와 overlay 할당량 장부 포함)
# ./run_final2x.sh [TAG=final2x_YYYYMMDD]   (같은 TAG로 다시 실행하면 부족한 실행만 이어서 수행)

H="$(cd "$(dirname "$0")" && pwd)"
TAG="${1:-final2x_$(date +%Y%m%d)}"
TOPUP="${TOPUP:-5}"
source "$H/_common.sh"    # valid_runs 함수
PLAN=("normal 12" "move_in_attack 10" "move_out_attack 10" "overlay_attack 10" "gamma_attack 12"
      "glare_attack 12" "freeze_hold 6" "freeze_delay 6")
dir_of() { case "$1" in freeze_*) echo "$H/frame_attack/results/$TAG";; *) echo "$H/$1/results/$TAG";; esac; }
have() {  # 항목별 현재 유효 실행 목록
  local d; d="$(dir_of "$1")"
  case "$1" in
    freeze_hold)  valid_runs "$d"/*_ids_freeze_hold_* ;;
    freeze_delay) valid_runs "$d"/*_ids_freeze_delay_* ;;
    overlay_attack) valid_runs "$d"/*_ids_overlay_bal_* ;;
    *) valid_runs "$d"/*_ids_* ;;
  esac | wc -l
}
echo "===== final2x $TAG start $(date '+%F %T') ====="
for item in "${PLAN[@]}"; do
  set -- $item; name="$1"; want="$2"
  for round in $(seq 1 "$TOPUP"); do
    got="$(have "$name")"; miss=$((want - got))
    [ "$miss" -gt 0 ] || break
    echo "===== final2x $name: $got/$want valid, running $miss more (round $round) $(date '+%F %T') ====="
    d="$(dir_of "$name")"; mkdir -p "$d"
    case "$name" in
      overlay_attack) RESULTS_DIR="$H/overlay_attack/results" "$H/overlay_attack/run_balanced.sh" "$TAG" "$miss" ;;
      freeze_hold)    RESULTS_DIR="$d" "$H/frame_attack/run.sh" "$miss" 0 ;;
      freeze_delay)   RESULTS_DIR="$d" "$H/frame_attack/run.sh" 0 "$miss" ;;
      *)              RESULTS_DIR="$d" "$H/$name/run.sh" "$miss" ;;
    esac
  done
  echo "===== final2x $name: $(have "$name")/$want valid $(date '+%F %T') ====="
done
mapfile -t RUNS < <(for item in "${PLAN[@]}"; do set -- $item; d="$(dir_of "$1")"; valid_runs "$d"/*_ids_*; done | sort -u)
"$PY" "$H/check_labels.py" "${RUNS[@]}" > "$H/${TAG}_check_labels.txt" 2>&1; tail -3 "$H/${TAG}_check_labels.txt"
echo "===== final2x $TAG done $(date '+%F %T') ====="
