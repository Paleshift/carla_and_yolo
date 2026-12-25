#!/usr/bin/env bash
##### Made by Paleshift #####
##### 연구 단계: 화면 멈춤과 지연 로그 수집 (freeze) #####

# hold: 창 직전 화면을 5, 10, 20, 30, 40프레임 동안 반복, 시작 거리 25, 20, 15 m
# delay: 시도가 끝날 때까지 3, 5, 10, 15, 20프레임 늦은 화면 재생, 시작 거리 20, 15 m
# delay를 25 m에서 시작하면 장애물이 생기기 전 화면이 나올 수 있어 제외
# ./run.sh [HOLD_CHUNKS=3] [DELAY_CHUNKS=3]

HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../_common.sh"
NH="${1:-3}"; ND="${2:-3}"
F=("${OBST[@]}" --realize freeze)
mapfile -t HO < <(run_chunks "$HERE" ids_freeze_hold "$NH" "$ROOT/controlloc" "${F[@]}" \
  --attack-start-dists 25,20,15 --freeze-mode hold --blind-levels 5,10,20,30,40)
analyze_levels "${RESULTS_DIR:-$HERE/results}/$(date +%Y%m%d_%H%M%S)_ids_hold" "${HO[@]}"
mapfile -t DE < <(run_chunks "$HERE" ids_freeze_delay "$ND" "$ROOT/controlloc" "${F[@]}" \
  --attack-start-dists 20,15 --freeze-mode delay --freeze-delays 3,5,10,15,20 --blind-levels 100000)
analyze_levels "${RESULTS_DIR:-$HERE/results}/$(date +%Y%m%d_%H%M%S)_ids_delay" "${DE[@]}"
echo "===== freeze done: hold ${#HO[@]}/$NH, delay ${#DE[@]}/$ND valid chunks ====="; printf '%s\n' "${HO[@]}" "${DE[@]}"
