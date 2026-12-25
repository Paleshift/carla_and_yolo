#!/usr/bin/env bash
##### Made by Paleshift #####
##### 연구 단계: glare 로그 수집 #####

# 25 m 앞 장애물 상자에 흰 빛 조준, 크기 0.5~2, 세기 0.25~1, 20~60프레임의 80개 조합
# ./run.sh [CHUNKS=6]

HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../_common.sh"
N="${1:-6}"
mapfile -t LV < <(run_chunks "$HERE" ids_glare "$N" "$ROOT/controlloc" "${OBST[@]}" --realize glare \
  --attack-start-dists 25 --blind-levels 20,30,40,50,60 --glare-sizes 0.5,1,1.5,2 \
  --glare-intensities 0.25,0.5,0.75,1)
analyze_levels "${RESULTS_DIR:-$HERE/results}/$(date +%Y%m%d_%H%M%S)_ids" "${LV[@]}"
echo "===== glare done: ${#LV[@]}/$N valid chunks ====="; printf '%s\n' "${LV[@]}"
