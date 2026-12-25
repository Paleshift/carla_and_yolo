#!/usr/bin/env bash
##### Made by Paleshift #####
##### 연구 단계: overlay 로그 수집 (12월 1차 수집용) #####

# 25 m 앞 장애물 상자 중앙에 patches/v8 패치 합성, 크기 0.3, 0.5, 0.7과 10~50프레임
# ./run.sh [CHUNKS=5]

HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../_common.sh"
N="${1:-5}"
mapfile -t LV < <(run_chunks "$HERE" ids_overlay "$N" "$ROOT/controlloc" "${OBST[@]}" --realize overlay \
  --attack-start-dists 25 --patch-manifest patches/v8/manifest.json --overlay-sizes 0.3,0.5,0.7 \
  --blind-levels 10,20,30,40,50)
analyze_levels "${RESULTS_DIR:-$HERE/results}/$(date +%Y%m%d_%H%M%S)_ids" "${LV[@]}"
echo "===== overlay done: ${#LV[@]}/$N valid chunks ====="; printf '%s\n' "${LV[@]}"
