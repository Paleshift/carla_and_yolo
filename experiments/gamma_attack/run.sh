#!/usr/bin/env bash
##### Made by Paleshift #####
##### 연구 단계: 감마 로그 수집 #####

# 25 m부터 시도가 끝날 때까지 화면 전체에 감마 3.0과 대비 0.10~1.00(0.02 간격, 46개 값) 적용
# ./run.sh [CHUNKS=6]

HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../_common.sh"
N="${1:-6}"
mapfile -t LV < <(run_chunks "$HERE" ids_gamma "$N" "$ROOT/controlloc" "${OBST[@]}" --realize gamma \
  --attack-start-dists 25 --blind-levels 100000 --gamma 3.0 \
  --gamma-contrasts 0.10,0.12,0.14,0.16,0.18,0.20,0.22,0.24,0.26,0.28,0.30,0.32,0.34,0.36,0.38,0.40,0.42,0.44,0.46,0.48,0.50,0.52,0.54,0.56,0.58,0.60,0.62,0.64,0.66,0.68,0.70,0.72,0.74,0.76,0.78,0.80,0.82,0.84,0.86,0.88,0.90,0.92,0.94,0.96,0.98,1.00)
analyze_levels "${RESULTS_DIR:-$HERE/results}/$(date +%Y%m%d_%H%M%S)_ids" "${LV[@]}"
echo "===== gamma done: ${#LV[@]}/$N valid chunks ====="; printf '%s\n' "${LV[@]}"
