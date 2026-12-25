#!/usr/bin/env bash
##### Made by Paleshift #####
##### 연구 단계: 정상 주행 로그 수집 #####

# 공격 없음, 공격 실험과 같은 장면(35 m 앞 차 또는 보행자, 10초 간격)과 같은 엔진 사용
# ./run.sh [CHUNKS=6]

HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../_common.sh"
N="${1:-6}"
mapfile -t DIRS < <(run_chunks "$HERE" ids_normal "$N" "$ROOT/controlloc" "${OBST[@]}" --realize inject --no-attack)
echo "===== normal done: ${#DIRS[@]}/$N valid chunks ====="; printf '%s\n' "${DIRS[@]}"
