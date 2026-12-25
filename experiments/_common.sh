#!/usr/bin/env bash
##### Made by Paleshift #####
##### 연구 단계: 모든 실험의 공통 실행 원칙 #####

# 각 실험의 run.sh가 불러 쓰는 공통 함수, 직접 실행하지 않음
# 1. 실행 하나는 최대 1시간(CHUNK_S), 실행마다 CARLA를 새로 시작 (오래 켜 두면 약 5시간 뒤부터 fps가 떨어짐)
# 2. 정상 종료, summary.json 생성, 평균 MIN_FPS 이상을 모두 만족해야 유효, 무효 실행은 results_invalid/로 옮기고 MAX_RETRY번까지 다시 실행
# 3. 시도 간격 EVERY는 10초, 이전 시도가 끝나고 제동 중이 아니며 시속 15 km를 넘을 때만 새 시도 시작
# 4. YOLOv8s 신뢰도 0.3, 차량 20대, 보행자 20명, 화면 없이 실행, 라벨은 xz로 압축, 결과는 results/에 저장 (RESULTS_DIR로 변경 가능)
# 5. 실행이 끝날 때마다 CARLA를 끄고 GPU를 REST_S초(10분) 쉬게 함
# 6. 15초(STUCK_S) 동안 0.5 m 이상 움직이지 못한 차는 새 생성 지점으로 이동
# 짧은 확인 실행 예시: CHUNK_S=60 REST_S=0 ./run.sh 1

set -u
CHUNK_S="${CHUNK_S:-3600}"
MIN_FPS="${MIN_FPS:-10}"
EVERY="${EVERY:-10}"
MAX_RETRY="${MAX_RETRY:-2}"
REST_S="${REST_S:-600}"
TRAFFIC=(--traffic 20 --walkers 20)
STUCK_S="${STUCK_S:-15}"

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP_ROOT/.." && pwd)"
PY="${PY:-$HOME/miniforge3/envs/carla/bin/python}"
CARLA_DIR="${CARLA_DIR:-$HOME/carla}"
CARLA_LOG="$EXP_ROOT/.carla.log"

carla_up() { ss -ltn | grep -q ':2000 '; }

stop_carla() {
  pkill -x CarlaUE4-Linux- 2>/dev/null; pkill -x CarlaUE4.sh 2>/dev/null
  for _ in $(seq 1 30); do pgrep -x CarlaUE4-Linux- >/dev/null || break; sleep 1; done
  pkill -9 -x CarlaUE4-Linux- 2>/dev/null; pkill -9 -x CarlaUE4.sh 2>/dev/null
  for _ in $(seq 1 30); do carla_up || break; sleep 1; done
}

start_carla() {
  # 멈춘 시점을 알 수 있도록 시각을 적은 로그에 이어 쓰기
  echo "===== CARLA start $(date '+%F %T') =====" >> "$CARLA_LOG"
  # 3>&- : CARLA가 run_chunks의 결과 파이프를 물려받으면 호출부가 끝없이 기다림 (2026-12-10)
  (cd "$CARLA_DIR" && nohup ./CarlaUE4.sh -quality-level=Low -windowed -ResX=960 -ResY=540 -prefernvidia \
     >> "$CARLA_LOG" 2>&1 3>&- &) </dev/null >/dev/null 2>&1 3>&-
  for _ in $(seq 1 60); do carla_up && break; sleep 2; done
  sleep 15
  carla_up
}

restart_carla() {
  echo "[carla] restart ($1) $(date '+%F %T')"
  stop_carla; sleep 5
  start_carla || { echo "[carla] FAILED to start - see $CARLA_LOG"; return 1; }
}

# CARLA를 끄고 다음 1시간 실행 전까지 GPU 식히기
rest_gpu() {
  # 항상 CARLA를 끔, 켜진 채로 두면 run_chunks의 결과 파이프가 닫히지 않음 (2026-12-03)
  stop_carla
  [ "$REST_S" -gt 0 ] || return 0
  echo "[rest] CARLA stopped, GPU rest ${REST_S}s from $(date "+%F %T")"
  sleep "$REST_S"
}

# 끝난 실행의 평균 fps (summary.json이 없으면 빈 값)
run_fps() {
  "$PY" -c 'import json,sys
s=json.load(open(sys.argv[1]))
print(round(s["frames"]/s["duration_s"],2) if s.get("duration_s") else 0)' "$1/summary.json" 2>/dev/null
}

# run_chunk <실험 폴더> <이름> <작업 폴더> <명령...>
# 새로 켠 CARLA에서 최대 CHUNK_S초 실행, 검증과 재시도 후 결과 폴더를 fd 3으로 출력
run_chunk() {
  local exp="$1" tag="$2" wd="$3"; shift 3
  local try out code fps why
  for try in $(seq 0 "$MAX_RETRY"); do
    restart_carla "before $tag, try $try" || { stop_carla; sleep 30; continue; }
    out="${RESULTS_DIR:-$exp/results}/$(date +%Y%m%d_%H%M%S)_${tag}"; mkdir -p "$out"
    # 검증이 끝나야 지움, 중간에 끊긴 실행은 이 파일이 남아 valid_runs에서 제외 (2026-12-10)
    echo "started $(date '+%F %T')" > "$out/RUNNING"
    echo "[$tag] start $(date '+%F %T') ${CHUNK_S}s -> $out"
    ( cd "$wd" && "$@" -d "$CHUNK_S" --save-dir "$out" --labels-out "$out/labels.jsonl" \
        --no-display ) > "$out/log.txt" 2>&1
    code=$?
    fps="$(run_fps "$out")"
    why=""
    [ "$code" -eq 0 ] || why="exit_$code"
    [ -n "$why" ] || [ -f "$out/summary.json" ] || why="no_summary"
    [ -n "$why" ] || "$PY" -c "import sys; sys.exit(0 if float('${fps:-0}') >= $MIN_FPS else 1)" \
        || why="slow_fps_${fps}"
    # 엔진은 SIGTERM과 SIGINT를 받아도 정상 종료하므로
    # CHUNK_S(여유 10초)를 채우지 못한 실행은 끊긴 실행으로 처리 (2026-12-10)
    [ -n "$why" ] || "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])).get('duration_s') or 0; \
sys.exit(0 if d >= $CHUNK_S - 10 else 1)" "$out/summary.json" || why="short_run"
    echo "[$tag] end   $(date '+%F %T') exit=$code fps=${fps:-?} ${why:-OK}"; tail -1 "$out/log.txt"
    # xz -9e는 labels.jsonl에서 gzip보다 약 44% 작음 (2026-11-20)
    # 1시간 파일 하나에 약 2분, xzcat이나 파이썬 lzma.open으로 읽기
    [ -f "$out/labels.jsonl" ] && xz -9e -T1 -f "$out/labels.jsonl"
    "$PY" "$EXP_ROOT/_purge_actors.py" || true
    rest_gpu
    rm -f "$out/RUNNING"
    if [ -z "$why" ]; then
      echo "$out" >&3
      return 0
    fi
    mkdir -p "$exp/results_invalid"
    echo "$why" > "$out/INVALID.txt"
    mv "$out" "$exp/results_invalid/"
    echo "[$tag] INVALID ($why) -> results_invalid/, retrying"
  done
  echo "[$tag] gave up after $((MAX_RETRY + 1)) tries"
  stop_carla
  return 1
}

# valid_runs <폴더>... : 끝까지 돌고 검증을 통과한 실행 폴더만 출력
valid_runs() {
  local d
  for d in "$@"; do
    [ -d "$d" ] && [ -f "$d/summary.json" ] && [ ! -e "$d/RUNNING" ] && [ ! -e "$d/INVALID.txt" ] && echo "$d"
  done
}

# run_chunks <실험 폴더> <이름> <개수> <작업 폴더> <명령...>
# 1시간 실행을 n번 이어서 수행, 유효한 결과 폴더를 한 줄에 하나씩 출력
run_chunks() {
  local exp="$1" tag="$2" n="$3"; shift 3
  local i
  for i in $(seq 1 "$n"); do
    run_chunk "$exp" "${tag}_${i}of${n}" "$@" 3>&1 1>&2
  done
}

# 단계별 실험의 실행들을 합쳐 결과표 작성
analyze_levels() {  # <결과 이름> <폴더>...
  local pre="$1"; shift
  [ $# -gt 0 ] || { echo "[analyze] no valid chunks"; return 0; }
  ( cd "$ROOT/controlloc" && "$PY" analyze_sweep.py "$@" --csv "${pre}_sweep.csv" --plot "${pre}_sweep.png" ) \
      | tee "${pre}_sweep.txt"
}

# normal, move_out, overlay, gamma, glare, freeze가 함께 쓰는 장애물 장면 (2026-12-03)
# EVERY초마다 35 m 앞 차선에 차 또는 보행자 배치
OBST=("$PY" -u controlloc_sim.py --attack-goal move-out --obstacle-kind mixed --obstacle-every "$EVERY"
      --obstacle-dist 35 "${TRAFFIC[@]}" --stuck-reset "$STUCK_S")
