#!/usr/bin/env bash
##### Made by Paleshift #####
##### 연구 단계: 크기와 위치별 YOLOv8 패치 생성 #####

# hide 패치 4계열(hc0, hc1은 차, hw0, hw1은 보행자) x 크기 6개 x 위치 5곳 = 120장, 500번씩 최적화
# 대조 패치 3장(noise0, gray0, v5t0)은 patches/v8에서 복사해 실행 때 크기를 맞춤
# 이미 만든 패치는 건너뛰므로 중단 후 다시 실행 가능
# cd controlloc && bash gen_patches_v8_pos.sh 2>&1 | tee patches/v8_pos/gen.log

set -u
cd "$(dirname "$0")"
PY="${PY:-$HOME/miniforge3/envs/carla/bin/python}"
OUT=patches/v8_pos
mkdir -p "$OUT"
SIZES="0.2 0.3 0.4 0.5 0.6 0.7"
POSS="center top bottom left right"
in_manifest() { [ -f "$OUT/manifest.json" ] && "$PY" -c "import json,sys; sys.exit(0 if any(e['id']==sys.argv[2] for e in json.load(open(sys.argv[1]))) else 1)" "$OUT/manifest.json" "$1"; }
echo "===== gen start $(date '+%F %T') ====="
for fam in "hc0 hide-car 0 car" "hc1 hide-car 1 car" "hw0 hide-walker 0 walker" "hw1 hide-walker 1 walker"; do
  set -- $fam; F=$1; KIND=$2; SEED=$3; CAP=$4
  for s in $SIZES; do for p in $POSS; do
    ID="${F}_s${s}_${p}"
    if [ -f "$OUT/$ID.png" ] && in_manifest "$ID"; then continue; fi
    t0=$(date +%s)
    "$PY" generate_patch_v8.py --kind "$KIND" --id "$ID" --family "$F" --seed "$SEED" --size "$s" --pos "$p" \
      --epochs 500 --manifest-frames "eot_frames/$CAP/manifest.json" --out-dir "$OUT" --device 0 || exit 1
    echo "[$ID] $(( $(date +%s) - t0 )) s"
  done; done
done
for c in noise0 gray0 v5t0; do
  in_manifest "$c" && continue
  cp patches/v8/$c.png "$OUT/$c.png"
  "$PY" - "$OUT/manifest.json" "$c" <<'PYEOF'
import json, os, sys
path, cid = sys.argv[1], sys.argv[2]
src = {e["id"]: e for e in json.load(open("patches/v8/manifest.json"))}[cid]
m = json.load(open(path)) if os.path.exists(path) else []
m.append({**src, "family": cid, "size": None, "pos": None, "copied_from": "patches/v8"})
json.dump(m, open(path, "w"), indent=2)
PYEOF
done
echo "===== gen done $(date '+%F %T') ====="
