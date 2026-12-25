#!/bin/bash
##### 공동 연구자 작성 코드 #####
##### 연구 단계: IDS 검증 묶음 4개 차례로 실행 #####

# bash ids/tree_gru/tools/run_val.sh   (로그: ids/tree_gru/out/val<k>.log)

cd "$(dirname "$0")/../../.." || exit 1
for k in ${FOLDS:-0 1 2 3}; do
  python3 -u ids_dataset/runner.py ids/tree_gru/ids.py --split val --fold "$k" > "ids/tree_gru/out/val$k.log" 2>&1 || echo "fold $k failed" >> ids/tree_gru/out/val_failed.txt
done
