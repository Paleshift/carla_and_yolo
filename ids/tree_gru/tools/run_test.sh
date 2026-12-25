#!/bin/bash
##### 공동 연구자 작성 코드 #####
##### 연구 단계: IDS 최종 테스트 1회 실행 #####

# 방법을 확정한 뒤 공통 실행기로 테스트를 한 번만 실행
# out/test.lock 폴더로 실수로 두 번 실행되는 일을 막음

cd "$(dirname "$0")/../../.." || exit 1
mkdir ids/tree_gru/out/test.lock 2>/dev/null || { echo "test was already started (ids/tree_gru/out/test.lock)"; exit 1; }
date '+%F %T start' > ids/tree_gru/out/test.lock/info
git rev-parse HEAD >> ids/tree_gru/out/test.lock/info 2>/dev/null
python3 -u ids_dataset/runner.py ids/tree_gru/ids.py --split test > ids/tree_gru/out/test.log 2>&1
echo "exit $? $(date '+%F %T')" >> ids/tree_gru/out/test.lock/info
