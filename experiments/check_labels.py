##### Made by Paleshift #####
##### 연구 단계: 라벨 형식 검사 #####

# 모든 실험이 같은 라벨 형식(ids-v1)을 쓰는지 검사
# 실행별 프레임 수, 항목 수, 조작 프레임 수 출력, 하나라도 어긋나면 종료 코드 1
# 검사 항목: 최상위 항목 일치, attack 항목 일치, 조작 프레임의 det_clean 존재, 화면 통계 존재, 이전 항목과 attack.active 일치
# python check_labels.py <실행 폴더>...

##### 기본 라이브러리 #####
import collections
import json
import lzma
import os
import sys

##########

##### 라벨 검사 #####

def frames_of(d):  # labels.jsonl 또는 압축본을 한 줄씩 읽기
    p = os.path.join(d, "labels.jsonl.xz")
    f = lzma.open(p, "rt") if os.path.exists(p) else open(os.path.join(d, "labels.jsonl"))
    with f:
        for line in f:
            yield json.loads(line)


def main(dirs):  # 실행 목록 검사
    bad, keysets, params = [], collections.Counter(), collections.defaultdict(set)
    for d in dirs:
        n = act = 0
        exps = set()
        for r in frames_of(d):
            n += 1
            ks = frozenset(r)
            keysets[ks] += 1
            exps.add(r["exp"])
            a = r["attack"]
            if set(a) != {"kind", "window", "active", "tick", "params"}:
                bad.append((d, "attack keys", sorted(a)))
            if a["params"] is not None:
                params[r["exp"]].add(frozenset(a["params"]))
            if a["active"]:
                act += 1
                if r["det_clean"] is None:
                    bad.append((d, "active frame without det_clean", r["frame"]))
            if r["img"] is None:
                bad.append((d, "no img", r["frame"]))
            if r["corrupted"] != int(a["active"]):
                bad.append((d, "corrupted != attack.active", r["frame"]))
        print(f"{os.path.basename(d):45s} exp={','.join(sorted(exps)):9s} frames={n:6d} active={act:5d}")
        if n == 0:
            bad.append((d, "no frames", None))
    print(f"\nkey sets seen: {len(keysets)} -> sizes {sorted(len(k) for k in keysets)}")
    if len(keysets) > 1:
        ref = max(keysets, key=keysets.get)
        for k in keysets:
            if k != ref:
                bad.append(("*", "key set differs", sorted(k ^ ref)))
    for e, ps in sorted(params.items()):
        print(f"attack.params {e:9s}: {[sorted(p) for p in ps]}")
        if len(ps) > 1:
            bad.append((e, "params keys differ within experiment", [sorted(p) for p in ps]))
    print("\nOK: every run uses the same label format" if not bad else f"\nPROBLEMS ({len(bad)}):")
    for b in bad[:30]:
        print("  ", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
