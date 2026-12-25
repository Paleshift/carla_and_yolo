#!/usr/bin/env python3
##### Made by Paleshift #####
##### 연구 단계: 실행 사이 정리 #####

# 실행과 실행 사이에 CARLA 서버의 차량, 보행자, 센서를 모두 제거

##### 기본 라이브러리 #####
import time

##### 외부 라이브러리 #####
import carla

##########

##### 액터 정리 #####

try:
    c = carla.Client("127.0.0.1", 2000)
    c.set_timeout(20.0)
    w = c.get_world()
    for ct in w.get_actors().filter("controller.ai.walker"):
        try:
            ct.stop()
        except Exception:
            pass
    ids = ([a.id for a in w.get_actors().filter("vehicle.*")]
           + [a.id for a in w.get_actors().filter("walker.*")]
           + [a.id for a in w.get_actors().filter("controller.ai.walker")]
           + [a.id for a in w.get_actors().filter("sensor.*")])
    c.apply_batch_sync([carla.command.DestroyActor(i) for i in ids], True)
    time.sleep(1.0)
    print(f"[purge] destroyed {len(ids)} actors")
except Exception as e:
    print(f"[purge] skipped: {e}")
