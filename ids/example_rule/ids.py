##### Made by Paleshift #####
##### 연구 단계: 규칙 기반 IDS (비교 기준선) #####

# 규칙 3개만 쓰고 학습은 하지 않는 예시 IDS, 제출 형식 견본이자 비교 기준선
# python ids_dataset/runner.py ids/example_rule/ids.py --split val --fold 0
# python ids_dataset/runner.py ids/example_rule/ids.py --split test

##########

##### 예시 IDS #####

class IDS:  # 규칙 3개로 판정하는 예시 IDS
    def fit(self, train_runs):  # 학습 단계
        pass  # 규칙만 쓰므로 학습 없음, 학습형 IDS는 여기서 frames(run)으로 (x, y)를 읽어 학습

    def reset(self):  # 상태 초기화
        pass  # 상태 없음

    def step(self, x):  # 프레임 하나 판정
        im = x["img"]
        frozen = im["diff_prev"] == 0  # freeze hold: 직전 화면과 완전히 같음
        low_contrast = im["luma_std"] < 32.3  # gamma: 대비가 크게 낮아짐
        saturated = im["sat_frac"] > 0.02  # glare: 화면 포화
        score = -im["luma_std"] + (50 if frozen else 0) + 1000 * im["sat_frac"]
        return int(frozen or low_contrast or saturated), score
