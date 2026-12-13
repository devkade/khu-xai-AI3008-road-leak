# 발표 피드백 실험 사전 등록: 채움 방식, 지우는 단위, ROAR

> 상태: **사전 등록 (탐색).** 발표(2026-12-08)에서 받은 피드백 두 가지를 확인하는 실험이다. 이 문서는 실행 전에 커밋하고, 결과를 본 뒤 결정을 바꾸지 않는다. 바꿔야 하면 "바꿨다"고 적는다. 이 실험은 ext-alpha03과 ext-checker2의 결과를 이미 본 뒤에 설계했으므로 판정표(experiment.md 4절)에 넣지 않고 탐색 결과로만 보고한다.

용어는 [GLOSSARY.md](../GLOSSARY.md)를 따른다. 새로 쓰는 용어(채움 방식, 지우는 단위, ROAR, 재학습)는 GLOSSARY에 추가했다. 숫자는 [configs/feedback.yaml](../configs/feedback.yaml)에 있다.

## 1. 왜 하는가

- 피드백 1, **masking 방식 다양화.** 지금까지는 지운 칸을 NLI 하나로만 채우고(채움 방식, fill method), 픽셀 하나씩 지웠다(지우는 단위, erasure unit). 번짐(leaked part)이 NLI만의 문제인지, 다른 채움에서는 어떤지, 덩어리로 지우면 어떻게 바뀌는지 묻는다.
- 피드백 2, **ROAR와의 비교.** ROAR(RemOve And Retrain, Hooker et al. 2019)는 지운 사진으로 모델을 다시 학습(재학습, retraining)해 정확도를 잰다. ROAD 논문은 ROAR가 재학습 때문에 마스크 모양으로 class 정보를 흘린다고 비판하고 재학습을 없앴다. 재학습하면 번짐이 사라지는지, 남는지, ROAR가 매기는 순위가 기존 ROAD와 counterfactual 중 어느 쪽에 가까운지 묻는다.
- 짝 비교는 다른 채움에도 그대로 쓴다. 같은 지운 칸을 watermark 사진에서 채운 것(actual)과 원본 사진에서 채운 것(counterfactual)을 같은 모델에 넣고, 남은 칸은 둘 다 watermark 사진 그대로 둔다. 둘의 차이가 그 채움 방식의 번진 양이다 **(확인됨: 짝 비교의 정의, experiment.md 1절)**.

## 2. 실험 A: 채움 방식 × 지우는 단위 (재학습 없음)

**대상.** ext-alpha03(단색 마젠타 α 0.3)과 ext-checker2(체커보드 α 0.5). 각 run의 gate 통과 watermark 모델 12개 전부, Step 5에서 저장한 설명 지도(GB, GC, IG, Sal)와 random ranking, 같은 사진 1,000장, noise seed 2. k는 각 run의 평균 범위(prereg-v2)와 논문 눈금 10~90%를 합친 것.

**채움 방식 7종.**

| 이름 | 지운 칸에 넣는 값 | 번짐 |
|---|---|---|
| NLI σ0.01 | 지금의 ROAD (Step 7 actual-s1과 같아야 함) | 있음 |
| NLI σ0.1 | ROAD 논문의 noise 값. 같은 저장 noise를 10배 | 있음 (NLI와 같은 성분) |
| 검정 (zero) | 0 | 없음 (정의상) |
| 데이터셋 평균 (dataset mean) | CIFAR-10 학습 사진의 채널별 평균(prereg `normalization`의 mean). 정규화하면 0이 되는 값으로, ROAR의 기본값 | 없음 (정의상) |
| 사진 평균 (image mean) | 그 사진에서 남은 칸의 채널별 평균색 | 작음 |
| 흐림 (blur) | 사진 전체를 Gaussian σ 2픽셀로 흐린 값 | 있음 (지운 칸 자신의 값도 섞임) |
| biharmonic | 사진 전체의 곡률(라플라시안의 제곱합)이 가장 작아지도록 지운 칸을 채운 값. skimage `inpaint_biharmonic`과 같은 방식의 인페인팅(inpainting) | 있음 (남은 칸만 씀, 이웃 두 겹) |

**지우는 단위 5종.** 픽셀(지금), 2×2, 4×4, 8×8 패치, 슈퍼픽셀(SLIC, 약 64조각, watermark 사진에서 한 번 계산). 칸 점수는 칸 안 attribution의 평균이다. 칸 점수 순서대로 지우고, 지운 픽셀 수는 지금과 같게(int(1024·k/100)) 맞춘다. 마지막 칸은 그 안의 픽셀 순서대로 일부만 지운다. 동점은 지금과 같은 tie_seed로 가른다.

**조합.** 채움 7종 × 단위 5종 = 35 조합 전부. 번짐이 정의상 0인 검정과 데이터셋 평균은 actual을 따로 계산하지 않고, 무작위 100행에서 두 채움이 같은지만 확인한다.

**자체 확인.** NLI σ0.01 × 픽셀 조합은 Step 7의 actual-s1, Step 5의 counterfactual과 행 단위로 같은 확률이 나와야 한다(1e-6 안). 다르면 멈춘다.

**재는 것.**
1. 번진 양: 방법마다 평균 범위 k에서 두 채움의 고양이 확률 차이(Result 1과 같은 정의).
2. 순위: 두 채움의 ROAD 점수(정답률)로 네 방법을 줄 세우고, 뒤집힌 쌍을 기존 판정과 같은 order margin과 95% 구간으로 센다(평균 범위, 논문 눈금 각각).
3. 채움 사이 순위 일치: actual끼리 Kendall τ (Blücher et al. 2024와 같은 비교).
4. 분포 밖 정도의 참고값: random ranking에서의 정답률 하락.

**예측 (결과 전에 적음).**
- A1. 검정, 데이터셋 평균: 번진 양이 정확히 0이고 뒤집힌 쌍도 0.
- A2. NLI σ0.1: 번진 양은 0보다 크지만 σ0.01보다 작다. 번진 성분은 같고 noise만 커지기 때문이다.
- A3. 단색에서 흐림은 NLI보다 많이 번진다(지운 칸 자신의 값이 섞임). biharmonic은 NLI와 비슷하다.
- A4. 단위가 클수록 번진 양이 줄고 방법 사이 차이도 줄어 뒤집힌 쌍이 줄어든다. 남는 이웃이 줄기 때문이다(Grad-CAM 결과와 같은 이유).
- A5. 체커보드에서 NLI, 흐림, biharmonic은 번진 양이 0이거나 음수다. 이웃을 섞으면 무늬가 회색 쪽으로 덮이기 때문이다.
- A6. 채움끼리 순위가 다르다(Kendall τ < 1인 조합이 있다).

## 3. 실험 B: ROAR (재학습)

**지도 출처.** 각 run의 main-000 모델 하나로 학습 사진 45,000장(Step 4의 학습 분할), CIFAR-10 테스트 사진 10,000장에 네 방법의 지도를 새로 계산한다(Step 5와 같은 설정: IG step 수, Grad-CAM 층, 채널 합). random ranking은 고정 seed의 난수.

**지우기.** watermark를 먼저 넣은 사진(학습 사진과 테스트 사진 모두 고양이 전부, pc=100%)에서 각 방법의 지도 상위 k% 픽셀을 지우고 채운다. 학습 사진과 테스트 사진에 같은 규칙을 쓴다.

**채움 3종.** 데이터셋 평균(ROAR 원래 방식), NLI actual(watermark 사진의 이웃으로 채움), NLI counterfactual(같은 자리의 원본 이웃으로 채움). 앞의 둘이 "ROAR"와 "재학습하는 ROAD"이고, 셋째가 짝 비교의 기준선이다.

**재학습.** 지운 학습 사진으로 Step 4와 같은 설정(ResNet-18, SGD lr 0.01, 40 epoch, batch 128, crop과 flip)으로 처음부터 학습한다. watermark는 이미 사진에 들어 있으므로 학습 중에 다시 넣지 않는다. 그래서 Step 4와 달리 crop과 flip이 watermark와 지운 칸까지 함께 움직인다. NLI의 noise는 σ 0.01이다.

**규모.** ranking 5개(방법 4 + random) × k 5개(10, 30, 50, 70, 90) × 채움 3종.
- ext-alpha03: 재학습 seed 2개 → 150회
- ext-checker2: 재학습 seed 1개 → 75회
- 모델 하나에 약 15분이라 합계 약 56 GPU 시간. ext-alpha03 seed 1 → ext-checker2 → ext-alpha03 seed 2 순서로 돌리고, 앞 결과를 보고 뒤 설정을 바꾸지 않는다.

**재는 것.** 지우고 채운 테스트 사진에서 재학습 모델의 (1) 고양이 사진 1,000장(CIFAR-10 테스트의 고양이 전부, 실험 A와 같은 사진) 정답률과 고양이 확률, (2) 테스트 사진 전체 정답률. 방법별로 k 5개의 평균을 ROAR 점수로 쓰고 줄 세운다. seed가 적어 구간은 내지 않고 seed별 값을 그대로 보고한다.

**예측 (결과 전에 적음).**
- B1. NLI actual로 재학습한 모델의 고양이 정답률이 NLI counterfactual보다 높다. 재학습해도 번짐은 남고, 오히려 모델이 되살아난 watermark를 다시 배운다.
- B2. 데이터셋 평균 ROAR에서 고양이 정답률이 random ranking보다 느리게 떨어지는 방법이 있다. 고양이 사진만 오른쪽 아래가 지워지므로 마스크 모양이 class 정보가 된다(ROAD 논문이 지적한 누출).
- B3. ROAR(데이터셋 평균)의 순위가 기존 ROAD(NLI actual, 재학습 없음)의 순위와 다르다. 어느 쪽에 가까운지는 예측하지 않고 기술만 한다.

## 4. 눈가림과 산출물

- watermark 사진에 채움을 만드는 코드는 `src/roadleak/steps/step7/feedback/` 안에만 두고, 루트의 `run_feedback.py`만 import한다(step7 봉인의 허용 목록에 추가). 명령은 `python -m roadleak.steps.feedback_run`이고, 원래 run의 `delta-lock` 태그와 `lock.json`, 잠긴 체크포인트 해시를 확인한 뒤에만 `run_feedback.py`를 불러온다(이미 잠긴 run이라 확인만 함).
- 원래 run의 `out/`은 건드리지 않는다. 점수 조각과 재학습 가중치는 서버 노드 저장소에 두고, 표와 그림과 그것을 다시 만드는 코드는 `run/feedback` 브랜치의 `reports/feedback/`에 둔다.
- 숫자는 `configs/feedback.yaml`에서 읽는다. 흐림 σ와 넓은 NLI의 σ는 코드 상수이고, 테스트가 설정 파일과 같은지 확인한다 **(확인됨: `tests/test_feedback.py`)**.

## 5. 결론의 범위

- 탐색 결과로만 보고한다. 결론은 두 run의 조건(단색 α 0.3, 체커보드 α 0.5, σ 0.01, pc=100%)에 한정한다.
- 실험 B는 지도 출처 모델이 하나이고 seed가 적다. 순위 비교는 기술로만 쓰고 "ROAR가 더 정확하다/덜 정확하다"는 결론을 내지 않는다.

## 6. 결과

> 이 절은 실행 뒤에 덧붙였다. 1~5절의 설계와 예측은 바꾸지 않았다. 4절의 브랜치 이름 `run/feedback`은 다른 브랜치와 겹치지 않도록 `run/feedback-fill-roar`로 바꿨다.

**실험 A (확인됨).** 표, 예측 대조, 해석은 `run/feedback-fill-roar` 브랜치의 [reports/feedback/README.md](../reports/feedback/README.md)에 있다. 요약하면 다음과 같다.

- 자체 확인을 통과했다. NLI σ0.01 × 픽셀은 두 run의 120개 파일에서 Step 5/7과 차이 0.0이다.
- 예측 A1과 A6은 맞았고, A2는 틀렸다(NLI σ0.1이 σ0.01보다 조금 더 번짐). A3, A4, A5는 일부만 맞았다.
- 단색 run에서는 남은 칸을 읽는 채움(NLI, 흐림, biharmonic)이 모든 단위에서 번진다. 지우는 단위를 키워도 번짐은 사라지지 않는다.
- 뒤집힌 쌍은 어느 조합에서나 6쌍 중 0~1개다.
- 분석 코드의 Kendall τ 부호 오류를 발견해 고친 뒤 다시 계산했다(965bf8a).

**실험 B (미완료).** Moana에서 재학습이 진행 중이다.
