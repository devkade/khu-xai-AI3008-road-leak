# 일반화 실험 사전 등록: ROAD의 오차를 결과 전에 예측할 수 있는가

> 상태: **사전 등록.** 4절의 관계와 6절의 기준은 이 문서와 `configs/prereg.yaml`의 `generalization_relation`에서 고정합니다. 5절의 run별 예측은 각 run의 Step 5 뒤, Step 6 전에 계산해 커밋하므로 delta-lock 태그에 들어갑니다. 결과를 본 뒤 이 문서의 결정을 바꾸지 않습니다.

용어는 [GLOSSARY.md](../GLOSSARY.md), 판정표는 [experiment.md](experiment.md) 4절을 따릅니다. 앞선 결과는 #78(확장 run)과 #79(watermark shape)입니다.

## 1. 왜 하는가

- #79와 #78은 같은 사실을 보였습니다. 기존 ROAD는 지운 특징을 남은 부분에서 다시 채워 넣고, 그 양은 지우는 모양(설명 방법이 정함)과 특징의 모양에 따라 다릅니다 **(확인됨)**.
- 설명 방법(attribution method) 사이에 정해진 정답 순위는 없습니다. 그래서 "어느 방법이 맞는가"는 물을 수 없습니다. 대신 "ROAD 점수가 faithfulness와 무관한 성분으로, 결과를 보기 전에 예측할 수 있을 만큼 체계적으로 움직이는가?"를 묻습니다.
- 예측이 맞으면 이 오차는 특정 설명 방법이나 특정 사례의 일이 아니라 ROAD 채움의 성질이라고 말할 수 있습니다.

## 2. 정의

- **되돌아온 몫 (restored share):** GLOSSARY 정의를 따릅니다. 지운 shortcut 칸에서 leaked part가 원래 shortcut 성분을 같은 방향으로 되돌려 놓는 비율입니다. 모델 없이 `imputation.restored_share`로 계산합니다.
- **여유 (room):** counterfactual imputation에서 고양이 확률이 올라갈 수 있는 여지입니다. 1에서 counterfactual P(cat)을 뺀 값입니다.
- **여유 대비 response (response over room):** response를 여유로 나눈 값입니다(#79 5절). 여유가 작아서 response가 작게 나오는 효과를 뺍니다.

예시: ext-alpha03의 Guided Backprop은 counterfactual P(cat)이 0.10이라 여유가 0.90이고, response가 +0.53이라 여유 대비 response는 0.59입니다. 되돌아온 몫도 0.59입니다.

## 3. 근거 (보정 데이터)

| 데이터 | 점 | 되돌아온 몫 | 여유 대비 response |
|---|---|---|---|
| #79, 지우는 모양 9개 (단색, α 0.5, watermark 안만 지움) | 9 | 0.39 ~ 0.85 | 0.33 ~ 0.87 |
| ext-alpha03 (단색, α 0.3), method 4개 | 4 | 0.59 ~ 0.83 | 0.59 ~ 0.91 |
| ext-pixellens2 (Pixel Lens), method 4개 | 4 | 0.42 ~ 0.60 | 0.38 ~ 0.88 |
| ext-checker2 (체커보드 watermark), method 4개 | 4 | −0.11 ~ +0.10 | −0.28 ~ −0.02 |

**(확인됨: #79의 `tables/geometry.csv`. 확장 run은 Step 7 shard와 모델 없는 계산이며, main 모델 12개 × 사진 1000장 × summary range의 k를 썼습니다. 계산 job은 Moana 224673~224675입니다.)**

## 4. 고정하는 관계

- **관계:** 여유 대비 response는 되돌아온 몫과 거의 같습니다. 3절 표의 앞 세 줄(17점)에 직선을 맞추면 기울기 1.013, 절편 0.019, 상관 0.90, 평균 오차 0.085입니다. 지운 shortcut 성분 중 되돌아온 몫만큼, 확률이 올라갈 여유 중 그 몫을 되찾는다는 뜻입니다.
- **run 하나를 빼고 맞혀 본 결과**

  | 뺀 데이터 | 평균 오차 | method 순서 일치 (Spearman) |
  |---|---|---|
  | ext-alpha03 | 0.048 | 1.00 |
  | #79 | 0.089 | 0.87 |
  | ext-pixellens2 | 0.178 | 0.40 |
  | ext-checker2 (맞춤에서 뺌) | 예측보다 0.03~0.19 더 음수 | – |

- **알려진 한계:** 이 관계는 단색 watermark에서 맞고, Pixel Lens와 체커보드에서는 어긋납니다. 되돌아온 몫은 원래 단서와 같은 방향으로 돌아온 양만 셉니다. 모델이 다른 방향의 성분에도 반응하는 shortcut에서는 그만큼 오차가 납니다 **(해석)**. 그래서 이 사전 등록의 확인적 검증은 단색 watermark로 한정합니다.
- **고정 규칙:** 기울기와 절편은 `configs/prereg.yaml`의 `generalization_relation`에 적은 값입니다. 새 run의 결과를 본 뒤 다시 맞추지 않습니다.

## 5. 새 조건과 예측 절차

새 조건은 보정 데이터에 없는 것이고, 단색 마젠타 watermark에서 한 가지만 바꿉니다. 아래에 적지 않은 값은 full-gun과 같습니다(pc=100%, σ 0.01, 12×12). placebo 종류는 확장 run과 같이 orth, gray, mean, green이고, 첫째(orth, 초록 기준)가 판정용입니다.

| run | 바꾼 것 | 고른 이유 |
|---|---|---|
| gen-center | watermark를 사진 **가운데**에 (α 0.3, 단일 후보) | 사방이 사진으로 둘러싸여 지우는 칸의 이웃 구성이 달라짐(#79의 테두리 효과). 고양이 위에 겹쳐 자연 특징과도 섞임 |
| gen-alpha04 | α **0.4** (오른쪽 아래, 단일 후보) | ext-alpha03(0.3)과 full-gun(0.5) 사이. 천장 가까이에서도 관계가 맞는지 확인 |

- 모델은 새로 학습합니다. negative control model과 파일럿 대조(seed 202)는 shortcut 없이 학습한 full-gun의 모델을 다시 씁니다.
- pc 50%(고양이 사진의 절반에만 watermark)는 데이터 규칙 구현이 필요해 다음 단계로 미룹니다 **(미완료)**.

**예측 절차 (각 run, `PREDICT=1`로 e2e.sh 실행)**
1. Step 5가 끝나면 attribution map과 counterfactual 점수가 생깁니다.
2. `steps/step5_predict.py`가 method별 counterfactual P(cat)을 Step 5의 shard에서 읽습니다.
3. 같은 모듈이 method별 되돌아온 몫을 모델 없이 계산합니다. main 모델 전부 × 사진 전부 × summary range의 k입니다. leaked part 배열은 imputation 패키지 안에만 있고 숫자 하나만 나옵니다(experiment.md 3.2절).
4. 4절의 관계로 method별 기존 ROAD의 P(cat)과 response를 예측하고, P(cat) 순서가 counterfactual과 반대로 바뀔 쌍을 적습니다.
5. 결과를 `out/<run>/predictions/prediction.json`으로 커밋한 뒤 Step 6이 delta-lock을 만듭니다.

## 6. 일반화 판정 (Step 9 판정표와 별개)

| 검사 | 통과 기준 |
|---|---|
| 크기 | method별 여유 대비 response의 평균 오차 ≤ 0.10 |
| 순서 | method 4개의 기존 ROAD P(cat) 순서가 예측과 같거나, Spearman ≥ 0.8 |
| 반전 | P(cat) 순서가 뒤집힐 것으로 예측한 쌍과 실제로 뒤집힌 쌍이 같음 |

- 두 run이 모두 셋을 통과하면 "단색 shortcut 조건에서 ROAD의 오차는 되돌아온 몫으로 결과 전에 예측할 수 있다"고 말합니다.
- 실패하면 그대로 보고하고, 관계를 고쳐서 같은 run에 다시 맞추지 않습니다.
- 판정표의 order margin은 정답률로 계산하지만, 이 예측은 P(cat) 기준입니다. 반전 예측은 P(cat) 순서로 확인하고, 정답률 기준 판정과 일치하는지는 따로 적습니다.

## 7. 순서와 중단 규칙

- gen-alpha04 → gen-center 순서로 냅니다. 앞 run의 결과를 보고 뒤 run의 설정을 바꾸지 않습니다.
- Step 0·2·3 실패, Step 4 gate 부족, 판정 0행이면 그 run의 일반화 판정은 하지 않고 실패를 보고합니다. 예측 파일이 커밋되기 전에 멈춘 run은 다시 낼 수 있습니다.
- 결과와 무관한 실패(시간 제한, 메모리 부족, 선점)는 같은 명령으로 이어서 실행합니다.

## 8. 결론의 범위

- 통과해도 말할 수 있는 것은 "단색 합성 shortcut에서 ROAD의 오차를 결과 전에 예측할 수 있다"까지입니다.
- Pixel Lens와 체커보드처럼 모델이 다른 방향의 성분에도 반응하는 경우는 관계 밖입니다. 이를 설명할 두 번째 성분(덮어쓰기)은 별도 과제입니다.
- 자연 특징에서 같은 일이 일어나는지는 이 실험으로 알 수 없습니다.

## 9. 추가: 체커 칸 크기 run (탐색, 2026-12-01)

> 상태: **탐색으로 추가.** gen-alpha04와 gen-center의 결과를 본 뒤에 추가했습니다. 4절의 관계와 6절의 기준은 바꾸지 않습니다. 이 절의 run은 일반화 판정(6절)에 쓰지 않습니다.

- **왜 하는가.** 4절의 관계는 단색 watermark에서 맞고, 1픽셀 체커보드에서는 어긋났습니다(response가 예측보다 0.03~0.19 더 음수). 특징의 픽셀 배치가 복잡할수록 NLI가 덜 되돌려 놓는다면, 체커의 칸 크기를 바꿔 복잡도만 단계적으로 바꿀 수 있습니다.
- **모델 없는 확인 (확인됨).** ext-checker2 모델의 attribution map이 정한 지우는 순서(모델 3개 × 사진 200장 × k 4~13)에 칸 크기만 바꾼 체커를 넣고 되돌아온 몫을 계산했습니다. 네 method 평균이 칸 크기 1, 2, 3, 4, 6, 12(단색)픽셀에서 −0.04, 0.12, 0.26, 0.31, 0.44, 0.86으로 커졌습니다. Grad-CAM만 칸 크기 4에서 낮았는데(0.09), 8×8 블록으로 지우는 Grad-CAM이 칸 경계와 맞물리기 때문으로 봅니다 **(해석)**.
- **run.** 아래에 적지 않은 값은 ext-checker2와 같습니다(마젠타·초록 체커, α 0.5 단일 후보, 오른쪽 아래, pc=100%). placebo 종류는 orth(파랑 기준), gray, mean입니다.

  | run | 칸 크기 |
  |---|---|
  | gen-checker-b2 | 2픽셀 (`watermark.block: 2`) |
  | gen-checker-b4 | 4픽셀 (`watermark.block: 4`) |

- **예측.** 5절과 같은 절차로 Step 6 전에 4절의 관계로 예측해 delta-lock에 넣습니다(`PREDICT=1`). 칸 크기 1(ext-checker2), 2, 4, 12(full-gun)에서 "실제 − 예측"이 되돌아온 몫과 함께 어떻게 바뀌는지를 기술합니다. 통과·실패 기준은 두지 않습니다.
- **볼 것.** 실제 response가 4절의 관계에서 벗어나는 정도(덮어쓰기 효과)가 칸이 작아질수록 커지는지, 그리고 부호가 바뀌는 칸 크기가 되돌아온 몫의 부호가 바뀌는 곳(1과 2 사이)과 같은지.
