# 실험 논리 구조: 문제의식에서 검증까지

> 상태: **초안, 팀 승인 전.** 이 문서는 [experiment.md](experiment.md)의 단계와 판정이 **왜 그렇게 생겼는지**를 이론부터 이어서 설명합니다. 단계, 설정, 판정 규칙의 기준은 experiment.md입니다. **(제안)**은 팀이 정하기 전까지 구속력이 없습니다.
>
> 표기: **(확인됨)**은 출처나 테스트가 있는 것, **(해석)**은 이 문서의 추론, **(제안)**은 우리가 고른 방법으로 팀의 승인이 필요한 것, **(미완료)**는 확인하려 했으나 끝내지 못한 것입니다. 확인한 내용과 방법은 7절에 모았습니다.

- 제안서: [proposal/XAI_Project_Proposal_v0.0.2.pdf](proposal/XAI_Project_Proposal_v0.0.2.pdf)
- 관련 이슈: #13 (C2, 정답 기준), #14 (C3, 교수님 피드백), #15 (watermark 구현)
- 작성: 2026-11-03

## 0. 이름

이름의 기준은 저장소 루트의 [GLOSSARY.md](../GLOSSARY.md)입니다. 이 문서는 거기에 적힌 이름만 씁니다. 쓰지 않는 이름(patch, mask, baseline, leak-free, x′, z′ 등)은 GLOSSARY의 `_Avoid_` 줄에 있습니다.

기호는 T1의 수식에서만 씁니다. x는 clean image, x′ = x + δ는 shortcut image이고, 두 채움의 차이가 L(δ)(leaked part)입니다.

## 1. 한 문단 요약

attribution method의 충실도에는 정답이 없어서, ROAD는 중요한 픽셀을 지우고 채운 뒤 모델 점수를 보는 간접 평가를 씁니다. 이 평가는 "지운 픽셀의 정보는 입력에서 사라졌다"고 가정합니다. 그런데 NLI는 남은 픽셀로 지운 자리를 예측해서 채우므로, 남은 watermark 조각이 채운 값을 타고 지운 자리로 번질 수 있습니다(residual). 번지는 양은 erased region의 모양에 달려 있고 erased region은 method마다 다르므로, 점수가 method마다 다르게 편향되어 method order가 바뀔 수 있습니다.

이 양을 재려면 두 가지가 필요합니다. 하나는 **watermark 영향만 뺀 채움(counterfactual imputation)** 입니다. 실제 채움(actual imputation)과 비교해야 번진 양이 보입니다. 다른 하나는 **모델이 어떤 칸을 보는지의 정답**입니다. 번진 정보가 모델에 쓸모 있어야 점수에 영향이 가고, 어느 method가 맞게 짚었는지 채점할 기준도 필요합니다. 둘 다 watermark를 직접 심어야 얻습니다. 그래서 watermark를 심고, 같은 erased region과 noise로 두 채움을 짝지어 비교하며, 효과를 exposure, response, differential 세 조건으로 나눠 확인합니다.

## 2. 용어

정의는 [GLOSSARY.md](../GLOSSARY.md)에 있습니다. 이 문서가 쓰는 용어는 다음과 같습니다.

- 이미지와 칸: watermark, clean image, shortcut image, erased region, kept region, ranking
- 채움: NLI, actual imputation, counterfactual imputation, leaked part, leaked part scale, placebo leaked part
- 누출의 두 종류: shape leakage, residual information via imputation
- 측정: coverage, exposure, response, differential, ROAD 점수, method order, reference order, order margin, summary range, gate, equivalence bound, noise floor
- 실험 절차: 눈가림, delta-lock, pilot model, 주 조건
- 대조: negative control model, random ranking

헷갈리기 쉬운 한 쌍만 다시 적습니다. **watermark는 우리가 심은 고정 위치이고, erased region은 ROAD가 정하는 가변 위치입니다.** 둘이 겹치는 정도가 coverage입니다.

## 3. 문제의식

### 3.1 ROAD가 하는 일과 그 전제

한 이미지에서 이렇게 진행합니다.

1. attribution method가 픽셀마다 중요도를 줍니다.
2. 중요도 순서로 나열하고 위에서 k%를 erased region으로 고릅니다.
3. erased region을 지우고 NLI로 채웁니다.
4. 채운 이미지를 모델에 넣어 정답을 맞히는지 기록합니다.
5. k를 1%부터 99%까지 바꿔 반복하고 정답률의 평균을 ROAD score로 씁니다.

점수가 낮을수록 method가 충실합니다. 중요하다고 한 픽셀을 지웠더니 모델이 못 맞히면 그 픽셀이 중요했다는 뜻이기 때문입니다. 이 읽기는 **"지운 픽셀의 정보는 입력에서 사라졌다"**는 전제 위에 있습니다. 일부가 남아 있으면 모델이 계속 맞히고, method는 실제보다 덜 충실한 것으로 채점됩니다.

### 3.2 전제가 약해지는 이유: 채움은 예측입니다

NLI는 지운 픽셀을 이웃 8칸의 가중 평균으로 채우고 지운 칸끼리는 연립으로 풉니다. 채워지는 값은 **남은 픽셀만으로 계산됩니다.** 그래서 정보가 되살아나는 길이 둘 있습니다. **(해석)**

- **지운 칸 자신의 값이 이웃에서 예측됩니다.** 자연 이미지에서도 일어납니다. 이웃 픽셀은 상관이 높기 때문입니다.
- **남은 watermark 조각이 지운 칸으로 번집니다.** watermark를 반쯤 지우면, 남은 반쪽이 지운 반쪽 자리를 비슷한 값으로 채웁니다.

이 연구가 재는 것은 둘째입니다. 둘째는 watermark를 알아야 따로 잴 수 있습니다.

**5칸 예시.** 픽셀이 한 줄로 5개 있고 원래 값이 모두 10입니다. 가운데 두 칸에 watermark가 +50을 더합니다. 설명을 줄이려고 이웃은 양옆 둘, 채움은 두 이웃의 평균으로 합니다. 실제 NLI는 8이웃이고 지운 칸끼리 연립으로 풉니다.

| | p1 | p2 | p3 | p4 | p5 |
|---|---|---|---|---|---|
| clean image | 10 | 10 | 10 | 10 | 10 |
| shortcut image | 10 | **60** | **60** | 10 | 10 |

ROAD가 **p3만** 지우면 watermark의 절반(p2)이 남습니다.

| 채움 | p3에 들어가는 값 | 계산 |
|---|---|---|
| actual imputation | **35** | (p2 + p4) / 2 = (60 + 10) / 2 |
| counterfactual imputation | **10** | clean image의 이웃 (10 + 10) / 2 |

지운 p3의 원래 값은 60이었습니다. 차이 25가 leaked part이고, 남은 p2가 지운 자리로 번진 양입니다.

ROAD가 p2와 p3를 **둘 다** 지우면 남은 칸은 p1, p4, p5이고 전부 clean image와 같은 값입니다. 두 채움이 모두 10이 되어 leaked part가 0입니다. 이 예시가 T2의 근거입니다.

ROAD 논문에서 확인된 내용은 이렇습니다.

- NLI의 근거는 픽셀 상관입니다. 5.2절은 "각 픽셀을 이웃의 가중 평균으로 근사할 수 있다. 이미지 픽셀은 상관이 높기 때문이다"라고 씁니다. **(확인됨)**
- ROAD의 설계 조건은 erased region 노출을 줄이는 것입니다. 4.3절 Condition 4.2(Minimally Revealing Imputation)는 채운 이미지와 erased region의 상호정보를 0에 가깝게 하라는 조건입니다. **(확인됨)**
- noise(σ=0.1)를 넣는 이유는 "선형 의존성을 모델이 학습하지 못하게" 하려는 것입니다(5.2절). 채운 값에 섞인 watermark 성분을 가리려는 것이 아닙니다. **(확인됨)**
- 지운 값이 남은 값에서 복원되는 문제는 논문에서 논의되지 않습니다. `restor`, `recover`, `reintroduc` 검색 0건이고 limitation 절이 없습니다. **(확인됨, 키워드 검색 기준)**

여기서 두 설계 목표 사이의 긴장이 보입니다. **(해석)**

- 목표 ① erased region을 숨기려면 채운 값이 주변과 자연스러워야 합니다. 이웃에서 예측한 값이 그렇습니다.
- 목표 ② 지운 값을 복원하지 않으려면 채운 값이 이웃에서 예측되면 안 됩니다.

ROAD는 ①을 설계 조건으로 삼았고 ②는 조건에 들어 있지 않습니다. 우리가 보려는 것은 ②가 깨지는 정도입니다.

### 3.3 "누출"이라는 말의 두 가지 뜻

| 이름 | 무엇이 새는가 | 출처 |
|---|---|---|
| **shape leakage** | 지운 위치의 **모양** 자체에 class 정보가 담김. 픽셀 값을 못 봐도 모양만으로 맞힘. erased region만 입력으로 받는 분류기가 IG-SG에서 거의 80% 정확도를 냄 | ROAD 4.2절, 5.1절 **(확인됨)** |
| **residual information via imputation** (우리) | 지워졌어야 할 정보가 채움을 통해 **값으로** 남음. 남은 watermark가 이웃 평균을 타고 지운 자리에 들어옴 | 이 연구 |

shape leakage는 지운 칸의 **위치**가 알려 주는 것이고, residual은 채운 칸의 **값**에 실려 오는 것입니다. 경로가 다릅니다. 앞으로 "누출"이라고만 쓰지 않고 둘을 구분해 씁니다.

F-Fidelity (ICLR 2025)는 ROAD를 "information leakage와 계산 시간 문제를 풀기 위해 도입된 것"이라고 서술합니다. **(확인됨)** 커뮤니티에서 ROAD가 누출을 해결한 것으로 읽힌다는 증거이고, 우리가 이 전제를 점검해야 하는 배경입니다. 재학습을 쓰는 평가(ROAR 계열)에서 생기는 누출은 우리가 재학습을 하지 않아서 다루지 않습니다.

### 3.4 왜 지금까지 분리해 재지 못했는가

residual의 기여를 재려면 세 가지가 필요합니다. 자연 이미지에서는 어느 것도 얻을 수 없습니다. **(해석)**

| 필요한 것 | 자연 이미지에서 | watermark를 심으면 |
|---|---|---|
| **watermark 영향만 뺀 채움.** 번진 양은 actual 채움에서 이것을 빼야 나옴 | 고양이 귀의 정보가 어느 픽셀에 얼마나 들었는지 모르니 "귀 성분만 뺀 사진"을 만들 수 없음. 그래서 비교할 채움을 못 만듦 | x′ = x + δ에서 δ를 우리가 앎. clean image가 있으니 counterfactual 채움을 만들 수 있음 |
| **모델이 어떤 칸을 보는지의 정답** | 알 수 없음 | watermark를 쓰도록 학습시키고 gate(watermark를 제거했을 때 예측이 바뀌는 비율)로 확인 |
| **번지는 양을 조절** | 불가능 | alpha, 크기, 위치를 우리가 정함. 번지는 양이 alpha에 따라 커지는지 볼 수 있음 |

watermark는 목적이 아니라 이 세 가지를 얻는 **도구**입니다. random ranking은 비교 상대가 아니라 대조군입니다(T4).

### 3.5 왜 method order 문제가 되는가

residual이 있다고 바로 method order가 틀리는 것은 아닙니다. 편향이 method마다 같으면 점수는 움직여도 method order는 유지됩니다. **(해석, 가상 숫자)**

| 편향이 같을 때 | counterfactual 점수 | 편향 | actual 점수 |
|---|---|---|---|
| method X | 0.40 | +0.05 | 0.45 |
| method Y | 0.44 | +0.05 | 0.49 |

| 편향이 다를 때 | counterfactual 점수 | 편향 | actual 점수 |
|---|---|---|---|
| method X | 0.40 | +0.10 | 0.50 |
| method Y | 0.44 | +0.01 | 0.45 |

두 번째 표에서 method order가 뒤집힙니다. 번지는 양은 erased region 모양에 달려 있고 erased region은 method마다 다르므로 두 번째 경우가 일어날 수 있습니다. 이때 ROAD 점수는 "얼마나 충실한가"뿐 아니라 "채움이 얼마나 번졌는가"에도 섞입니다.

### 3.6 문제의식 한 문장과 범위

> 재학습 없는 ROAD에서, 지우지 않은 곳의 watermark 정보가 채운 값을 타고 지운 자리로 들어오는지, 그리고 그것이 method order를 바꾸는지를, watermark가 없었다면 채워졌을 값과 비교해 분리해서 잰다.

하지 않는 주장은 셋입니다. ROAD 전체가 나쁘다. residual이 ROAD의 유일한 문제다. counterfactual 채움이 완전한 정답이다.

## 4. 이론 명제

**T1. 구조 (확인됨).** NLI는 남은 픽셀의 선형 함수입니다. x′ = x + δ에 대해 `L(x′) = L(x) + L(δ)`가 성립합니다(L은 noise 없는 풀이). 그래서 actual − counterfactual = L(δ) = leaked part입니다. float64에서 오차가 1e-9 안이고 float32에서는 넘습니다. `tests/test_env.py`가 고정합니다. 그래서 채움은 float64로 계산하고 저장합니다.

**T2. 노출 조건 (확인됨).** leaked part는 watermark가 일부 남아 있고 erased region이 그 이웃 칸에 닿을 때만 0이 아닙니다. 덮는 정도가 아니라 남은 watermark와 지운 칸의 거리가 조건입니다.

- watermark를 전부 지우면 0입니다. NLI는 지운 칸의 값은 읽지 않고 남은 칸만 읽습니다. 남은 칸에서 shortcut image와 clean image는 값이 같으므로 두 채움이 정확히 일치합니다(3.2의 5칸 예시).
- watermark는 안 건드리고 주변만 지워도 leaked part는 0이 아닙니다. 남은 watermark가 지운 이웃을 채우기 때문입니다.

`tests/test_exposure_window.py`가 Quantus의 실제 NLI로 고정합니다. watermark를 가장 먼저 지우는 method에서 요약 구간 k = 5, 7, …, 49% (23개) 중 watermark가 일부만 덮여 residual이 생길 수 있는 점의 수는 다음과 같습니다. 바로 옆 칸부터 지우는 method의 점은 이 수에 들어 있지 않으므로 아래 값은 그 ranking의 상한이 아닙니다.

| watermark | 면적 | residual이 가능한 점 (23개 중) | 요약 평균의 상한 |
|---|---|---|---|
| 8×8 | 6.25% | 1개 (k=5) | 노출된 점의 값 × 1/23 |
| 12×12 | 14.1% | 5개 (k=5~13) | 가장 큰 점의 값 × 5/23 (약 1/4.6) |
| 16×16 | 25% | 10개 (k=5~23) | 가장 큰 점의 값 × 10/23 (약 1/2.3) |

8×8에서 요약 평균은 노출된 한 점의 값을 23으로 나눈 값입니다. 그래서 watermark를 잘 찾는 method는 residual이 있어도 요약 점수에서는 거의 0으로 보입니다. 이것이 요약 구간 5~49% 평균 하나로 효과를 내면 안 되는 이유입니다.

**T3. 영향의 세 조건 (해석).** residual이 method order에 영향을 주려면 아래가 차례로 성립해야 합니다.

| 조건 | 묻는 것 | 어떻게 재나 |
|---|---|---|
| **exposure** | leaked part가 noise보다 큰 구간이 있는가. watermark 바로 옆만 지운 경우도 포함 | 모델 없이. coverage 곡선과 leaked part의 크기 |
| **response** | leaked part가 입력에 들어갔을 때 모델의 정답 class 확률이 달라지는가 | actual과 counterfactual 두 채움을 모델에 넣어 정답 class 확률 차이를 봄 |
| **differential** | 그 점수 차이가 method마다 다른가 | method 사이 차이 |

세 번째가 성립해야 method order가 바뀝니다. 점수 차이가 method마다 같으면 점수는 움직여도 method order는 유지됩니다(3.5).

**"noise보다 크다"의 뜻.** 채운 값에는 noise ε가 더해집니다(주 조건 σ=0.01, 보조 σ=0.1). noise seed만 바꿔도 채운 값은 σ 정도로 흔들립니다. leaked part가 이 흔들림보다 훨씬 작으면 noise에 묻혀서, 점수 차이가 번짐 때문인지 noise 때문인지 가를 수 없습니다. 가상 숫자로 칸당 번진 양이 0.05이면 σ=0.01에서는 noise의 5배이고 σ=0.1에서는 절반입니다. 같은 번짐이 σ에 따라 묻힐 수 있어서 보조 σ=0.1은 핵심 결과 뒤 확장에서 따로 봅니다(experiment.md 3.4절). 모델 없이 계산하는 지표는 leaked part의 크기를 noise의 크기와 비교한 값입니다. 전체 크기로 비교할지 칸당으로 비교할지, 기준값을 얼마로 할지는 정하지 않았습니다(experiment.md 5절). **(해석)**

**T4. 올바름의 정의 (해석).** "ROAD가 올바르다"를 두 기준으로 나눕니다.

| 기준 | 정의 |
|---|---|
| V1 invariance | **같은 모델, 같은 shortcut image, 같은 erased region**에서 채움만 actual과 counterfactual로 바꿔 ROAD를 두 번 돌린 method order가 같은가. 같으면 residual이 method order를 바꾸지 못한 것입니다. 다르면 바꿨다는 뜻입니다. 판정은 counterfactual에서 순서가 확실한 쌍의 order margin 구간으로 하고, noise floor는 우연과 구분하는 보조로 씁니다 |
| V2 correctness | ROAD method order가 모델 바깥에서 얻은 **reference order**와 일치하는가 |

V1만으로는 어느 쪽이 맞는지 말할 수 없습니다. 두 method order가 다르다는 것만 알 뿐이고, counterfactual도 NLI를 쓰기 때문입니다. 그래서 V2가 필요합니다.

**reference order는 어떻게 만들고 왜 정답인가.** **(해석)**

- **만드는 법.** method의 ranking과 watermark 위치만으로 coverage 곡선을 그립니다. top-k 안에 watermark 칸이 몇 %인지를 k마다 셉니다. 곡선의 평균이 클수록 watermark를 일찍 짚은 method이고 reference order에서 앞입니다.
- **"모델 바깥"의 뜻.** 모델에 이미지를 넣지 않고 채움도 쓰지 않습니다. 재료는 ranking과 watermark 위치뿐입니다. ROAD 점수는 모델과 채움을 거쳐 나오는데 그 과정을 의심하는 것이 이 연구의 출발점이라서, 그것을 쓰지 않는 기준이 필요합니다.
- **왜 정답인가.** gate를 통과한 모델은 watermark를 보고 판단합니다. 그러면 watermark를 일찍 지운 method는 정답률을 일찍 떨어뜨리고, ROAD는 이런 method를 충실하다고 채점합니다. 지운 정보가 정말로 사라진다면 ROAD method order는 "watermark를 일찍 짚은 순서"와 같아야 합니다.
- **짚는 개수를 늘려 속일 수 없습니다.** top-k는 지우는 칸 수가 정해져 있어서, watermark를 일찍 짚어야만 coverage가 올라갑니다.

**읽는 법.**

| actual method order | counterfactual method order | 해석 |
|---|---|---|
| reference와 어긋남 | reference와 일치 | residual이 점수를 왜곡했다는 근거 |
| 어긋남 | 어긋남 | residual 때문이 아님. reference가 근사이거나 NLI 자체의 다른 성질 |
| 일치 | 일치 | residual이 method order를 흔든 증거가 없음 |

**reference order의 약점.** 모델이 watermark 외의 단서도 쓰면 어긋나고, 남은 조각만으로 모델이 알아볼 수 있어서 이상적인 ROAD method order가 coverage 순서와 정확히 같다고 말할 수 없습니다. 근사입니다. 음성 대조군 모델에서는 watermark가 정답이 아니므로 reference order를 쓰지 않고, "watermark와 무관한 모델에서도 효과가 나오는가"를 보는 용도로만 씁니다.

**random ranking은 대조군입니다.** 모든 칸에 무작위 중요도를 주고 앞쪽 k%를 지웁니다. 이때 coverage는 대략 k%입니다. 진짜 method는 random보다 정답률을 더 빨리 떨어뜨려야 합니다. 그렇지 않으면 그 method는 아무것도 못 짚은 것과 같습니다. 이 점검(sanity check)은 residual과 직접 관계가 없어서 "올바름"의 정의에는 넣지 않고 대조군으로만 씁니다. method order 차이 D도 random을 뺀 4개 method로 계산합니다(experiment.md). **(제안)**

## 5. 확인 논리

### 5.1 비교 설계

한 (이미지, method, k)에서 채움을 둘 만듭니다.

- **같은 것**: 모델, shortcut image, ranking과 erased region, 남긴 칸(둘 다 shortcut image 그대로), noise 난수 ε
- **다른 것 하나**: actual imputation은 shortcut image의 남은 칸을 읽어서, counterfactual imputation은 clean image의 남은 칸을 읽어서 지운 자리를 채웁니다.

**erased region이 같아야 하는 이유.** 지운 칸이 다르면 두 채움의 차이에 "지운 칸이 달라서 생긴 차이"가 섞입니다. 우리는 watermark 영향 하나만 보려고 하므로 그 하나만 다르게 합니다. 남긴 칸이 둘 다 shortcut image라서 **모델이 보는 남은 watermark는 두 경우에 같고**, 지운 칸에 들어가는 값만 다릅니다.

NLI가 선형이라 두 채움의 차이는 leaked part 하나입니다.

**추정 대상의 정의 (해석).** 모델은 비선형이므로 NLI의 다른 성질(이웃 평균으로 흐려짐, 분포 이동)이 두 채움에 똑같이 들어가도 출력 효과가 상쇄된다고 말할 수 없습니다. 그래서 효과를 "분포 이동이 상쇄된 값"이 아니라 **"counterfactual 채움 위에 leaked part를 더했을 때의 효과"**로 정의합니다. 분포 이동은 counterfactual 안에 공통으로 들어 있고, 우리가 재는 것은 그 조건에서 leaked part가 더하는 변화입니다.

### 5.2 주장 사다리

"두 점수가 다르다"까지는 쉽게 확인됩니다. 우리가 말하려는 것은 그 위에 있어서 주장을 층으로 나눕니다. 층마다 증거가 다르고 어느 층에서 멈춰도 말할 수 있는 것이 있습니다.

| 층 | 주장 | 증거와 도구 (Step) | 반증 | 여기서 멈추면 말할 수 있는 것 |
|---|---|---|---|---|
| R0 구조 | NLI가 남은 값을 지운 자리로 옮긴다 | 항등식, Quantus 대조 (Step 1) | 항등식 실패 | "구조상 가능하다" |
| R1 exposure | leaked part가 noise보다 큰 구간이 있다(watermark 바로 옆만 지운 경우 포함) | 모델 없는 계산 (Step 2, 3, 5) | 그런 구간이 없거나 noise 아래 | "이 설정에서는 측정 불가" |
| R2 response | 모델의 정답 class 확률이 leaked part에 따라 달라진다 | actual과 counterfactual의 정답 class 확률 차이 (Step 5, 7, 8) | exposure인 k에서 response의 CI가 ±equivalence bound 안 | "새지만 점수는 안 바뀐다" |
| R3 differential (보조, 필수 판정 아님) | response가 method마다 다르다 | method 사이 response 차이 (Step 8) | 차이의 CI가 ±equivalence bound 안 (**제안서 첫째 반증 조건**) | "점수는 편향되지만 method마다 같다" |
| R4 method order | 두 imputation의 method order가 다르다 (V1) | order margin (Step 8) | 순서가 확실한 쌍 중 order margin의 CI 하한이 0 위 (**제안서 둘째 반증 조건**) | "점수 차이는 있어도 method order는 안전하다" |
| R5 correctness | actual이 counterfactual보다 reference order와 덜 일치한다 (V2) | coverage로 정한 method order와의 일치도 (Step 5, 8), #13 **(제안)** | 일치도 차이의 CI가 0을 포함 | "method order는 바뀌지만 어느 쪽이 틀렸는지 근거 없음" |
| R6 attribution (병렬) | 효과의 원인이 watermark이다 | negative control model, leaked part scale, placebo leaked part (Step 4, 7, 8) | 대조군이나 placebo leaked part에서도 효과 | "효과가 watermark 때문이 아님" |

R4는 R1, R2가 성립해야 성립합니다. R3은 설명용 보조입니다. 정답 여부는 확률에 선형이 아니라서(0.49에서 0.53은 정답이 바뀌고 0.80에서 0.84는 안 바뀜) response 차이로 순서 유지를 말할 수 없고, 순서는 R4의 order margin으로 직접 봅니다. 제안서의 최종 결론("ROAD 순위를 그대로 믿기 어렵다")은 R4까지 성립했을 때이고, R5가 있으면 "어느 쪽이 틀렸는가"까지 말합니다.

R1의 측정 방식은 T2에서 나옵니다. 효과를 평균 하나가 아니라 **지운 비율별 곡선과 exposure 구간별 값**으로 내고 요약은 exposure 구간에서만 냅니다. **(제안)**

### 5.3 경쟁 설명을 어떻게 배제하는가

| 경쟁 설명 | 배제 장치 | 못 배제하면 |
|---|---|---|
| noise 때문이다 | 같은 ε 공유, noise seed 3개(범위 선정 1개, 측정 2개), noise floor, 보조 σ(확장) | method order 차이를 우연으로 읽음 |
| 학습 seed 변동이다 | 학습 seed 12개, equivalence bound, 모델 단위 bootstrap | 모델 차이를 효과로 읽음 |
| 단지 watermark를 지운 시점이 다르다 (method 효과 = coverage 차이) | coverage 기록, exposure 구간별 비교 **(제안)** | method 차이와 erased region 기하 차이가 구분 안 됨 |
| watermark와 무관한 NLI 자체의 성질이다 | negative control model, leaked part scale에 따른 변화, placebo leaked part | 원인을 watermark로 잘못 지목 |
| 측정기가 틀렸다 | 자체 ROAD 루프, float64, 항등식, 공개 구현 비교 | 모든 결과가 무의미 |
| 분석을 결과에 맞췄다 | 사전 등록, delta-lock tag, 통과 모델 전부 사용 | 가설에 맞춘 결과 |
| 평가 사진을 보고 설정을 골랐다 | train에서 검증 사진 분리 **(제안)** | 설정이 test에 과적합 |
| 모델이 watermark를 안 쓴다 | gate 기준, 대조군 | 정답 기준이 무너짐 |
| 특정 이미지에 한정된다 | 이미지 1000장, 이미지 단위 다시 뽑기, 확장 | 일반화 불가 |

### 5.4 결론을 내리는 규칙

- **"residual이 없다"는 말하기가 더 어렵습니다.** exposure 구간이 충분하고, gate를 통과하고, 효과의 90% CI가 ±Δ 안에 있을 때만 씁니다. 하나라도 빠지면 **판정 불가**로 적고 어디가 걸렸는지 적습니다. **(제안)**
- **"다르다"는 95% CI가 0 밖일 때만** 말하고 쌍 6개에는 Holm 보정을 합니다.
- **equivalence bound는 actual 점수를 보기 전에 잠급니다.** "같다"의 기준을 결과를 본 뒤에 정하면 어떤 결과든 같다고도 다르다고도 쓸 수 있기 때문입니다. 값을 커밋하고 tag `delta-lock`을 건 뒤에야 actual 채점이 실행됩니다. 값을 정하는 방법(학습 seed의 흔들림에서 계산할지, 검정력 규칙으로 고정할지)은 아직 정하지 않았습니다(experiment.md 5절).

### 5.5 주 조건의 의미: response의 상한 조건

주 조건은 pc=100%입니다. 제안서 7절은 pc를 "shortcut과 label의 상관 비율"로 정의하고, 이 문서는 100%를 "watermark가 대상 class 학습 사진 전부에 있고 다른 class에는 없다"로 읽습니다 **(해석)**. 모델이 watermark에 가장 크게 의존하므로 response가 가장 클 것으로 기대합니다. **(해석)**

- 여기서 효과가 없으면, 의존도가 클수록 효과가 단조 증가한다는 **가정** 아래 더 약한 조건에서는 더 없을 것이라고 말할 수 있습니다.
- 여기서 효과가 있으면, 존재의 증명이고 크기는 상한입니다. 일반화하려면 확장(pc 50, 70, 90%)이 필요합니다.

단조 가정은 확장과 leaked part scale에 따른 변화로 **실험에서 검증할 가정**입니다.

### 5.6 교수님 피드백과 설계의 대응

2026-11-03에 받은 피드백(이슈 #14)과 이 설계의 대응입니다. 이슈 #14에 정리된 피드백을 기준으로 **교수님이 말씀하신 것**과 **우리가 더한 것**을 나눠 적습니다.

교수님이 말씀하신 것은 두 가지입니다.

1. **leaked part의 존재와 예측에 미치는 영향을 구분합니다.** leaked part가 있어도 예측이나 method order가 반드시 바뀌는 것은 아닙니다. 그래서 (1) 재유입된 shortcut의 크기, (2) 모델의 예측 확률 변화, (3) ROAD 점수와 method order의 변화를 단계적으로 분석합니다.
2. **"method order가 바뀐다"가 아니라 "leaked part가 그 원인인가"를 검증합니다.** Blücher 외(TMLR 2024)는 occlusion 방식만 바꿔도 method order가 달라진다고 보였습니다. 따라서 바뀐다는 것만으로는 원인을 말할 수 없습니다.

그리고 이 세 가지의 관계를 **하나의 핵심 결과**로 보이고, shortcut의 위치, 크기, noise 확장은 그 뒤에 하라고 하셨습니다.

| 피드백 | 이 설계의 대응 | 누가 정했나 |
|---|---|---|
| (1) 재유입된 크기 | 모델 없이 계산하는 leaked part의 크기(exposure) | 교수님의 단계 구분, 우리의 지표 |
| (2) 예측 확률 변화 | response를 정답 class 확률 변화로 정의 | 교수님 |
| (3) 점수와 method order 변화 | ROAD 점수, method order, order margin | 교수님의 단계 구분, 우리의 지표 |
| 세 가지의 관계를 하나의 핵심 결과로 | leaked part scale(0, 0.5, 1)을 가로축으로 한 한 그림 | 요구는 교수님, 도구는 우리 |
| 원인 검증 | placebo leaked part, negative control model에 같은 개입, 세 조건을 모두 만족할 때만 "원인은 leaked part"라고 씀 | 요구는 교수님, 방법은 우리 |
| 확장은 뒤로 | 보조 σ, watermark 위치와 크기, pc를 핵심 결과 뒤로 미룸 | 교수님 |

**방법 선택은 우리가 한 것입니다.** 교수님이 요구한 것은 "원인인지 검증"이고 placebo leaked part라는 방법은 요구한 적이 없습니다. 보고서에는 이 구분을 적어야 합니다.

**왜 scale만으로는 부족한가.** leaked part scale을 키울수록 response가 커져도, 모델이 "지운 자리 근처의 어떤 변화에도 반응한다"는 설명이 남습니다. placebo leaked part는 같은 방식으로 번지고 크기가 같지만 모델이 학습한 색이 아닌 성분입니다. 이것이 반응하지 않으면 그 반론이 약해집니다. 다만 대조가 약하면 결론이 가짜로 강해지므로, 고주파 무작위 성분이 아니라 같은 NLI를 통과한 성분을 씁니다 **(해석)**.

**왜 response를 정답 class 확률로 정의했나.** 정답 여부는 0 또는 1이라 작은 변화가 안 보입니다. 확률은 더 잘 보입니다. 다만 확률도 0이나 1 근처에서는 포화하므로, summary range에 "counterfactual imputation의 정답 class 확률이 중간인 k" 조건을 더했습니다. 이 조건은 모델 없이 추론한 것이고 확률 곡선은 측정한 적이 없습니다 **(해석)**.

**참고문헌 정독은 아직 안 했습니다.** 교수님이 [1] Blücher와 [5] ROAD를 다시 읽으라고 했습니다. 지금까지는 키워드 검색과 해당 절 읽기까지만 했습니다(부록 A). 위 대응의 근거로 쓴 문장은 그 범위에서 확인한 것입니다 **(미완료)**.

## 6. 선행연구와의 경계

본문을 직접 읽어 확인한 내용입니다(7절).

| 선행 | 확인된 내용 | 우리와의 차이 |
|---|---|---|
| ROAD (ICML 2022, arXiv:2202.00449) | NLI 제안. shape leakage를 줄임(4.2, 4.3절). 설계 근거는 픽셀 상관(5.2절) | 채운 값을 타는 residual은 논의하지 않음 |
| Blücher 등 (TMLR 2024, arXiv:2401.06654) | occlusion 전략에 따라 pixel flipping 순위가 모순됨(초록). 단순 imputer와 cv2, diffusion imputer를 비교. Rong 등을 "segmentation mask를 통한 information leakage"로만 인용 | ROAD와 NLI를 시험하지 않았고 watermark가 없음 |
| BackX (arXiv:2405.02344, 미심사) | 알파 블렌딩 watermark로 attribution 평가. 복원 샘플은 교체 방식. ROAD는 관련 연구에서만 언급하며 "분포 불변성을 충분히 보장하지 못한다"고 평가 | imputation을 쓰지 않음(검색 0건) |
| Back to the Baseline (arXiv:2512.11433, 미심사) | 삭제 baseline 선택이 deletion 순위를 바꿈. baseline은 정보 제거와 OOD 사이에서 상충 | ROAD, ROAR, NLI를 시험하지 않음(검색 0건) |
| F-Fidelity (ICLR 2025, arXiv:2410.02970) | explainer와 그 열화 버전의 순위를 정답으로 지표를 메타평가. ROAD를 누출 해결로 서술 | 정답이 "설명을 열화한 순위"이고 watermark가 아님 |

**남는 빈칸 (해석).**

1. 남은 watermark 값이 채움을 타고 전파되는 **경로**를
2. watermark가 없었다면 채워졌을 값과의 **반사실 비교**로 분리하고
3. 정답이 있는 설정에서 **크기와 method order 영향**으로 재는 것

**이 빈칸 주장의 근거는 약합니다.** residual information via imputation을 겨냥해 OpenAlex 8개와 arXiv 8개 질의로 검색했으나 직접 일치하는 연구를 찾지 못했습니다(부록 B). 못 찾은 것은 없다는 증명이 아닙니다. "새롭다"고 쓰지 말고 "검색 범위에서 찾지 못했다"고 씁니다.

## 7. 검증 기록

확인한 내용과 방법입니다. 확인일은 2026-11-03입니다.

| # | 항목 | 방법 | 결과 | 상태 |
|---|---|---|---|---|
| 1 | ROAD 논문이 다룬 누출 경로 | arXiv 2202.00449 본문 검색 | 3.2절과 3.3절의 내용. 값 복원 논의 없음(키워드 검색) | 확인됨 |
| 2 | Blücher 등의 주장 | arXiv 2401.06654 본문 | 6절 표. 제안서 인용과 일치. ROAD 명칭 0회 | 확인됨 |
| 3 | BackX의 watermark와 복원 방식 | arXiv 2405.02344 본문 | 알파 블렌딩 식 확인. 복원은 교체. imputation 0건 | 확인됨 |
| 4 | Back to the Baseline의 범위 | arXiv 2512.11433 본문 | ROAD, ROAR, NLI 0건. 정보 제거와 OOD의 상충 확인 | 확인됨 |
| 5 | F-Fidelity의 정답 방식 | arXiv 2410.02970 본문 | 열화 버전으로 정답 순위를 만듦. "ROAD의 macro/micro 방식을 따른다"는 서술은 본문 검색에서 확인되지 않아 이 문서는 쓰지 않음 | 확인됨 |
| 6 | residual information via imputation 전용 선행연구 | OpenAlex 8개, arXiv 8개 질의 (부록 B) | 직접 일치 없음. 가장 가까운 것은 GOAR (2024)와 Dual-Perspective (2023)인데 둘 다 imputation 값의 전파를 다루지 않음 | 찾지 못함 (부재 주장) |
| 7 | NLI 선형성과 float64 항등식 | `uv run pytest` | 통과 | 확인됨 |
| 8 | exposure 구간 산술 | `tests/test_exposure_window.py` | 8×8은 1개, 12×12는 5개, 16×16은 10개. 전부 지우면 정확히 0. 주변만 지워도 0이 아님 | 확인됨 |
| 9 | response의 크기 (R2) | 눈가림 규칙 검토 | `AGENTS.md`는 actual imputation을 모델에 넣는 것을 `delta-lock` 뒤에만 허용하므로, response의 크기는 `delta-lock` 전에 확인할 수 없음 | **확인 불가 (구조적)** |
| 10 | 실제 method의 coverage, gate, counterfactual 점수와 reference order의 일치 | 탐색 스크립트 (ResNet-18 폭 1/4, CPU) | 개발 머신에서 학습이 끝나지 못함. 부록 C | **미완료** |
| 11 | 의존도 단조 가정 | — | 가정으로 명시. 확장(pc 50, 70, 90%)과 leaked part scale에 따른 변화로 검증할 대상 | 실험에서 검증 |
| 12 | gate의 정의 | experiment.md 기준표 | "주 조건: 대상 class 사진에서 watermark 제거(x′ → x) 시 예측이 바뀌는 비율 ≥ 0.8. 대조군: 대상 class가 아닌 사진에서 watermark 때문에 예측이 대상 class로 바뀌는 비율 ≤ 0.05". 대조군의 정의는 run-001 뒤에 바꿈(이전: 주 조건과 같은 정의, ≤ 0.1) | 확인됨 |
| 13 | pc의 정의 | 제안서 7절 | "shortcut과 label의 상관 비율 pc는 100%"로 둠. 대상 class 학습 사진에만 watermark가 있다는 읽기는 이 문서의 해석 | 원문은 **확인됨**, 읽기는 **해석** |

9번은 풀 수 없는 문제입니다. 눈가림 규칙과 충돌하지 않는 사전 확인의 길이 없습니다. experiment.md는 이를 받아들이고, 모델 없는 exposure 확인(Step 2)과 파일럿의 summary range 조건(Step 3)으로 "측정할 수 있는 조건인가"만 사전에 확인합니다. 버림 모델에 actual imputation을 넣어 미리 보는 길은 쓰지 않습니다. 눈가림 규칙을 어기고, 미리 보면 이후의 모든 설계 변경이 response를 본 뒤의 선택이 되기 때문입니다.

## 8. 남은 약점

중요한 순서입니다.

1. **R2의 크기를 모릅니다.** 모든 뒤 층의 전제입니다. 이유는 7절 9번에 있습니다.
2. **실제 method의 exposure를 모릅니다.** T2의 표는 최선의 경우입니다. 실제 ranking은 watermark를 늦게 덮을수록 신호 구간이 넓어집니다. 실제 coverage 곡선은 7절 10번이 끝나야 압니다.
3. **exposure 구간이 좁으면 검정력이 낮습니다.** 5~49% 구간에서 신호 칸은 8×8이 1개, 12×12가 5개입니다. watermark 크기는 아직 정하지 않았습니다.
4. **reference order가 근사입니다.** gate와 coverage에 기대고, 모델이 watermark 외의 단서도 쓰면 어긋납니다(T4).
5. **exposure의 기준값은 어림입니다.** 출처가 있는 값이 아니라 임의로 정한 값이고, 전체 크기와 칸당 크기 중 무엇을 쓸지도 정하지 않았습니다. 파일럿 결과로 다시 봐야 합니다. **(해석)**
6. **method가 4개라 쌍이 6개뿐입니다.** 쌍 하나가 판정에 크게 걸립니다. order margin은 연속값이라 눈금 문제는 없지만 쌍의 수는 그대로입니다. counterfactual에서 순서가 불확실한 쌍은 판정에서 빠지므로 대상 쌍은 더 줄 수 있습니다.
7. **counterfactual도 NLI를 씁니다.** 완전한 정답이 아닙니다.
8. **합성 watermark입니다.** 실제 데이터의 shortcut으로 일반화하지 못합니다.
9. **summary range의 확률 조건은 추론입니다.** 모델을 돌린 적이 없어 정답 class 확률 곡선을 못 봤습니다. 파일럿에서 처음 확인합니다.
10. **placebo leaked part는 대조의 강도에 달려 있습니다.** 색만 다르게 한 성분이 leaked part와 얼마나 비슷하게 번지는지는 측정하지 않았습니다.
11. **참고문헌 정독이 끝나지 않았습니다.** 판정 1의 조건이 바뀔 수 있습니다(5.6절).

## 9. 한 장 흐름

```
[문제] ROAD의 method order를 믿어도 되는가
   ↓ 전제: 지움 = 정보 제거
[의심] 채움은 남은 픽셀로 하는 예측. 남은 watermark가 지운 자리로 번질 수 있음 (residual)
   ↓ ROAD의 설계 조건은 erased region 노출 최소화. 값 복원은 조건에 없음 (확인됨)
[구조] actual − counterfactual = leaked part = L(δ)   (확인됨, 테스트)
[조건] erased region이 watermark를 일부만 덮을 때만 생김   (확인됨, 테스트)
   ↓
[식별] 자연 이미지로는 분리 불가 → watermark로 counterfactual + 정답 + 세기 통제
   ↓
[비교] 같은 erased region, 같은 noise로 actual vs counterfactual. 차이 = leaked part
   ↓
[사다리] R0 구조 → R1 exposure → R2 response → (R3 differential, 보조) → R4 method order (V1) → R5 correctness (V2)
                                   └─ 병렬: R6 원인이 watermark인가
   ↓ 층마다 반증 조건. 제안서의 첫째 반증 조건은 R3, 둘째 반증 조건은 R4
[규칙] "없다"는 exposure 충분 + gate 통과 + CI ⊂ ±Δ일 때만. 아니면 판정 불가
   ↓
[범위] pc=100%의 상한 조건, 합성 watermark, CIFAR-10, ResNet-18
```

## 부록 A. 재현

```sh
uv run pytest tests/test_env.py tests/test_exposure_window.py
```

6절과 7절의 논문 내용은 arXiv PDF에서 추출한 본문을 키워드로 검색하고 해당 절을 읽어 확인했습니다. 전문을 정독한 것은 아닙니다. ROAD의 절 번호는 arXiv v2 기준입니다.

## 부록 B. 선행연구 검색 기록 (2026-11-03)

**OpenAlex** (2022-01-01 이후, 질의마다 상위 8건 검토)

1. noisy linear imputation leakage attribution evaluation
2. ROAD remove and debias imputation information leakage retained pixels
3. imputation leaks information about removed features attribution faithfulness evaluation
4. removal-based explanation evaluation imputed values reconstruct removed shortcut
5. shortcut watermark attribution faithfulness metric imputation leakage (결과 0건)
6. pixel flipping imputation recovers removed information neighboring pixels
7. ROAD benchmark attribution critique imputation
8. inpainting reconstructs removed feature information explanation evaluation leakage

**arXiv API** (질의 8개. ROAD 원 논문이 1건 나온 것 외에 모두 0건)

- `"noisy linear imputation"` AND leakage
- ROAD AND `"remove and debias"` AND leakage (ROAD 원 논문 1건)
- imputation AND `"information leakage"` AND attribution AND faithfulness
- `"linear imputation"` AND attribution AND evaluation
- shortcut AND `"pixel flipping"` AND imputation
- `"occlusion"` AND `"leak"` AND `"feature attribution"` AND benchmark
- ti:`"remove and debias"`
- ti:ROAD AND abs:attribution AND abs:imputation

**읽은 초록**: Geometric Remove-and-Retrain (GOAR, 2024)는 pixel perturbation 지표가 attribution method의 차이를 구별하지 못한다고 보고합니다. A Dual-Perspective Approach to Evaluating Feature Attribution Methods (2023)는 faithfulness를 soundness와 completeness로 나눕니다. 둘 다 imputation 값의 전파를 다루지 않습니다.

**한계**: OpenAlex 검색은 잡음이 많고, arXiv의 불리언 질의는 엄격해서 0건이 나오기 쉽습니다. Google Scholar는 쓰지 않았습니다. 최근 논문과 미색인 논문은 놓쳤을 수 있습니다.

## 부록 C. 미완료: 실제 모델에서의 exposure 확인

**목표.** 실제 attribution map에서 (가) 지운 비율별 coverage와 leaked part 곡선이 어떻게 생기는지, (나) gate가 얼마인지, (다) counterfactual ROAD 점수가 reference order를 따라가는지 봅니다.

**절차.** ResNet-18(CIFAR 변형), 대상 class 3, 12×12 watermark(8×8과 16×16도 비교), alpha 0.3, pc=100%, 증강 뒤에 watermark를 삽입합니다. Captum의 Saliency, Integrated Gradients, Guided Backprop, Grad-CAM과 random ranking을 이미지 100장에서 만들고, 방법마다 k=1~99%에서 다음을 기록합니다.

- coverage
- leaked part의 크기 ‖L(δ)‖과 noise 대비 크기 (모델 불필요)
- counterfactual 채움으로 낸 ROAD 정답 여부

**눈가림 제약.** 이 확인은 `delta-lock` 전에 하므로 **actual imputation을 만들거나 모델에 넣으면 안 됩니다.** 허용되는 것은 counterfactual imputation, leaked part, gate뿐입니다. 이때 학습한 모델은 pilot model이고 본 분석에 넣지 않습니다. 이 결과를 사전 등록 전에 본다는 사실은 공개하고, 사전 등록 값을 이 결과에 맞춰 고르지 않습니다.

**진행 결과.** 구현해서 4장과 약한 모델로 분석 경로가 끝까지 도는 것까지만 확인했습니다. 학습은 끝내지 못했습니다. 개발 머신에서 MPS와 CPU 모두 한 epoch(156스텝)가 136초에 끝난 뒤 학습이 반복해서 멈췄습니다. 당시 시스템 swap이 5GB 중 4.3GB, 압축 메모리가 5.7GB였습니다. 같은 학습 루프를 따로 떼어 돌리면 스텝당 0.48초로 정상이었고, 정체의 직접 원인은 찾지 못했습니다. 과학적 결과가 없어서 스크립트는 저장소에 넣지 않았습니다. 자원이 비어 있는 머신에서 위 절차대로 다시 시도해야 합니다.
