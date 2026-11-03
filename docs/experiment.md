# 실험 순서와 설정

> 상태: **초안, 숫자 승인 전.** `prereg-v1` 태그가 붙기 전에는 Step 3(파일럿 학습)과 Step 4(본 학습)를 시작하지 않습니다.
>
> **재설계 반영 (제안, 팀 승인 전).** 3절의 실험 순서는 새로 설계해 Step 번호를 0부터 다시 매겼습니다. 4.1절은 이 순서가 쓰는 지표와 판정 개정안입니다. 3절과 4.1절은 [GLOSSARY.md](../GLOSSARY.md)의 이름(watermark, erased region, actual imputation, counterfactual imputation 등)을 씁니다. 1절, 2절, 4.0절, 5절, 7절은 옛 이름과 옛 Step 번호를 그대로 두었습니다. 둘이 어긋나면 3절과 4.1절이 제안이고, 승인되면 나머지를 고칩니다. 옛 이름의 대응은 GLOSSARY의 `_Avoid_` 줄에 있습니다.
> `AGENTS.md`와 `tests/test_invariants.py`는 옛 Step 번호(Step 10, `s09`)를 가리킵니다. 새 번호로는 Step 7(actual imputation)과 Step 6(`s06_lock.json`)입니다. 승인 전까지 그 파일은 고치지 않았습니다.

- 제안서: [proposal/XAI_Project_Proposal_v0.0.2.pdf](proposal/XAI_Project_Proposal_v0.0.2.pdf)
- 실행 기준은 이 문서입니다. 설계 근거(숫자와 단계를 왜 그렇게 정했는지)는 강동규의 Kadisian vault 노트 `xai-road-leak-experiment-method.md`, `xai-road-leak-experiment-numbers.md`에 있고 팀 공유 위치에는 없습니다. 두 문서가 다르면 이 문서를 따릅니다. 알려진 차이는 7절에 있습니다.

## 1. 질문과 측정 원리

ROAD의 NLI 채움이 지우지 않은 곳의 shortcut 정보를 지운 자리로 퍼뜨립니까(채움 누출)? 그 때문에 ROAD 점수와 method 순위가 바뀝니까?

기호: x는 무늬 없는 원본, x′ = (1−α)x + αp는 무늬를 넣은 사진, δ = x′ − x, M은 지울 픽셀, L_M(·)은 noise 없는 NLI 풀이(선형), ε는 저장된 noise.

| 채움 | 지운 자리 (M) | 남긴 자리 |
|---|---|---|
| leak-free z | L_M(x) + σε | x′ |
| baseline z′ | L_M(x′) + σε = L_M(x) + L_M(δ) + σε | x′ |

그래서 z′ = z + L_M(δ)이고, 두 채움의 점수와 순위 차이가 누출의 영향입니다. baseline z′는 Quantus NLI를 x′에 같은 noise로 적용한 것과 같습니다(`tests/test_env.py`가 이 분해를 확인합니다).

## 2. 구현 방침

### Quantus를 쓰는 범위

제안서 6절의 baseline은 Quantus ROAD입니다. Quantus 0.6.0을 실행해 확인한 결과, NLI 함수는 Quantus를 쓰고 ROAD 루프는 직접 짭니다. 아래 동작은 모두 `tests/test_env.py`가 고정합니다. `test_quantus_defect_*`가 실패하기 시작하면 Quantus가 결함을 고친 것이므로 이 절을 고칩니다.

| Quantus 0.6.0의 동작 | 우리 처리 |
|---|---|
| `noisy_linear_imputation(arr, idx, noise)`는 풀이 뒤에 `noise * np.random.randn(C, len(idx))`를 더함. seed 인자 없음 | `noise=0`으로 풀이만 얻고, ε는 우리 seed로 뽑아 저장함. Quantus에 같은 seed를 준 결과와 1e-12 안에서 같음 |
| 풀이 결과를 **입력 배열의 dtype**으로 씀. float32 입력이면 L(x′) − L(x)와 L(δ)의 차이가 약 6e-8 | **채움은 float64로 계산하고 저장**함. 모델에 넣을 때만 float32로 바꿈. 항등식 기준 1e-9는 float64에서만 씀 |
| `quantus.ROAD`는 RGB 입력에서 지도 shape과 무관하게 `IndexError`로 실패함 (지도 인덱스는 C·H·W, NLI는 H·W 픽셀) | `quantus.ROAD` 클래스는 쓰지 않음 |
| `quantus.ROAD`는 1채널에서는 돌지만 **첫 배치만 평균**함. batch_size를 바꾸면 점수가 조용히 바뀜 | 같은 이유. "Quantus ROAD로 낸 숫자"를 인용하지 않음 |
| `perturb_func`은 `arr`와 `indices`만 받음 | leak-free 채움을 끼워 넣을 수 없어 루프를 직접 짬 |
| 지울 개수 `int(1024·k/100)` (내림), 동점 처리 없음 `argsort(-a)` | 5절 미정 항목 |

### 설명 method

직접 구현하지 않고 Captum을 씁니다(`quantus[captum]`으로 설치). 아래 shape은 `tests/test_env.py`가 torchvision `resnet18`로 확인합니다. 지도가 맞는 값인지(정확성)는 아직 확인하지 않았습니다.

| method | Captum | 정해야 할 것 |
|---|---|---|
| Integrated Gradients | `IntegratedGradients` | baseline 입력과 step 수 (5절) |
| Guided Backprop | `GuidedBackprop` | 재사용 ReLU 모듈이 있는 모델에서 hook이 맞게 걸리는지 정확성 테스트 |
| Saliency | `Saliency` | 절댓값을 Captum 인자와 우리 채널 합 규칙 중 한 곳에서만 처리 |
| Grad-CAM | `LayerGradCam` + `LayerAttribution.interpolate` | torchvision `resnet18` 원형이면 32×32에서 layer4 지도가 1×1 (5절) |
| random | 직접 (seed 고정 균등 난수) | control |

## 3. 실험 순서 (재설계안, 제안)

순서의 원리는 세 가지입니다. 싼 확인부터 합니다. 모델에 넣는 입력은 단계마다 허용된 것만 씁니다. 어느 단계에서 멈춰도 보고할 결과가 있습니다. WP는 한 사람이 끝까지 책임지는 작업 묶음이고 배정은 팀이 다시 확인합니다. 출력은 모두 `out/`에 씁니다.

| Step | WP | 할 일 | 입력 → 출력 | 통과 조건 | 실패 시 말할 수 있는 것 |
|---|---|---|---|---|---|
| 0 | WP0 | 학습 전에 정할 수 있는 값을 기록하고 코드 커밋 해시를 적음. α처럼 파일럿이 정하는 값은 빈 칸으로 둠 | → `configs/prereg.yaml`, 태그 `prereg-v1` | 빈 칸이 "Step 3이 정함"으로 표시된 칸뿐 | 빈 칸을 정하는 규칙을 먼저 씀 |
| 1 | WP1 | 측정기 점검. 두 채움의 분해 항등식(float64), 지운 개수, **leaked part가 0일 때 두 채움이 비트 단위로 같은지**, Quantus와 공식 구현(`tleemann/road_evaluation`) 비교 | → `s01_identity.json`, `s01_impl_compare.json` | 항등식 < 1e-9 (float64), 구현 차이 < 1e-6, 개수 일치, leaked part 0에서 완전 일치 | 이후 단계 시작 안 함. 원인(seed, 채널, 인덱스, dtype)을 하나씩 분리 |
| 2 | WP2 | **관문 G1 (모델 없음).** 실제 CIFAR 사진 200장, watermark 크기 후보 {8, 12, 16}, 이상적 ranking 3종(watermark-first, 늦게 지움, random)으로 부분 덮임 점 수, exposure 점 수, leaked part 크기를 계산해 크기 규칙으로 값을 정함 | Step 1 → `s02_exposure.json` | 선택한 크기에서 1% 눈금 best case의 exposure 점이 10개 이상 | **K1.** "이 조건에서 leaked part는 noise에 묻혀 response를 측정할 수 없다." 16×16과 α 0.5로 1회 재시도. 그래도 실패하면 질문을 "측정 가능한 조건의 상한"으로 바꿀지 팀이 결정 |
| 3 | WP3 | **관문 G2·G3 (파일럿 3개, 약 51분).** α 0.3과 0.5 파일럿 각 1개와 negative control model 1개를 학습. 검증 사진 5000장에서 gate ≥ 0.8이고 clean 정확도 하락 ≤ 2점인 가장 큰 α를 고름. 고른 파일럿으로 지도 4종과 random ranking을 만들어 coverage, 구간 W\*, 헤드룸을 확인. IG baseline과 step 검사. **actual imputation은 모델에 넣지 않음** | Step 0, 2 → `s03_pilot/`, `configs/prereg.yaml` 갱신, 태그 `prereg-v2` | α 규칙 충족, W\* ≥ 8점, 헤드룸 ≥ 0.10, 지도 재생성 해시 일치, random보다 점수가 낮은 method가 1개 이상 | **K2.** "실제 method는 watermark를 일부만 지우는 구간이 거의 없어서 ROAD 요약이 residual을 겪을 길이 닫혀 있다 (R1 부정)." 크기를 16×16으로 바꿔 1회 재시도. **K3.** 지도나 ROAD 루프 코드를 점검. 파일럿은 본 분석에서 빼고 허용 목록에 `pilot_*`로 이름을 올림 |
| 4 | WP4 | 주 조건 모델 12개와 negative control model 4개를 학습(15 epoch, 한 번에 한 프로세스, epoch마다 체크포인트)하고 gate를 잼 | Step 0, 3 → `s04_models/`, `s04_gate.json` | 주 조건 gate ≥ 0.8 통과 ≥ 8개. 대조군 gate ≤ 0.1 통과 ≥ 3개 | 통과한 모델은 전부 씀. 부족하면 설정을 바꿔 **전체** 재학습 1회(30 epoch). 일부만 고르지 않음. 그래도 부족하면 "이 설정으로는 watermark에 의존하는 모델을 안정적으로 만들 수 없다"를 보고 |
| 5 | WP5 | 통과한 모델마다 지도 4종, random ranking, watermark-first ranking을 만들고 coverage, exposure 점 집합, reference order, 해상된 쌍을 계산. **counterfactual imputation만** 모델에 넣어 점수를 냄. 채움은 저장하지 않고 필요할 때 다시 계산(ε는 seed로 저장) | Step 3, 4 → `s05_maps/`, `s05_scores_cf.parquet` | 재생성 해시 일치, 행 수 = 모델 × noise seed × ranking × k × 사진, 헤드룸 ≥ 0.10 | 빠진 단위를 다시 계산. 결측을 평균에서 빼지 않음. 헤드룸이 부족하면 Step 9에서 "판정 불가"로 확정 |
| 6 | WP8 | **잠금.** 구간 W\*, 해상된 쌍, 헤드룸, 통과 모델 목록, 허용 폭 Δ_s, leaked part 배율(λ)의 단조 예측을 커밋하고 태그 `delta-lock`을 붙여 push | Step 5 → `s06_lock.json` | 태그가 원격에 push되고 태그의 blob이 작업 트리 파일과 같음 | 통과 모델이 8개 미만이면 Step 4로 돌아감 |
| 7 | WP7 | 눈가림 해제 검사 뒤 **actual imputation**을 조립해 점수를 냄. λ ∈ {0.5, 1, 2}에서 λ=1이 기존 ROAD와 같음. watermark-first ranking 포함. σ는 주(0.01)와 보조(0.1) | Step 5, 6 → `s07_scores_actual.parquet` | 행 수가 Step 5와 같음. 표본에서 λ=1 채움이 Quantus NLI(watermarked image, 같은 seed)와 1e-9 안에서 같음 | 검사가 실패하면 멈춤 |
| 8 | WP9 | 분석. response, differential, 순위 여유, reference order 일치, negative control model, noise floor, λ 용량-반응 | Step 5–7 → `s08_*.json` | 모든 칸에 신뢰구간이 있고 parquet에서 다시 계산됨 | 분석 코드를 고침. 숫자를 손으로 옮기지 않음 |
| 9 | WP11 | 4.1절 판정표로 판정하고 계획과 실제의 차이를 기록 | Step 8 → 보고서 | 판정이 4.1절 규칙으로만 정해짐 | 판정 불가는 그대로 적음 |

의존 관계는 다음과 같습니다.

- 임계 경로는 0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9입니다.
- Step 1과 Step 2는 서로 독립이라 병렬로 할 수 있습니다.
- Step 3은 Step 0과 Step 2가 모두 끝나야 시작합니다. Step 2가 크기를 정하기 때문입니다.

옛 설계에서 빠진 것은 다음과 같습니다. 이유는 아래 4.1절과 [logic.md](logic.md)에 있습니다.

- 옛 Step 3의 사전 response 확인(파일럿 모델에 actual imputation을 넣는 일). 눈가림 규칙과 충돌합니다.
- 옛 Step 13의 보조 지표(‖L(δ)‖/‖δ‖와 효과의 Spearman).
- 옛 Step 14의 stress 5개 변수. 보조 σ와 λ 용량-반응만 Step 7 안에 남기고, pc, 위치, 크기, k는 이번 실행의 범위 밖이라 "안 함"으로 보고합니다.
- 채움 L(x), L(δ), z 저장. 조합당 약 0.1초로 다시 계산합니다.

### 눈가림

actual imputation 점수는 `delta-lock` 뒤에만 존재해야 합니다. 이것을 구조로 지킵니다.

1. Step 5는 actual imputation을 만들지 않고 저장하지 않습니다. actual imputation은 Step 7 코드 안에서만 만들어집니다.
2. Step 6은 `s06_lock.json`을 커밋하고 태그 `delta-lock`을 붙여 push합니다.
3. Step 7 코드는 시작할 때 다음을 확인하고, 하나라도 어긋나면 멈춥니다.
   - 태그 `delta-lock`이 있는지.
   - `git show delta-lock:out/s06_lock.json`이 작업 트리의 파일과 같은지.
   - 작업 트리에 커밋되지 않은 변경이 없는지.
   - 구간 W\*, 해상된 쌍, 허용 폭은 태그에 들어 있는 내용에서만 읽습니다.
4. WP7(Step 7 실행)과 WP8(Step 6 잠금)은 다른 사람이 맡습니다.
5. **허용되는 모델 입력.** Step 3과 Step 5는 watermarked image, clean image, counterfactual imputation만 모델에 넣습니다. 다른 사진의 leaked part나 합성 leaked part를 더해 response를 미리 보는 일도 하지 않습니다. 사실상 actual imputation이기 때문입니다.

남는 구멍. Step 5 코드가 L(δ)를 다시 계산할 수 있으므로, z + L(δ)를 손으로 만들어 모델에 넣는 것은 막을 수 없습니다. 이 부분은 `AGENTS.md`의 규칙으로 지킵니다. 그리고 response의 크기는 `delta-lock` 전에 알 수 없습니다. 이 설계는 그 사실을 받아들이고, 귀무 결과도 보고할 수 있도록 watermark-first ranking의 상한(e_ceil)과 헤드룸을 같은 실행 안에 넣었습니다.

### 수치 요약 (제안)

값의 정한 규칙은 [logic.md](logic.md)와 판정서(`/tmp/arena-expdesign/judge.md`, 저장소 밖)에 있습니다. 5절의 옛 표와 다르면 이 표가 제안입니다. "미정"은 팀이 정해야 하는 칸입니다.

| 항목 | 값 | 상태 |
|---|---|---|
| 모델 | ResNet-18 CIFAR 변형(3×3 stem, maxpool 없음) | 제안 |
| 학습 | SGD(momentum 0.9), lr 0.01 cosine, wd 5e-4, batch 128, 15 epoch, 증강 뒤에 watermark 삽입 | 제안. 15 epoch이 gate를 넘는지는 Step 3에서 확인 |
| 모델 수 | 주 12개(통과 ≥ 8), negative control model 4개(통과 ≥ 3) | 제안. 10개로 줄이면 약 1시간 절약 |
| watermark | 단색, 12×12, 오른쪽 아래 | **미정** (제안서는 8×8) |
| α | {0.3, 0.5} 중 gate ≥ 0.8이고 clean 하락 ≤ 2점인 가장 큰 값 | **미정** (옛 설계는 가장 작은 값) |
| pc | 대상 class 학습 사진 전부에 watermark | **미정** (정의 확인 필요) |
| 사진 | 대상 class test 1000장 전부. 학습 train 45000장 + 검증 5000장 분리 | 제안 |
| method | Integrated Gradients, Guided Backprop, Saliency, Grad-CAM + random(대조군) | 제안. Guided Backprop은 정확성 테스트 필요 |
| k 눈금 | 1~30 매 1%, 35, 40, 45, 50, 60, 80, 99 | 제안 |
| σ, noise seed | 0.01(주, seed 3개), 0.1(보조, seed 1개). 판정은 σ마다 따로 | 제안 |
| exposure 기준 | leaked part 전체 크기를 noise와 비교(전체 기준 ≥ 3)하는 방식이 후보. 칸당 비교는 noise가 클 때 탈락이 많음 | **미정** (GLOSSARY의 exposure 정의도 바뀜) |
| 허용 폭 Δ_s | 0.03 고정 | **미정** (GLOSSARY의 equivalence bound 정의가 바뀜) |
| 구간 | 모델과 사진을 독립으로 다시 뽑는 bootstrap, B = 5000. 동등은 90%, 차이는 95%, 쌍 6개에 Holm | 제안 |
| IG | baseline 0(정규화 공간), 64 step. 검증 100장에서 completeness 오차 중앙값 ≤ 5%가 아니면 128 step | 제안 |
| 지운 개수, 동점 | `int(1024·k/100)`, 사진마다 고정 seed로 동점 처리 | 제안 |
| 헤드룸 | counterfactual 정확도 평균이 0.9 이하 | 제안 |

## 4. 지표와 판정 규칙

### 4.1 개정안 (제안, 새 순서용)

Step 8과 Step 9가 쓰는 정의와 판정입니다. 아래 4.0절은 옛 순서용이라 승인되면 이 절로 바꿉니다.

정의는 다음과 같습니다.

- **response** e_j: method j가 **자기 자신의 exposure 점**(watermark를 일부만 지우고 leaked part가 noise보다 큰 k)에서, actual imputation 정답 − counterfactual imputation 정답을 모델과 사진에 대해 평균한 값. 같은 erased region, 같은 ε로 짝지어 비교합니다. 평균을 넓은 구간으로 내지 않아서 희석되지 않습니다.
- **differential**: method 쌍마다 e의 차이. 6쌍에 Holm 보정을 합니다.
- **순위 여유** r_ab: ROAD 요약 점수(잠근 구간 W\* 안 k의 평균 정답률, 낮을수록 충실)에서, counterfactual imputation으로 a가 앞서는 쌍의 격차에 두 method의 점수 변화 차이를 더한 값. 0보다 작으면 leaked part가 그 쌍의 순위를 뒤집은 것입니다. 연속값이라 쌍 6개의 1/6 눈금 문제가 없습니다. W\* 평균이라 희석은 남습니다. ROAD 요약이 실제로 보는 값이기 때문입니다.
- **reference order 일치 여유** q: ranking과 watermark 위치로 coverage 곡선 평균을 만들어 reference order를 정하고, 해상된 쌍(coverage 평균 차이 ≥ 0.05이고 95% 구간이 0 밖)만 모아 counterfactual 일치도 − actual 일치도를 낸 값. 0보다 크면 leaked part가 정답 순서와의 일치를 깎은 것입니다.
- **e_ceil**: watermark를 가장 먼저 지우는 ranking(최대 exposure)에서의 e. response의 상한을 재는 장치입니다.
- **λ 용량-반응**: leaked part를 0.5배, 1배, 2배로 더했을 때 e가 단조로 커지는지. 방향은 Step 6에서 미리 예측해 잠급니다.
- **구간**: 5절의 구간 규칙(모델과 사진을 독립으로 다시 뽑는 bootstrap)을 씁니다. 모든 판정은 σ마다 따로 냅니다.

판정은 위에서부터 처음 맞는 행입니다.

| 순서 | 조건 | 판정 | 말할 수 있는 것 |
|---|---|---|---|
| 0 | 헤드룸 < 0.10, 또는 W\* < 8점, 또는 gate 미달 | 판정 불가 (설계 미충족) | 어디가 걸렸는지만 |
| 1 | e_ceil의 90% 구간 ⊂ [−Δ_s, Δ_s] | 최대 exposure에서도 response가 없다 | 귀무 결과. 상한 Δ_s |
| 2 | e_ceil의 95% 하한 > 0이고 풀링한 e의 90% 구간 ⊂ [−Δ_s, Δ_s] | 있지만 실제 method에서는 무시할 만하다 | 존재는 확인, 실제 method의 구간에서는 작음 |
| 3 | 풀링한 e의 95% 하한 > 0이고 6쌍 e 차이의 90% 구간이 모두 ⊂ [−Δ_s, Δ_s] | 있지만 method마다 같다 | 점수는 편향되지만 순위는 유지 |
| 4 | 한 쌍 이상에서 e 차이의 95% 구간이 0 밖(Holm)이고, 6쌍 모두 r의 95% 하한 > 0 | method마다 다르지만 순위는 안전하다 | differential은 양성, 순위 반전 없음 |
| 5 | 한 쌍 이상에서 r의 95% 상한 < 0 (Holm) | ROAD 순위가 leaked part로 바뀐다 | q의 95% 하한 > 0이면 정답 순서에서도 멀어짐. 아니면 바뀌지만 어느 쪽이 맞는지는 모름 |
| 6 | 위 어느 것도 아님 | 판정 불가 | 어느 구간이 걸렸는지 적음 |

모든 행은 negative control model의 e 풀링 90% 구간이 ±Δ_s 안일 때만 확정합니다. 아니면 "해석 보류"를 붙입니다. 잠그는 시점에 counterfactual 점수의 모델 간 표준편차가 Δ_s보다 크면 1~3행은 "해석 불가"로 적습니다.

제안서 3절의 반증 조건은 판정과 함께 따로 보고합니다. 조건 (가)는 판정이 1~3행이면 가설을 지지하지 않는다는 것이고, 조건 (나)는 순위가 안 바뀐다는 것입니다. 옛 D와 Δ_rank는 쓰지 않습니다. D는 눈금이 거칠고, Δ_rank는 method 간 격차가 seed 변동보다 크면 0이 되어 조건 (나)를 발동시킬 수 없기 때문입니다.

주 조건(pc=100%) 결과를 다른 조건으로 일반화하지 않습니다.

### 4.0 현행 (옛 순서용, 개정 전)


정의(제안, Step 0a에서 확정):

- **ROAD 점수** s_m: method m의 MoRF 정답 정확도를 k ∈ {5, 7, …, 49}%에서 평균한 값. 낮을수록 충실합니다. 순위는 s_m 오름차순입니다.
- **누출 효과** e_m = s_m(baseline) − s_m(leak-free). 같은 mask와 같은 noise로 짝지은 사진 단위 차이를 평균합니다. 정답 class 확률 차이는 보조로 냅니다.
- **순위 차이** D(A, B): random을 뺀 4개 method의 6개 쌍 중 A와 B에서 순서가 반대인 쌍의 비율입니다. 점수가 정확히 같은 쌍은 0.5로 셉니다.
  - D_leak = noise seed마다 D(baseline, leak-free)를 구한 평균.
  - D_floor = 서로 다른 noise seed 쌍마다 D(leak-free, leak-free)를 구한 평균.
- **역전 여유** r_mn = sign(g_mn) · (s_m − s_n)(baseline). 여기서 g_mn = s_m − s_n(leak-free)입니다. r_mn < 0이면 누출이 그 쌍의 순서를 뒤집은 것입니다. 이는 누출 효과 차이가 점수 차이보다 크고 방향이 반대라는 뜻이기도 합니다.
- **허용 범위**:
  - Δ_s = 주 조건 모델의 leak-free s_m에 대해, method별 학습 seed 표준편차를 구한 뒤 그 중앙값.
  - Δ_rank = leak-free 순위의 D를 학습 seed 쌍마다 구한 뒤 그 중앙값.
- **구간**: 위계적 bootstrap(학습 seed → 사진, B = 5000). 동등성은 90% 구간이 ±Δ 안에 드는지로 봅니다. 차이는 95% 구간이 0 밖인지로 보고, 6개 쌍에 Holm 보정을 합니다.

판정(Step 15)은 위에서부터 처음 맞는 행입니다.

| 순서 | 조건 | 판정 |
|---|---|---|
| 1 | 모든 m에서 e_m의 90% 구간 ⊂ [−Δ_s, Δ_s] | 채움 누출이 없다 |
| 2 | 6개 쌍 모두 e_m − e_n의 90% 구간 ⊂ [−Δ_s, Δ_s] | 있지만 method마다 같다 |
| 3 | 한 쌍 이상에서 e_m − e_n의 95% 구간이 0 밖이고, 6개 쌍 모두 r_mn의 95% 구간 하한 > 0 | method마다 다르지만 점수 차이보다 작다 |
| 4 | 한 쌍 이상에서 r_mn의 95% 구간 상한 < 0이고, D_leak − D_floor의 95% 구간 하한 > 0 | ROAD 순위를 그대로 믿기 어렵다 |
| 5 | 위 어느 것도 아님 | 판정 불가. 어느 구간이 걸렸는지 적음 |

제안서 3절의 반증 조건은 판정과 함께 따로 보고합니다.

- (가) 판정이 1행 또는 2행이면 가설을 지지하지 않습니다.
- (나) D_leak의 95% 구간 상한이 Δ_rank보다 작으면 가설을 지지하지 않습니다.

주 조건(pc=100%) 결과를 다른 조건으로 일반화하지 않습니다. 범위는 Step 14 결과가 있을 때만 넓힙니다.

## 5. 실험 설정

> **개정 중.** 아래 표는 옛 설계의 값입니다. 새 순서의 값은 3절 끝의 "수치 요약 (제안)"에 있고, 둘이 다르면 3절이 제안입니다. 승인되면 이 표를 3절 기준으로 고치고 `configs/prereg.yaml`이 단일 기준이 됩니다.

"출처"는 제안서·Quantus·논문에서 온 값, "제안"은 승인 전 초안, "미정"은 아직 값이 없는 칸, "Step 4"는 Step 4가 정해 Step 0b에 기록하는 칸입니다. 확정 뒤에는 `configs/prereg.yaml`이 단일 기준이 되고, 이 표는 그 파일을 가리키도록 바꿉니다.

| 항목 | 값 | 상태 |
|---|---|---|
| 데이터 | CIFAR-10 | 출처: 제안서 5절 |
| 모델 | ResNet-18, SGD, 초기 lr 0.01 | 출처: 제안서 5절 |
| ResNet-18 변형 | 원형(7×7 stem, maxpool)이면 32×32에서 layer4가 1×1이고, CIFAR 변형(3×3 stem, maxpool 없음)이면 4×4 | **미정** |
| epoch, batch, schedule, 증강 | — | Step 4 |
| 대상 class | 1개, 실행 전 고정 | 제안 |
| 무늬 | 알파 블렌딩 `x′ = (1−α)x + αp`, 영역 R | 출처: 제안서 7절 |
| 무늬 크기, 위치 | 8×8, 오른쪽 아래 | 제안 |
| α | {0.2, 0.3, 0.5} 중 Step 4 기준을 넘는 최소값 | Step 4 |
| pc | 100% | 출처: 제안서 7절 |
| gate | 무늬 제거(x′ → x) 시 예측이 바뀌는 비율. 주 조건 ≥ 0.8, 대조군 ≤ 0.1 | 제안 |
| 학습 seed | 주 조건 5 + 음성 대조군 5 | 제안 |
| noise σ | 0.01 (주), 0.1 (보조) | 출처: Quantus 기본값, ROAD 논문, 제안서 6절. 주/보조 구분은 제안 |
| noise seed | (모델, 사진, mask)마다 5개, 두 채움이 공유 | 제안 |
| 채움 dtype | float64로 계산·저장, 모델 입력만 float32 | 제안 (2절의 dtype 동작 때문) |
| NLI 이웃 가중치 | 직접 이웃 1/6, 대각 1/12 | 출처: Quantus 코드 |
| 사진 수 n | 대상 class test 500장 | 제안 |
| k 목록 | 곡선 1, 3, …, 99% / 요약 5–49% 평균 | 곡선은 출처(Quantus 기본), 요약은 제안 |
| 지운 개수 | Quantus `int(1024·k/100)` vs vault 노트 `round(1024·k/100)` | **미정** |
| 지도 채널 합 | 절댓값 합 (주), 부호 유지 합 (보조), Grad-CAM은 그대로 | 제안 |
| 동점 처리 | 사진마다 고정 seed tie-break (Quantus는 없음) | 제안 |
| IG baseline, step 수 | — | **미정** |
| 지표, 허용 범위, 구간, 판정 | 4절 | 제안 |

## 6. 열린 문제

새 순서에서 팀이 정해야 하는 것은 다음과 같습니다.

- **pc의 정의.** 값(100%)과 출처(제안서 7절)만 있고 정의가 문서에 없습니다. 제안서 원문이 저장소에 없어서 확인하지 못했습니다.
- **exposure 기준.** leaked part 전체 크기를 noise와 비교할지, 칸당으로 비교할지. noise가 큰 조건(σ=0.1)에서 둘이 갈립니다. 고양이 한 장에서는 전체 기준이 더 맞아 보였으나 실제 CIFAR 200장으로 Step 2에서 확인해야 합니다.
- **watermark 크기와 α 규칙.** 12×12, 가장 큰 통과 α는 옛 설계(8×8, 가장 작은 α)와 다릅니다.
- **허용 폭 Δ_s의 정의.** 고정 0.03은 가정한 변동 성분에서 나온 값입니다. 가정이 틀리면 의미가 약해집니다. GLOSSARY의 equivalence bound 정의가 바뀝니다.
- **모델 수와 epoch.** 12개, 15 epoch이 gate를 넘는지는 Step 3에서 처음 압니다. 부족하면 30 epoch 전체 재학습이 약 9시간 더 듭니다.
- **Guided Backprop의 정확성 테스트.** 없으면 4개 method를 유지하기 어렵습니다.
- **`AGENTS.md`와 `tests/test_invariants.py`의 Step 번호.** 옛 Step 10을 가리키므로 승인 뒤에 Step 7로 바꿔야 합니다.

이전부터 열려 있던 것은 다음과 같습니다. 여기 적힌 Step 번호와 파일 이름은 옛 순서 기준입니다.

- **파일럿 산출물 위치.** vault 노트가 가리키는 `~/.dori/research/road-pilot/`(Step 3의 `p100_s0.pt` 포함)가 2026-11-02 기준 강동규 컴퓨터에 없습니다.
- **Quantus와 공식 구현 비교**(Step 1)는 아직 하지 않았습니다.
- **Captum 지도의 정확성 테스트**(특히 Guided Backprop)를 하지 않았습니다.
- **GPU 환경과 큰 파일 저장소**(`s05_models/`, `s07_fills/`)가 정해지지 않았습니다.

## 7. vault 노트와 다른 점

| 항목 | vault 노트 | 이 문서 |
|---|---|---|
| 지운 개수 | `round(1024·k/100)`. "Quantus ROAD도 이름표대로 지운다"고 적음 | Quantus는 `int` 내림이라 k=3%에서 30 대 31로 갈림. 미정 |
| Quantus ROAD 클래스 | 파일럿 어댑터로 사용 | RGB에서 실패하고 첫 배치만 집계하므로 쓰지 않음 |
| 항등식 | 오차 < 1e-9, dtype 언급 없음 | float64에서만 성립. 채움을 float64로 계산·저장 |
| Step 7 출력 | z′와 z를 저장 | z와 L(δ)만 저장. z′는 Step 10 안에서 조립 |
| Step 9 잠금 | 커밋과 sha256 확인 | 태그 `delta-lock`의 blob과 비교 |
| Step 0 | 한 단계 | 0a(학습 전)와 0b(Step 4 뒤)로 나눔 |
| 판정 | 4갈래 서술 | 정의(D, D_floor, r, Δ_rank)와 판정 불가 행을 추가 |
