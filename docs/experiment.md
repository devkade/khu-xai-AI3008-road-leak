# 실험 순서와 설정

> 상태: **초안, 숫자 승인 전.** Step 0a가 끝나 `prereg-v1` 태그가 붙기 전에는 Step 5(학습)를 시작하지 않습니다.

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

## 3. 실험 순서

WP는 한 사람이 끝까지 책임지는 작업 묶음입니다. 출력은 모두 `out/`에 씁니다.

| Step | WP | 할 일 | 입력 → 출력 | 통과 조건 | 실패 시 |
|---|---|---|---|---|---|
| 0a | WP0 | 학습 결과가 필요 없는 5절 값 확정, 코드 커밋 해시 기록 | → `configs/prereg.yaml`, 태그 `prereg-v1` | 5절의 "Step 4" 표시 칸 외에 빈 칸 없음 | 빈 칸을 정하는 절차를 먼저 실행 |
| 0b | WP0 | Step 4가 정한 학습 설정과 α를 기록 | Step 4 → `prereg.yaml`, 태그 `prereg-v2` | 빈 칸 없음 | Step 4로 돌아감 |
| 1 | WP1 | 측정기 점검: 1절 분해, float64 항등식, 지운 개수, Quantus와 공식 구현(`tleemann/road_evaluation`) 비교 | → `s01_identity.json`, `s01_impl_compare.json` | 항등식 < 1e-9 (float64), 구현 차이 < 1e-6, 개수 일치 | 이후 단계 시작 안 함. 원인(seed, 채널, 인덱스, dtype)을 하나씩 분리 |
| 2 | WP2 | F1: 모델 없이 누출 SNR = ‖L(δ)‖² / (|M|·σ²) | Step 1 → `s02_*` | σ=0.01, R 부분 덮임 k 구간에서 중앙값 SNR ≥ 1 | 무늬를 12×12나 더 큰 α로 1회 재시도. 그래도 실패하면 학습 전에 질문을 "누출 상한 측정"으로 바꿀지 결정 |
| 3 | WP2 | F2: 무늬 의존 모델이 누출에 반응하는지 | Step 1 + 무늬 의존 모델 → `s03_*` | 한 k 이상에서 정답률 차이 95% 구간이 0 밖 | SNR이 크면 α를 올려 1회 재시도. SNR이 작으면 Step 2 실패 처리 |
| 4 | WP3 | 무늬 함수, α 후보 {0.2, 0.3, 0.5} 짧은 학습 | Step 0a → `s04_alpha_choice.json`, 무늬 p | gate 통과 + clean 정확도 하락 ≤ 2점인 최소 α | 모두 실패하면 무늬 12×12로 1회 반복 |
| 5 | WP4 | 주 조건 5개, 음성 대조군 5개 학습과 gate | Step 0b → `s05_models/`, `s05_gate.json` | 주 조건 gate ≥ 0.8, 대조군 ≤ 0.1. 각 5개 중 3개 이상 통과 | 통과한 모델만 씀. 3개 미만이면 설정을 바꿔 **전체** 재학습. 일부만 골라 쓰지 않음 |
| 6 | WP5 | 지도 생성 (4 method + random) | Step 5 → `s06_maps/` | 재생성 해시 일치, random detection ≈ 무늬 면적 비율 | 난수 고정이 새는 곳을 찾음 |
| 7 | WP6 | mask, 풀이 L(x)와 L(δ) (각 1회, noise와 무관), ε 저장, z 조립. **z′를 만들지 않고 모델 추론도 하지 않음** | Step 1, 6 → `s07_fills/` (mask, ε seed, L(x), L(δ), z, float64) | 남긴 자리에서 z = x′, 표본에서 L(x)+L(δ)와 L(x′)의 차이 < 1e-9, 개수 일치 | Step 1로 돌아감 |
| 8 | WP7 | z만 모델에 넣어 leak-free 점수 | Step 7 → `s08_scores_leakfree.parquet` | 행 수 = 모델 × noise seed × method × k × 사진 | 빠진 단위를 다시 계산. 결측을 평균에서 빼지 않음 |
| 9 | WP8 | leak-free만으로 Δ 계산(5절), 커밋, 태그 `delta-lock` | Step 8 → `s09_equivalence_bound.json` | 태그가 원격에 push됨 | 통과 모델 3개 미만이면 모델을 더 학습해 Step 6부터 |
| 10 | WP7 | 눈가림 해제 검사 뒤 z′ = z + L(δ) 조립과 점수 | Step 7, 9 → `s10_scores_baseline.parquet` | 행 수가 Step 8과 같음, 표본에서 z′가 Quantus NLI(x′, 같은 seed)와 같음 | 검사 실패면 멈춤 |
| 11 | WP9 | noise 바닥 D_floor, 음성 대조군, 용량-반응 | Step 8, 10 → `s11_controls.json` | 대조군 누출 효과 90% 구간 ±Δ_s 안, α와 누출 효과의 순위상관 > 0 | Step 12를 "해석 보류"로 표시하고 숫자는 그대로 냄 |
| 12 | WP9 | 누출 효과, 위계적 bootstrap, D, 역전 여유 r | Step 8–11 → `s12_*` | 모든 칸에 신뢰구간, parquet에서 재계산됨 | 분석 코드를 고침. 숫자를 손으로 옮기지 않음 |
| 13 | WP10 | ‖L(δ)‖/‖δ‖와 누출 효과의 Spearman | Step 7, 12 → `s13_aux_link.json` | 기록 (양수 기대) | 보조 지표를 원인 설명에 쓰지 않음 |
| 14 | WP10 | stress: 한 번에 한 변수 (σ → pc → 위치 → 크기 → k) | → `s14_stress_<변수>.json` | 주 결과와 방향이 같은지 기록 | 시간이 없으면 σ와 pc까지만 하고 나머지는 "안 함"으로 적음 |
| 15 | WP11 | 4절 판정, 계획과 실제 차이 기록 | Step 12 → 보고서 | 판정이 4절 규칙으로만 정해짐 | 판정 불가면 그대로 적음 |

의존 관계:

- 임계 경로는 0a → 4 → 0b → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12 → 15입니다.
- Step 1–2는 Step 4–5와 병렬입니다.
- Step 3은 파일럿 모델(`p100_s0.pt`)을 찾으면 병렬이고, 찾지 못하면 Step 4의 α 후보 모델을 기다립니다(6절).

### 눈가림

baseline 점수는 Δ가 잠긴 뒤에만 존재해야 합니다. 이것을 구조로 지킵니다.

1. Step 7은 z′를 저장하지 않습니다. baseline 이미지는 Step 10 코드 안에서만 만들어집니다.
2. Step 9는 `s09`를 커밋하고 태그 `delta-lock`을 붙여 push합니다.
3. Step 10 코드는 시작할 때 다음을 확인하고, 하나라도 어긋나면 멈춥니다.
   - 태그 `delta-lock`이 있는지.
   - `git show delta-lock:out/s09_equivalence_bound.json`이 작업 트리의 파일과 같은지.
   - 작업 트리에 커밋되지 않은 변경이 없는지.
   - Δ는 태그에 들어 있는 내용에서만 읽습니다.
4. WP7(Step 10 실행)과 WP8(Δ 잠금)은 다른 사람이 맡습니다.

남는 구멍: Step 7 출력에서 z + L(δ)를 손으로 계산하는 것은 막을 수 없습니다. 이 부분은 `AGENTS.md`의 규칙으로 지킵니다.

## 4. 지표와 판정 규칙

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
