# 실험 순서와 설정

> 상태: **초안, 팀 승인 전.** `prereg-v1` 태그가 붙기 전에는 Step 3(파일럿 학습)과 Step 4(본 학습)를 시작하지 않습니다. 5절의 값은 **출처**(제안서, 논문, Quantus에서 온 값), **제안**(승인 전 초안), **미정**(팀이 정해야 하는 칸)으로 표시합니다. 3.3절 같은 설명 표는 근거를 **(확인됨)**(테스트, 논문, 제안서가 있는 것), **(해석)**(모델 없이 추론한 것), **(제안)**으로 표시합니다.

- 제안서: [proposal/XAI_Project_Proposal_v0.0.2.pdf](proposal/XAI_Project_Proposal_v0.0.2.pdf)
- 이름의 기준은 [GLOSSARY.md](../GLOSSARY.md)이고, 설계가 왜 이 모양인지는 [logic.md](logic.md)에 있습니다. 실행 기준은 이 문서입니다.

## 1. 질문과 측정 원리

ROAD의 NLI 채움은 kept region에 남은 watermark 정보를 erased region으로 번지게 합니까(residual)? 그 때문에 ROAD 점수와 method order가 바뀝니까? 바뀐다면 원인이 leaked part입니까?

기호는 이 절과 2절에서만 씁니다. x는 clean image, x′는 shortcut image입니다. 주 조건에서는 shortcut이 watermark라서 x′ = (1−α)x + αp(α는 watermark를 섞는 세기, p는 watermark 색), δ = x′ − x, M은 erased region, L_M(·)은 noise 없는 NLI 풀이(선형), ε는 저장된 noise, σ는 noise 크기입니다.

| 채움 | erased region | kept region |
|---|---|---|
| counterfactual imputation z_cf | L_M(x) + σε | x′ |
| actual imputation z_act | L_M(x′) + σε = L_M(x) + L_M(δ) + σε | x′ |

그래서 z_act = z_cf + L_M(δ)이고, L_M(δ)가 leaked part입니다. actual imputation은 Quantus NLI를 x′에 같은 noise로 적용한 것과 같습니다(`tests/test_env.py`가 이 분해를 확인합니다). leaked part scale s는 z_cf + s·L_M(δ)에 곱하는 배수입니다. s=0이 counterfactual imputation이고 s=1이 actual imputation입니다.

## 2. 구현 방침

### Quantus를 쓰는 범위

제안서 6절은 Quantus ROAD를 기준 구현으로 삼습니다. Quantus 0.6.0을 실행해 확인한 결과, NLI 함수는 Quantus를 쓰고 ROAD 루프는 직접 짭니다. 아래 동작은 모두 `tests/test_env.py`가 고정합니다. `test_quantus_defect_*`가 실패하기 시작하면 Quantus가 결함을 고친 것이므로 이 절을 고칩니다.

| Quantus 0.6.0의 동작 | 우리 처리 |
|---|---|
| `noisy_linear_imputation(arr, idx, noise)`는 풀이 뒤에 `noise * np.random.randn(C, len(idx))`를 더함. seed 인자 없음 | `noise=0`으로 풀이만 얻고, ε는 우리 seed로 뽑아 저장함. Quantus에 같은 seed를 준 결과와 1e-12 안에서 같음 |
| 풀이 결과를 **입력 배열의 dtype**으로 씀. float32 입력이면 L_M(x′) − L_M(x)와 L_M(δ)의 차이가 약 6e-8 | **채움은 float64로 계산하고 저장**함. 모델에 넣을 때만 float32로 바꿈. 항등식 기준 1e-9는 float64에서만 씀 |
| `quantus.ROAD`는 RGB 입력에서 attribution map의 shape과 무관하게 `IndexError`로 실패함 (attribution map의 인덱스는 C·H·W, NLI는 H·W 픽셀) | `quantus.ROAD` 클래스는 쓰지 않음 |
| `quantus.ROAD`는 1채널에서는 돌지만 **첫 배치만 평균**함. batch_size를 바꾸면 점수가 조용히 바뀜 | 같은 이유. "Quantus ROAD로 낸 숫자"를 인용하지 않음 |
| `perturb_func`은 `arr`와 `indices`만 받음 | counterfactual imputation을 끼워 넣을 수 없어 루프를 직접 짬 |
| 지울 개수 `int(1024·k/100)` (내림), 동점 처리 없음 `argsort(-a)` | 5절의 지운 개수와 동점 처리 |

### 설명 method

직접 구현하지 않고 Captum을 씁니다(`quantus[captum]`으로 설치). 아래 shape은 `tests/test_env.py`가 torchvision `resnet18`로 확인합니다. attribution map이 맞는 값인지(정확성)는 아직 확인하지 않았습니다.

| method | Captum | 정해야 할 것 |
|---|---|---|
| Integrated Gradients | `IntegratedGradients` | `baselines` 인자와 step 수 (5절) |
| Guided Backprop | `GuidedBackprop` | 재사용 ReLU 모듈이 있는 모델에서 hook이 맞게 걸리는지 정확성 테스트 |
| Saliency | `Saliency` | 절댓값을 Captum 인자와 우리 채널 합 규칙 중 한 곳에서만 처리 |
| Grad-CAM | `LayerGradCam` + `LayerAttribution.interpolate` | torchvision `resnet18` 원형이면 32×32에서 layer4의 attribution map이 1×1 (5절) |
| random ranking | 직접 (seed 고정 균등 난수) | 대조군 |

## 3. 실험 순서

순서의 원리는 세 가지입니다. 싼 확인부터 합니다. 모델에 넣는 입력은 단계마다 허용된 것만 씁니다. 어느 단계에서 멈춰도 보고할 결과가 있습니다. WP는 한 사람이 끝까지 책임지는 작업 묶음이고 배정은 팀이 확인합니다. 번호는 이전 작업 묶음의 것을 이어 써서 WP6과 WP10이 비어 있습니다. 출력은 모두 실행 폴더 `out/run-001/`에 씁니다(다시 낼 때는 `run-002`). 파일 이름은 단계 번호가 아니라 내용으로 붙입니다. 숫자는 5절을 봅니다.

**run별 태그 (확인됨: 구현·임시 저장소 검증).** Step 0 명령 `step0_prepare --run`에 사용할 run 이름을 지정합니다. 이름을 자동 할당하는 `Run.new(repo, scoped_tags=True)`도 같은 형식의 기록을 씁니다. `out/<run>/registration.json`은 `prereg-v1`, `prereg-v2`, `delta-lock`의 실제 태그 이름을 기록합니다. 예를 들어 `run-002`는 `runs/run-002/prereg-v1`, `runs/run-002/prereg-v2`, `runs/run-002/delta-lock`을 씁니다. 각 단계에서는 `run.tag_ref("prereg-v1")`처럼 이름을 얻어 커밋에 태그를 붙입니다. 이 문서의 단계 이름은 그대로이고, 값은 해당 run의 태그에서만 읽습니다. `registration.json`도 Step 0에서 커밋하고 `prereg-v1`에 포함하며 이후 바꾸지 않습니다. 기존 파일이 없는 run은 종전의 전역 태그를 읽습니다. 조건을 바꾸려고 기존 태그를 옮기지 않습니다. CI는 run별 `delta-lock`도 해당 태그 안의 검사기로 확인합니다.

### 3.1 단계

| Step | WP | 할 일 | 입력 → 출력 | 통과 조건 | 실패 시 말할 수 있는 것 |
|---|---|---|---|---|---|
| 0 | WP0 | 학습 전에 정할 수 있는 값을 기록하고 코드 커밋 해시를 적음. α처럼 파일럿이 정하는 값은 5절의 "정하는 곳"에 Step 3으로 적고 빈 칸으로 둠. Step 2와 Step 3의 재시도 규칙도 여기서 적음 | → `configs/prereg.yaml`, 태그 `prereg-v1` | 5절의 모든 칸에 값이 있거나, 값을 정하는 규칙과 정하는 Step이 적혀 있음 | 빈 칸을 정하는 규칙을 먼저 씀 |
| 1 | WP1 | 측정기 점검. 두 채움의 분해 항등식(float64), 지운 개수, **leaked part가 0일 때 두 채움이 비트 단위로 같은지**, Quantus와 공식 구현(`tleemann/road_evaluation`) 비교 | → `checks/identity.json`, `checks/impl-compare.json` | 항등식 < 1e-9 (float64), 구현 차이 < 1e-6, 개수 일치, leaked part 0에서 완전 일치 | Step 3 이후를 시작하지 않음. 원인(seed, 채널, 인덱스, dtype)을 하나씩 분리 |
| 2 | WP2 | **사전 확인 1 (모델 없음).** 검증 사진 200장, watermark 크기 후보 {8, 12, 16}으로 watermark가 일부만 지워지는 k의 수, exposure인 k의 수(leaked part가 noise보다 큰 k. watermark 바로 옆만 지운 경우도 셈), leaked part의 크기를 계산해 크기 규칙으로 값을 정함. watermark 칸을 가장 먼저 지우는 ranking, watermark 바로 옆 칸을 가장 먼저 지우는 ranking, random ranking을 비교 | Step 0 → `checks/exposure.json` | 선택한 크기에서, watermark 칸을 가장 먼저 지우는 ranking의 exposure인 k가 1% 눈금에서 10개 이상 | "이 조건에서 leaked part는 noise보다 작다." noise보다 작은 leaked part도 모델 반응을 만들 수 있으므로 이 결과만으로 "측정할 수 없다"고 쓰지 않고, Step 3에서 번진 양을 먼저 확인함. 그래도 부족하면 16×16과 α 0.5로 1회 재시도. 그래도 실패하면 질문을 "측정 가능한 조건의 상한"으로 바꿀지 팀이 결정 |
| 3 | WP3 | **사전 확인 2 (파일럿 3개, 40 epoch에 MPS 기준 약 2.2시간).** α 0.3과 0.5 파일럿 각 1개와 negative control model(watermark 없이, pc=0%) 1개를 학습. 검증 사진에서 5절의 α 규칙으로 α를 고름. 고른 파일럿으로 attribution map 4종과 random ranking을 만들어 coverage를 재고, counterfactual imputation의 정답 class 확률을 noise seed 1로 k마다 재서 확률 조건의 임계값(0.1과 0.9)을 적용하고, **summary range의 k 목록을 여기서 정해 `prereg-v2`에 고정**. 본 모델 결과로는 다시 고르지 않음. IG 검사. **actual imputation은 모델에 넣지 않음** | Step 0, 2 → `pilot/`, `configs/prereg.yaml` 갱신, 태그 `prereg-v2` | α 규칙 충족, 고정한 summary range가 k 8개 이상, 순서가 확실한 쌍의 최소 개수 N 확정, attribution map 재생성 해시 일치, random ranking보다 점수가 낮은 method가 1개 이상 | "summary range가 k 8개 미만이라 ROAD 요약에서 residual이 response로 이어질 길이 닫혀 있다." 크기를 16×16으로 바꿔 1회 재시도. 순서가 확실한 쌍이 적으면 method의 점수 차이가 작아 판정 2 이상은 나오기 어렵다고 적음. 0개면 Step 3을 멈추고 팀에 알림(#50). attribution map이나 ROAD 루프가 의심되면 코드를 점검. 파일럿은 본 분석에서 빼고 허용 목록에 `pilot_*`로 이름을 올림 |
| 4 | WP4 | 주 조건 모델 12개와 negative control model(watermark 없이, pc=0%) 4개를 학습하고 gate를 잼. 한 번에 한 프로세스, epoch마다 체크포인트 | Step 0, 3 → `models/`, `models/gate.json` | 주 조건 gate ≥ 0.8 통과 ≥ 8개. negative control model의 gate ≤ 0.05 통과 ≥ 3개(gate의 정의는 역할마다 다름, 5절) | 통과한 모델은 전부 씀. 부족하면 설정을 바꿔 **전체** 재학습 1회. 바꿀 설정은 재학습 전에 팀이 정해 새 run으로 기록(기본이 이미 40 epoch이라 예전의 "30 epoch 재학습"은 없앰). 일부만 고르지 않음. 그래도 부족하면 "이 설정으로는 watermark에 의존하는 모델을 안정적으로 만들 수 없다"를 보고 |
| 5 | WP5 | 통과한 모델마다 attribution map 4종과 random ranking을 만들고 coverage, exposure인 k, reference order를 계산. **counterfactual imputation만** 모델에 넣어 정답 class 확률과 정답 여부를 저장. 채움은 저장하지 않고 필요할 때 다시 계산(ε는 seed로 저장). **noise seed 1은 본 모델에서 다시 고른 summary range(보조 분석용) 선정용, 2와 3은 response 측정용.** 판정에 쓰는 summary range는 Step 3에서 고정한 것이고, 본 모델 seed 1의 확률로 그 k 중 0.1~0.9 밖인 칸의 비율을 보고용으로 기록. method 쌍마다 counterfactual imputation의 ROAD 점수 차이와 95% 구간(모델과 사진 bootstrap)을 내고, 구간이 0을 포함하지 않는 쌍(순서가 확실한 쌍)의 목록을 만듦 | Step 3, 4 → `maps/`, `scores/counterfactual/`, `pairs.json` | attribution map 재생성 해시 일치, 행 수 = 모델 × noise seed × ranking × k × 사진, 쌍 목록이 `scores/counterfactual/`에서 다시 계산됨 | 빠진 단위를 다시 계산. 결측을 평균에서 빼지 않음. 고정한 summary range를 본 모델에 맞춰 바꾸지 않음 |
| 6 | WP8 | **잠금.** Step 3에서 고정한 summary range(`prereg-v2`의 값, 해시만 적음), equivalence bound, 통과 모델 목록, 순서가 확실한 쌍 목록(`pairs.json`의 해시), leaked part scale에 따른 방향 예측(response가 scale과 함께 커진다), placebo leaked part의 크기를 맞추는 규칙을 커밋하고 태그 `delta-lock`을 붙여 push | Step 5 → `lock.json` | 태그가 원격에 push되고 태그의 blob이 작업 트리 파일과 같음 | 통과 모델이 8개 미만이면 Step 4로 돌아감 |
| 7 | WP7 | 눈가림 해제 검사 뒤 **actual imputation**을 조립해 점수를 냄. leaked part scale 0.5와 1. 같은 칸에서 **placebo leaked part**를 scale 1로 더한 점수. **negative control model에도 같은 채움과 점수. 지운 칸은 자기 attribution map이 아니라 shortcut-first ranking과 random ranking으로 정해 주 조건 모델과 같은 지운 칸에서 비교하고, exposure인 k도 같은 것을 씀.** noise seed 2와 3, σ=0.01 (scale 0은 Step 5의 counterfactual imputation) | Step 5, 6 → `scores/actual/` | 행 수 = (모델 × noise seed 2·3 × ranking × k × 사진) × 채움 3종(scale 0.5, scale 1, placebo leaked part), 주 조건과 negative control model 각각. 무작위 100행에서 scale 1 채움이 Quantus NLI(shortcut image, 같은 seed)와 1e-9 안에서 같음 | 검사가 실패하면 멈춤 |
| 8 | WP9 | 분석. **세 단계를 leaked part scale에 대해 한 그림으로 냄.** (1) leaked part의 크기 (2) response (3) ROAD 점수와 method order의 변화. 그 위에 method별 response(differential은 보조), order margin, placebo leaked part와 negative control model의 선, noise floor | Step 5–7 → `analysis/`, 핵심 결과 그림 | 모든 칸에 신뢰구간이 있고 parquet에서 다시 계산됨 | 분석 코드를 고침. 숫자를 손으로 옮기지 않음 |
| 9 | WP11 | 4절 판정표로 판정하고 계획과 실제의 차이를 기록 | Step 8 → 보고서 | 판정이 4절 규칙으로만 정해짐 | 판정 불가는 그대로 적음 |

의존 관계는 다음과 같습니다.

- 임계 경로는 0 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9입니다.
- Step 1과 Step 2는 Step 0 뒤에 병렬로 합니다. Step 1이 실패하면 Step 2의 결과도 다시 확인합니다.
- Step 0~2 전에 코드와 초기 설정 변경을 커밋합니다. 같은 run에서 각 단계가 새로 만든 결과는 `prereg-v1` 등록 때 함께 커밋할 수 있습니다. Step 2는 `checks/exposure.json`에 기준 미달도 기록하며, 기준을 충족하지 못하면 실패 코드로 끝납니다.
- Step 1과 Step 2는 사전 등록한 α 후보 중 가장 작은 값을 기본으로 씁니다. Step 2를 다른 후보 α로 다시 시험할 때는 새 run 이름에 `--alpha`를 지정합니다. 기존 `exposure.json`은 해당 실행의 기록으로 유지합니다.
- Step 3은 Step 0, 1, 2가 모두 끝나야 시작합니다. Step 2가 크기를 정하고 Step 1이 계산을 검증하기 때문입니다.

### 3.2 눈가림

actual imputation 점수는 `delta-lock` 뒤에만 존재해야 합니다. 이것을 구조로 지킵니다.

1. Step 5는 actual imputation을 만들지 않고 저장하지 않습니다. actual imputation은 Step 7 코드 안에서만 만들어집니다.
2. Step 6은 `lock.json`을 커밋하고 태그 `delta-lock`을 붙여 push합니다.
3. Step 7 코드는 시작할 때 다음을 확인하고, 하나라도 어긋나면 멈춥니다.
   - 태그 `delta-lock`이 있는지.
   - `git show <해당 run의 delta-lock 태그>:out/<run>/lock.json`이 작업 트리의 파일과 같은지.
   - 작업 트리에 커밋되지 않은 변경이 없는지.
   - 방향 예측, placebo leaked part의 크기 규칙, equivalence bound, 순서가 확실한 쌍 목록은 태그 `delta-lock`에, summary range는 태그 `prereg-v2`에 들어 있는 내용에서만 읽습니다.
4. WP7(Step 7 실행)과 WP8(Step 6 잠금)은 다른 사람이 맡습니다.
5. **허용되는 모델 입력.** Step 3과 Step 5는 shortcut image, clean image, counterfactual imputation만 모델에 넣습니다. leaked part scale이 0이 아닌 채움과 placebo leaked part를 더한 채움은 actual imputation 계열이므로 Step 7 코드 안에서만 만듭니다. 다른 사진의 leaked part를 더해 response를 미리 보는 일도 하지 않습니다. 사실상 actual imputation이기 때문입니다.

**잠금이 덮는 코드.** `lock.json`이 경로 목록과 각 경로의 git 해시를 적고, Step 7 시작 검사가 HEAD에서 다시 계산해 비교합니다. 지금 목록은 `types.py`(지운 칸과 stored noise를 정함), `imputation/`, `scoring/`, `steps/step7/`, `stats.py`(판정이 읽는 구간과 p값), `steps/step9_verdict.py`, `steps/step8_shapes.py`(watermark shape 가설의 판정 규칙, 3.5절), `steps/step7_run.py`와 `run_step7.py`(어떤 모델을 어떤 값으로 돌릴지 정함)입니다. 판정표를 잠그는 이유는 규칙이 결과를 보기 전에 정해져야 하기 때문이고, `provenance/`는 넣지 않습니다. 검사기가 자기 자신을 잠글 수 없어서, 그 약화는 구조가 아니라 과정(Step 6과 7 작성자 분리, CI의 태그 검사, 태그 뒤 diff 리뷰)으로 막습니다. 이 목록 밖의 파일을 태그 뒤에 고치면 검사는 통과하지만 `changed_since_lock`이 바뀐 파일을 보고합니다. **(제안)**

남는 구멍. Step 5 코드가 leaked part를 다시 계산할 수 있으므로, counterfactual imputation에 leaked part를 더해 actual imputation을 손으로 만들어 모델에 넣는 것은 막을 수 없습니다. 이 부분은 `AGENTS.md`의 규칙으로 지킵니다. 그리고 response의 크기는 `delta-lock` 전에 알 수 없습니다. 귀무 결과가 나오면 "측정했고 작다"고 말할 수 있도록 summary range가 k 8개 이상이라는 조건(Step 3)을 판정 0에 걸어 두었습니다.

**비교 입력 (확인됨: 구현·회귀 검증).** Step 7은 모델별 attribution map을 받습니다. 같은 모델의 counterfactual imputation과 actual imputation은 체크포인트, image pair, attribution map, k, tie seed, noise seed, σ가 같아야 합니다. 잠근 counterfactual shard의 키와 전체 manifest를 먼저 확인하고, 하나라도 다르면 actual imputation을 만들기 전에 멈춥니다. 모델과 무관한 ranking을 공유할 때만 같은 map 목록을 여러 모델에 넘깁니다.

### 3.3 설계 근거

각 선택의 이유입니다. 상태의 **(확인됨)**은 테스트, 논문, 제안서, 피드백 원문이 있는 것이고, **(해석)**은 모델 없이 추론한 것이며, **(제안)**은 우리가 고른 방법입니다. 더 긴 설명은 [logic.md](logic.md) 5.6절에 있습니다.

| 선택 | 이유 | 상태 |
|---|---|---|
| 모델 없는 확인(Step 2)과 파일럿(Step 3)을 학습 앞에 둠 | actual imputation은 `delta-lock` 전에 모델에 넣을 수 없어서 response의 크기를 미리 볼 수 없습니다. 그래서 "측정할 수 있는 조건인가"를 싼 계산으로 먼저 확인하고, 아니면 학습 전에 멈춥니다 | 규칙 충돌은 **(확인됨)** ([logic.md](logic.md) 7절 9번). 순서의 효과는 **(제안)** |
| watermark 크기 12×12 | 가장 먼저 지우는 경우에도 watermark가 일부만 지워지는 k가 많아야 leaked part를 잴 수 있습니다. 5절의 k 눈금에서 그런 k는 8×8이 6개, 12×12가 14개, 16×16이 24개(바로 옆 칸부터 지우는 method의 k는 세지 않은 값)이고, 5~49%만 세면 2개, 10개, 20개입니다. 이전 요약 구간(홀수 k 5~49의 23개)에서는 1개, 5개, 10개입니다 | 세 가지 세기 모두 **(확인됨)** (`tests/test_exposure_window.py`). 크기 선택은 **(제안)** |
| response를 정답 class 확률의 변화로 정의 | 제안서 8절의 누출 효과가 정답 class 확률의 차이이고, 교수님 피드백(2026-11-03, 이슈 #14에 옮겨 적음)도 "모델의 예측 확률 변화"를 한 단계로 요구했습니다. 확률은 정답 여부(0 또는 1)보다 작은 변화도 잡습니다 | **(확인됨)** (제안서 8절, 이슈 #14). 확률도 0이나 1 근처에서는 포화합니다 |
| 세 단계를 leaked part scale로 한 그림에 놓음 | 피드백이 leaked part의 크기, 예측 변화, method order 변화의 관계를 하나의 핵심 결과로 보이라고 했습니다. scale 0은 counterfactual imputation이고 scale 1은 기존 ROAD라서 한 축에 둘 다 있습니다 | 요구는 **(확인됨)**. 도구 선택은 **(제안)** |
| placebo leaked part와 negative control model에 같은 채움과 점수 | 피드백은 "method order가 바뀐다"가 아니라 "leaked part가 그 원인인가"를 검증하라고 했습니다. Blücher 외는 occlusion 방식만 바꿔도 순서가 달라진다고 보였으므로, 바뀌는 것만으로는 원인을 말할 수 없습니다. scale을 키울수록 response가 커져도 "지운 자리 근처에 무엇을 더해도 모델 출력이 바뀐다"는 반론이 남고, placebo leaked part가 그 반론을 확인합니다 | 요구와 Blücher의 결과는 **(확인됨)** (논문 본문 일부만 읽음. 정독은 미완료). 대조의 설계는 **(제안)** |
| summary range에 "counterfactual imputation의 정답 class 확률이 중간인 k" 조건을 넣음 | 모델이 watermark로 맞히므로, 남은 watermark가 많은 k에서는 두 imputation 모두 확률이 1에 붙고, 거의 다 지운 k에서는 0에 붙습니다. 거기서는 leaked part가 있어도 차이가 보일 수 없고, 평균에 섞이면 response가 희석됩니다 | **(해석)**. 정답 class 확률 곡선은 측정한 적이 없고 Step 3이 처음 확인합니다 |
| summary range를 파일럿(Step 3)에서 고정하고 본 모델로 다시 고르지 않음 | 본 모델 결과를 보고 평균낼 k를 고르면 고른 범위에 따라 method order가 달라질 수 있습니다. 결과를 보기 전에 정한 k를 쓰면 이 선택 편향이 없습니다. 본 모델에서 다시 고른 범위는 판정 없이 보조 분석으로 내서 두 범위의 차이를 봅니다. 대가는 파일럿 모델 1개의 확률 곡선이 본 모델 12개를 대표해야 한다는 점입니다 | **(해석)**. geon-2의 리뷰 제안. 곡선이 대표하는지는 Step 5의 보고용 비율로 확인 |
| 학습 seed를 12개로 늘려 초기화만 바꿔 반복 | 이 실험이 재는 method order는 초기화 하나로도 뒤집힐 수 있어, 한 번의 학습에서 나온 결론은 "그 초기화에서만"이라는 반론을 막지 못합니다. seed는 초기 가중치와 사진 순서·crop·flip만 바꾸므로 12개는 서로 다른 데이터가 아니라 같은 데이터의 반복입니다. 그래서 표본 단위는 사진 1,000장이고 모델은 bootstrap의 cluster로만 들어갑니다 | 바뀌는 범위는 **(확인됨)** (`training.py`의 `torch.manual_seed(job.seed)`와 `epoch_generator`). 12개라는 수는 5절의 비용·정밀도 절충이며 **(해석)** |
| noise seed를 나눔(1은 본 모델에서 다시 고르는 보조 범위 선정, 2와 3은 response 측정) | 보조 분석에서 같은 칸에서 범위를 고르고 같은 칸에서 재면, 우연히 낮게 나온 칸이 다시 오르는 평균으로의 회귀가 가짜 response를 만듭니다 | **(해석)** |
| 보조 σ=0.1을 핵심 결과 뒤로 미룸 | 피드백이 하나의 shortcut 조건에서 핵심 결과를 먼저 내고 noise 등으로 확장하라고 했습니다. 제안서 6절은 σ 0.01과 0.1을 둘 다 쓴다고 하므로, 핵심 결과는 Quantus 기본값 σ=0.01에 대한 것이 됩니다 | **(확인됨)** (피드백, 제안서 6절) |
| 대조군이 어긋날 때 보수적 기본값만 고정하고 추가 분석은 결과 뒤에 고름 | 어떤 대조군이 어떻게 어긋나는지 모르는 채 해석 전체를 정하면 틀린 규칙이 박힙니다. 그래서 "어긋나면 귀속은 쓰지 않고 관찰까지만"만 고정합니다. 추가 분석은 탐색이고 판정 1로 올리려면 새 사전 등록을 합니다 | 요구는 **(확인됨)** (PR #16 리뷰). 구분은 **(제안)** |
| 반전 판정을 counterfactual 순서가 확실한 쌍으로 한정 | 거의 동점인 쌍은 counterfactual의 부호가 우연이라 order margin의 방향 기준이 흔들립니다. 별도의 동점 범위를 정하려면 결과를 봐야 하므로 이미 계산하는 구간이 0을 포함하는지로 정합니다. 대가는 대상 쌍이 줄 수 있다는 점입니다 | **(해석)**. geon-2의 리뷰 제안(PR #16) |
| negative control model을 pc=0%로 정함 | α 규칙의 기준("negative control model 대비 clean 정확도 하락")이 watermark를 한 번도 안 본 모델을 전제합니다. "watermark를 무관하게 넣음"은 정의를 바꾸고 모델 수와 비율을 새로 정해야 해서, 어긋났을 때의 후속 분석으로 미룹니다. 대가는 비평탄 결과가 애매하다는 점입니다 | 정의는 **(확인됨)** (`GLOSSARY.md`, 5절 α 행). 선택은 **(제안)** |
| 검증 사진 5000장을 train에서 분리하고 Step 2, 3, 4(gate)에서만 씀 | 평가 사진(test)을 보고 크기와 α를 고르면 설정이 test에 맞춰집니다. gate로 통과 모델을 고르는 것도 같은 이유로 test가 아닌 검증 사진에서 합니다. 검증 사진을 이미 α 선택(Step 3)에 썼지만 그때 고른 것은 파일럿 모델이고, gate를 재는 대상은 본 모델이라 영향이 작다고 봅니다 | **(제안)**. 영향이 작다는 것은 **(해석)** |
| watermark 색을 마젠타 (255, 0, 255)로 정함 | `feat/shortcuts` 브랜치의 구현(`shortcuts/watermark.py`)이 기본 색으로 씁니다. 자연 이미지에서 드문 색이라 leaked part가 큰 쪽의 조건이고, 결과는 상한으로 읽습니다 | **(제안)** |
| 채움을 저장하지 않고 다시 계산 | 저장된 leaked part가 있으면 counterfactual imputation에 더해 actual imputation을 손으로 만드는 구멍이 됩니다. 지운 칸의 leaked part만 float64로 저장해도 주 조건 모델 12개 × noise seed 3 × ranking 4~5 × k 39 × 사진 1000장에서 약 33~41GB입니다. 다시 계산하는 데는 x와 δ를 6채널로 쌓아 k 50개를 한 번에 푸는 데 0.10초입니다 | 용량은 **(해석)** (위 조건에서 계산한 추정). 시간은 **(확인됨)** (개발 머신, 저장소 밖 측정). 구멍은 **(해석)** |

### 3.4 확장 (핵심 결과 뒤)

핵심 결과를 낸 뒤에 별도 실행으로 합니다. 사전 등록 값은 이 실행을 하기 전에 정합니다.

- 보조 σ=0.1 (ROAD 논문의 값).
- watermark의 위치와 크기, pc. 주 학습·평가 경로는 `watermark.position`의 네 모서리와 중앙, `watermark.color` 및 크기를 함께 사용하며 coverage도 같은 위치를 읽습니다. pc가 100%가 아닌 조건은 데이터 생성 규칙을 먼저 합의해야 하므로 현재 학습 계획에서 오류로 알립니다. 위치와 크기를 바꾸는 watermark는 `roadleak.extensions.WatermarkShortcut`이고, 오른쪽 아래 정사각형에서는 주 조건의 watermark와 비트 단위로 같습니다(`tests/test_watermark_parity.py`). **(확인됨)**
- 다른 종류의 shortcut. Pixel Lens shortcut(`roadleak.extensions.PixelLensShortcut`, #15)과 체커보드 watermark를 `ShortcutDescriptor.pattern`(`pixel_lens`, `checker`)으로 학습과 점수 코드에 연결했습니다(`tests/test_extension_conditions.py`). **(확인됨)**
- **확장 run 사전 등록.** σ=0.1, α=0.3, 체커보드, Pixel Lens의 네 run과 placebo 종류는 [extension-runs.md](extension-runs.md)에 결과 전에 고정했습니다. 확장 run에서는 판정용 placebo를 초록에서 orth로 **바꿨다**(초록이 실제 leaked part와 반대 방향이라는 모델 없는 계산 때문, extension-runs.md 1절). orth의 기준은 gray에서 단색(초록, 체커보드는 파랑)으로 다시 **바꿨다**(extension-runs.md 8절). 주 조건 run의 설정은 바꾸지 않았습니다. `placebo_size_rule`에 `kinds`가 없으면 지금처럼 초록 하나입니다.
- **일반화 실험 사전 등록.** 되돌아온 몫으로 기존 ROAD의 오차를 결과 전에 예측하는 실험(gen-center, gen-alpha04)은 [generalization-prereg.md](generalization-prereg.md)에 고정했습니다. 예측은 `PREDICT=1`일 때 Step 5와 Step 6 사이에 커밋되어 delta-lock에 들어갑니다 **(제안)**. 체커 칸 크기 run(gen-checker-b2, b4)은 같은 문서 9절에 탐색으로 추가했습니다(`watermark.block`).
- **체커보드 다양성과 CAM 계열.** 승인된 α 0.3의 2·4·9색, 아홉 조각 배치, 모델 재사용 CAM 비교와 중단 규칙은 [checker-cam-prereg.md](checker-cam-prereg.md)에 고정합니다. 새 run의 설정을 **바꿨다**. 기존 등록 run의 설정과 결과는 바꾸지 않습니다.
- leaked part scale 2, 같은 크기의 무작위 방향 성분(더 약한 placebo), watermark를 가장 먼저 지우는 ranking으로 response의 상한을 재는 것.
- watermark를 class와 무관하게 넣어 학습한 대조 모델. pc=0% 대조군이 어긋났을 때만 쓰고, 넣는 비율은 사전 등록에서 정합니다.
- 대조군이 어긋났을 때의 추가 분석 후보. 무엇을 쓸지는 결과를 본 뒤 정하고, 새 사전 등록 뒤 새 run으로 냅니다. 마젠타 watermark를 다른 위치로 옮긴 placebo는 후보에서 뺐습니다. 지운 칸이 진짜 watermark 근처에 있으면 멀리 있는 placebo의 leaked part가 정확히 0이라 크기를 맞출 수 없습니다. placebo 색은 [#71](https://github.com/devkade/khu-xai-AI3008-road-leak/issues/71)에서 정합니다. **(확인됨: 코드 계산)**

### 3.5 watermark shape 실험 (#69)

**문제의식.** run-002의 탐색에서는 같은 양의 watermark를 지워도 method마다 결과가 달랐습니다. 그런데 method마다 watermark를 지우는 속도와 지우는 모양이 함께 달라서, 어느 쪽이 원인인지 가를 수 없었습니다([#69](https://github.com/devkade/khu-xai-AI3008-road-leak/issues/69) 1절). 채움은 지운 칸을 주변 칸으로 채우므로, 지운 모양에 따라 남은 watermark가 되돌아오는 양이 달라질 수 있습니다. **(해석)**

**확인 방법.** watermark 안만 지우고, k마다 지우는 칸 수를 모든 ranking에서 같게 맞춘 뒤 지우는 순서만 바꿉니다. 이런 ranking을 watermark shape이라 부릅니다(GLOSSARY). 예를 들어 k=5%에서는 어느 watermark shape이든 watermark 144칸 중 51칸을 지우고, 사진의 나머지 880칸은 그대로 둡니다. 위 줄부터 지우면 윗부분 네 줄 남짓이 비고, 격자로 지우면 2×2마다 한 칸씩 흩어져 빕니다.

**실험.** 주 실험과 같은 run 안에서, 기존 ranking 옆에 watermark shape 9개를 더 채점합니다. 기존 판정 경로(Step 3, 6, 9)는 바뀌지 않습니다. 모델을 다시 학습하지 않으려고 다른 run의 모델을 인용합니다(`model_source: reuse`, #70).

| 항목 | 값 |
|---|---|
| ranking | `watermark_shapes`의 9개. `wm_guided_backprop`, `wm_grad_cam`, `wm_integrated_gradients`, `wm_saliency`(각 모델의 map에서 watermark 칸만 뽑은 순서), `wm_lattice`, `wm_rows`, `wm_border_first`, `wm_interior_first`, `wm_random` |
| k | 지운 개수가 watermark 칸 수 이하인 k(1~14%). 등록한 k 눈금에서 코드가 고릅니다(`watermark_inside_ks`) |
| 모델 | gate를 통과한 주 조건 모델과 negative control model 전부. negative control model도 9개를 모두 채점하고, `wm_<method>`는 그 모델 자신의 map에서 만듭니다 |
| 채움 | counterfactual imputation(Step 5), leaked part scale 0.5와 1, 초록 placebo leaked part(Step 7). placebo는 주 실험과 같고, 판정에는 쓰지 않고 기록만 합니다(#71) |
| noise seed | 2, 3 (측정용만. seed 1은 summary range 선정용이라 쓰지 않음) |

**가설과 판정 규칙.** response는 같은 지운 칸과 같은 noise에서 actual imputation(scale 1)의 정답 class 확률에서 counterfactual imputation의 확률을 뺀 값입니다. noise seed 둘을 평균한 뒤, 모델과 사진을 따로 다시 뽑는 bootstrap(4절과 같은 방식, 같은 B와 seed)으로 구간을 냅니다. **(제안)**

| 가설 | 판정 규칙 |
|---|---|
| H1 모양 효과 | watermark shape 36쌍마다 k 1~14에서 평균한 response 차이에 95% 구간과 p값을 냅니다. Holm 가족은 36쌍으로 미리 고정하고, 하나라도 기각되면 지지합니다. k마다의 차이는 구간만 보고합니다. 가족을 36쌍 × k 14개로 잡으면 Holm의 첫 기준(0.05/504 ≈ 1e-4)이 bootstrap p값의 최솟값(1/5001 ≈ 2e-4)보다 작아, 단계적 검정이 첫 단계에서 멈추고 어떤 쌍도 기각하지 않습니다 **(확인됨: 계산)** |
| H2 흩어짐 | 격자·안쪽부터의 response 평균에서 위 줄부터·테두리부터의 평균을 뺀 값을 k 1~14에서 평균합니다. 95% 하한이 0보다 크면 지지, 상한이 0보다 작으면 반대입니다 |
| H3 테두리 | 테두리부터에서 안쪽부터를 뺀 정답 class 확률(scale 1)을 k 1~14에서 평균합니다. 95% 상한이 0보다 작으면 지지합니다. counterfactual 차이와 response 차이를 따로 보고합니다 |
| 단조 | watermark shape마다 scale 0.5의 response 95% 하한이 0보다 크고, scale 1에서 0.5를 뺀 차이의 하한도 0보다 커야 합니다. H2 대비도 scale 1에서 0.5를 뺀 값을 냅니다 |
| 대조 | negative control model에서 watermark shape마다 scale 0.5와 1의 response 90% 구간이 ±equivalence bound 안이어야 합니다. 하나라도 벗어나면 원인을 leaked part로 돌리지 않습니다 |

결과는 아래 표로 읽습니다. 각 칸의 "있음"은 H1과 같은 Holm 가족(36쌍, k 평균)에서 기각된 쌍이 하나 이상이라는 뜻입니다.

| counterfactual 쌍 차이 | response 쌍 차이 | 해석 |
|---|---|---|
| 없음 | 있음 | 채움이 모양에 따라 주변 정보를 다르게 되돌려 결과를 바꿉니다(주장 지지) |
| 있음 | 있음 | 남은 watermark의 모양 자체도 중요합니다. response로만 판단합니다 |
| 없음 | 없음 | 모양 효과가 없습니다. run-002의 순서 뒤집힘은 지우는 속도 차이에서 왔다고 봅니다 |
| 있음 | 없음 | 남은 watermark 모양이 확률을 바꾸지만 채움은 그 차이를 바꾸지 않습니다. 주장과 무관합니다 |

**보조 분석 (판정에 쓰지 않음).** method의 watermark shape 4개의 watermark 안 ROAD 점수, 그 순서, order margin을 냅니다. 같은 k 안에서 response를 되돌아온 몫(GLOSSARY)과 이웃 중 watermark 비중에 회귀합니다. 모양별 placebo response도 기록합니다.

**통제 검사.** 결과와 함께 세 가지를 보고합니다. 셋 중 하나라도 어긋나면 그 run의 모양 결과는 보고하지 않고, Step 8 요약에 이유만 남깁니다. 주 실험의 결과와 판정(Step 9)은 그대로 냅니다.
1. 모든 칸에서 watermark 밖에서 지운 칸이 0입니다(Step 5가 확인하고, 어긋나면 멈춥니다).
2. 같은 k에서 모든 watermark shape이 지운 watermark 칸 수가 같습니다(Step 5).
3. 분석이 다시 계산한 지운 칸 수가 점수 행의 `n_erased`와 같습니다(Step 8).

**한계.** 메커니즘 실험입니다. 실제 ROAD는 사진 전체에서 상위 k%를 지우므로, 이 결과로 "실제 ROAD에서 순서가 바뀐다"고 말하지 않습니다. 실제 순서는 주 실험의 판정으로 말합니다. watermark가 오른쪽 아래 모서리에 고정되어 있어 사진 가장자리 효과가 섞이고, k 한 칸이 약 10칸이라 단계가 거칩니다. **(해석)**


## 4. 지표와 판정 규칙

Step 8과 Step 9가 쓰는 정의와 판정입니다.

### 핵심 결과: 한 그림

교수님 피드백이 요구한 세 가지의 관계를 한 그림으로 보입니다. 세 가지는 (1) 재유입된 leaked part의 크기, (2) 모델의 예측 확률 변화, (3) ROAD 점수와 method order의 변화입니다.

가로축이 leaked part scale(0, 0.5, 1)이고 세로로 세 칸입니다. 첫 칸은 leaked part의 크기, 둘째 칸은 method별 response(정답 class 확률의 변화)와 그 평균, 셋째 칸은 method별 ROAD 점수와 method order입니다. 같은 그림에 placebo leaked part의 선과 negative control model의 선을 겹칩니다. 이렇게 하면 "크기가 늘면 확률이 변하고, 확률이 변하면 점수와 method order가 변한다"는 연쇄를 한 번에 확인할 수 있고, placebo leaked part의 선과 negative control model의 선이 평탄하면 그 연쇄가 leaked part 때문이라는 근거가 됩니다. 이 그림이 1차 결과이고 나머지 분석은 탐색입니다.

### 정의

- **leaked part의 크기** (1단계). leaked part의 크기를 noise의 크기로 나눈 값. 모델 없이 계산하므로 Step 2에서도 씁니다. 전체 크기와 칸당 크기 중 어느 쪽인지는 5절에서 **미정**입니다. 모델이 칸을 합쳐서 읽으므로 전체 기준이 더 맞아 보입니다 **(해석)**.
- **response** (2단계). 대상 class 사진에서 counterfactual imputation 쪽과 actual imputation 쪽의 정답 class 확률 차이를 모델과 사진에 대해 평균한 값. 평균은 summary range 안에서 **그 method가 exposure인 k**에서만 냅니다. 같은 erased region, 같은 ε로 짝지어 비교합니다. leaked part가 0인 k를 평균에 넣으면 watermark를 일찍 찾는 method의 response가 작게 나오기 때문입니다. 정답 여부의 차이는 ROAD 점수를 구성하는 값으로 보조로 냅니다.
- **ROAD 점수와 method order** (3단계). ROAD 점수는 summary range에서 정답률을 평균한 값이고 낮을수록 충실합니다. method order는 이 점수의 오름차순입니다. counterfactual imputation과 actual imputation에서 각각 냅니다.
- **differential (보조).** method 쌍마다 response의 차이. 필수 판정에는 쓰지 않습니다. 확률이 같은 만큼 변해도 정답 여부는 같은 만큼 바뀌지 않기 때문입니다. 예를 들어 정답 class 확률이 0.49에서 0.53으로 변하면 정답 여부가 바뀔 수 있지만, 0.80에서 0.84로 변하면 그대로입니다. 그래서 response가 method마다 같다는 사실로는 method order가 유지된다고 말할 수 없습니다. method order가 바뀌었는지는 order margin으로 직접 판단합니다. method별 response는 핵심 결과 그림의 둘째 칸에 그대로 보이고, differential은 그 변화를 설명할 때만 보조 분석으로 냅니다 **(해석)**. ([logic.md](logic.md) 3.5절)
- **order margin.** 같은 method 쌍에서 actual imputation의 점수 차이에 counterfactual imputation의 순서 방향 부호를 맞춘 값. 0보다 작으면 순서가 뒤집힌 것입니다. 쌍마다 연속값이라, 6쌍 중 몇 쌍이 뒤집혔는지 세는 방식의 1/6 눈금 문제와, 학습 seed로 만든 equivalence bound가 0이 될 수 있는 문제가 없습니다 **(해석)**.
- **순서가 확실한 쌍.** order margin은 counterfactual imputation의 순서 방향을 기준으로 삼으므로 그 방향이 정해져 있어야 뜻이 있습니다. counterfactual imputation에서 두 method의 점수 차이의 95% 구간이 0을 포함하면 그 쌍은 **순서 불확실**로 표시하고 반전 판정에서 뺍니다. 원래 거의 동점인 쌍은 부호가 우연히 뒤집혀도 반전으로 세지 않기 위해서입니다. 별도의 동점 범위(noise 기준 등)는 정하지 않고, 구간이 0을 포함하는지만 결과를 보기 전에 정한 규칙으로 씁니다 **(해석)**. 이 구간은 counterfactual 점수만으로 정해지므로 Step 5에서 `delta-lock` 전에 계산하고 목록을 잠급니다. 6쌍 Holm 보정은 대상 쌍 수가 결과에 따라 달라지지 않도록 항상 6쌍 기준으로 합니다. 판정 대상 쌍 수와 순서 불확실한 쌍 수를 함께 보고합니다.
- 제안서 8절의 순위 차이(뒤바뀐 쌍의 비율)는 순서가 확실한 쌍 중 order margin이 0보다 작은 쌍의 비율로 보고하고, 전체 6쌍 중 비율도 함께 냅니다. summary range 전체의 평균이라 희석은 남습니다. ROAD 요약이 실제로 쓰는 값이기 때문입니다.
- **summary range.** GLOSSARY 정의를 따르고, 파일럿(Step 3)에서 고정해 본 모델에 그대로 씁니다. 본 모델 결과를 보고 다시 고르지 않습니다. exposure 조건만으로는 모델 출력이 이미 1이나 0에 붙은 k가 섞여서, leaked part가 있어도 차이가 보이지 않는 k가 평균에 들어옵니다. 그래서 확률 조건을 더했습니다 **(해석)**. watermark를 일찍 찾는 method는 summary range 안에서도 leaked part가 0인 k가 있어 점수 변화가 작게 나옵니다. 이것은 ROAD가 실제로 겪는 희석이라 그대로 둡니다.
- **판정에 쓰는 값.** response와 order margin은 scale 1(기존 ROAD)에서 냅니다. response는 actual imputation 쪽에서 counterfactual imputation 쪽을 뺀 값이라, 양수면 leaked part가 정답 class 확률을 높였다는 뜻입니다. scale 0.5는 판정 1의 단조 조건에만 씁니다. response는 method마다 따로 구합니다. 판정 3은 method 4개를 각각 보고, method 4개 response의 평균은 요약에만 씁니다. 방향이 다른 method가 섞이면 평균이 0이 되고, 한 method에만 큰 response가 있어도 나머지 method에 희석되어 평균이 equivalence bound 안에 들 수 있습니다. 그래서 평균 하나로 "response가 없다"고 판정하지 않습니다 **(해석)**.
- **구간.** 모델과 image pair를 독립으로 다시 뽑는 bootstrap(B = 5000)입니다. 한 번 뽑은 image pair ID 목록은 그 draw의 모든 모델에 공통으로 씁니다. 예를 들어 같은 이미지의 효과를 모델 12개에서 측정해도 이미지 12장을 독립으로 측정한 것으로 세지 않습니다. k와 noise seed를 먼저 평균하고 method 간 차이는 같은 모델·image pair끼리 계산합니다. 모든 모델에 같은 image pair가 있어야 하며 결측은 오류로 처리합니다. 동등은 90% 구간이 ±equivalence bound 안에 드는지로 보고, 차이는 95% 구간이 0 밖인지로 봅니다. 모든 판정은 σ마다 따로 냅니다.

### 판정

판정은 두 질문으로 나뉩니다. 먼저 "method order가 바뀌는가"를 보고(판정 1, 2), 바뀌지 않았을 때만 response를 봅니다(판정 3, 4). 판정 1은 판정 2에 세 조건을 더한 것이라 판정 2보다 위에 둡니다. 위에서부터 처음 맞는 행입니다.

| 순서 | 조건 | 판정 | 말할 수 있는 것 |
|---|---|---|---|
| 0 | summary range가 k 8개 미만, 또는 gate 미달, 또는 순서가 확실한 쌍이 N개 미만 | 판정 불가 (설계 미충족) | 어디가 걸렸는지만 |
| 1 | **순서가 확실한 쌍** 중 order margin이 한 쌍 이상에서 95% 상한 < 0 (Holm, 6쌍 기준)이고, 아래 세 조건이 모두 성립 | **method order가 바뀌고, 원인은 leaked part다** | |
| 2 | **순서가 확실한 쌍** 중 order margin이 한 쌍 이상에서 95% 상한 < 0 (Holm, 6쌍 기준) | **method order가 바뀐다** | 원인은 아직 모름 |
| 3 | method 4개 **각각**의 response의 90% 구간이 모두 ⊂ [−equivalence bound, equivalence bound] | 측정한 exposure에서 어느 method에서도 response가 없다 | 귀무 결과. 범위는 summary range. 하나라도 벗어나면 이 행이 아님. 4개 모두 bound 안이어야 하는 조건이라 별도 보정은 하지 않음 **(해석)** |
| 4 | method 4개 중 한 개 이상에서 response의 95% 하한 > 0 (Holm)이고, 판정 1과 2에 걸리지 않음(순서가 확실한 쌍 중 반전이 없음) | response는 있지만 method order는 유지된다 | 점수는 편향되지만 순서 반전은 없음. 순서 불확실한 쌍은 반전 판정에서 빠졌으므로 "순서가 유지된다"가 아니라 "순서가 확실한 쌍에서 반전이 없다"이고 불확실한 쌍의 수를 함께 적음. 평균이 아니라 method별로 보므로 방향이 다른 method가 상쇄되지 않음 **(해석)** |
| 5 | 위 어느 것도 아님 | 판정 불가 | 어느 구간이 걸렸는지 적음 |

**판정 1의 세 조건.** 검사를 숫자로 적고, 각 조건이 막는 반론을 함께 적습니다.

| 조건 | 검사 | 막는 반론 |
|---|---|---|
| response가 leaked part scale과 함께 커진다(단조) | scale 0.5의 response의 95% 하한 > 0이고, scale 1의 response에서 scale 0.5의 response를 뺀 차이의 95% 하한 > 0 | "우연히 맞았다. scale에 상관없이 같은 효과" |
| placebo leaked part에는 반응하지 않는다 | placebo leaked part의 response(scale 1)의 90% 구간 ⊂ [−equivalence bound, equivalence bound]이고, leaked part의 response에서 placebo의 response를 뺀 차이의 95% 하한 > 0 | "지운 자리 근처에 어떤 성분을 더해도 모델 출력이 바뀐다" |
| negative control model에서 평탄하다 | negative control model의 scale 0.5와 scale 1 response의 90% 구간이 모두 ⊂ [−equivalence bound, equivalence bound] (shortcut-first ranking과 random ranking에서, exposure인 k에 한정) | "watermark에 의존하지 않은 모델도 NLI 때문에 반응한다" |

placebo leaked part는 같은 NLI를 통과시키므로 leaked part와 공간 분포가 같고, 바뀌는 것은 모델이 학습한 색(정보)뿐입니다. 고주파 무작위 성분처럼 모델이 원래 둔감한 성분을 쓰면 placebo가 약해서 leaked part가 특별해 보이게 되기 때문입니다 **(해석)**.

세 조건은 method를 고르지 않고 **전부**에서 성립해야 합니다. 단조와 placebo 조건은 판정 대상 method 4개(random 제외) 각각에서, negative control 조건은 표대로 shortcut-first ranking과 random ranking에서 봅니다. 한 method라도 어기면 그 조건은 성립하지 않은 것으로 하고, 판정 1이 아니라 2로 갑니다 **(해석)**.

사전에 적는 기대는 leaked part의 response > placebo leaked part의 response ≈ 0입니다. 선형 예측이 맞는지(scale 0과 1의 선으로 0.5를 맞히는지)는 판정에 쓰지 않고 탐색으로 냅니다. 모델이 비선형이어서 선형이 틀려도 인과가 아닌 것은 아니기 때문입니다.

### 대조군이 기대와 다르게 나왔을 때

판정 1과 판정 2는 서로 다른 것을 주장합니다.

- **관찰 (판정 2).** leaked part를 더하면 method order가 바뀝니다. 원인은 묻지 않습니다.
- **귀속 (판정 1).** 그 원인이 모델이 학습한 watermark 정보입니다. 위 세 조건이 모두 기대대로일 때만 씁니다.

placebo leaked part나 negative control model이 기대와 다르면 귀속은 쓰지 않고 관찰까지만 씁니다. 순서가 바뀐 사실은 대조군 결과로 부정되지 않지만, 원인이 학습된 정보라는 근거는 약해지기 때문입니다. 이것은 "원인이 watermark가 아니다"라는 뜻이 아니라 이 실험으로는 원인을 가리지 못한다는 뜻입니다.

어긋난 이유를 가르는 추가 분석은 결과를 본 뒤에 고릅니다. 어떤 대조군이 어떻게 어긋났는지에 따라 필요한 분석이 다르기 때문입니다. 추가 분석은 탐색으로 보고하고 판정 1로 올리지 않습니다. 판정 1이 필요하면 새 사전 등록 뒤 새 run으로 다시 냅니다. **(제안)**

negative control model이 어긋났을 때는 두 설명이 남습니다. NLI 자체가 모델 출력을 바꾸거나, watermark를 한 번도 본 적 없는 모델이 처음 보는 패턴에 반응하는 것입니다. pc=0% 대조군은 이 둘을 가르지 못합니다. 가르는 후보는 watermark를 class와 무관하게 넣어 학습한 모델이고, 결과를 본 뒤 새 사전 등록으로 냅니다(3.4절). **(해석)**
반대로 negative control model이 평탄하면 watermark를 본 적 없는 모델이 반응하지 않았다는 뜻이므로 강한 근거입니다. **(해석)**

판정 1이 성립해도 범위는 주 조건(pc=100%), 이 모델군, 마젠타 watermark입니다. 초록 placebo 하나로는 색 방향과 학습된 정보를 나누지 못하는 한계도 함께 적습니다. **(해석)**

### 판정에 쓰지 않는 보조 분석

- **reference order와의 일치.** ROAD의 method order가 reference order와 얼마나 맞는지를 actual imputation과 counterfactual imputation에서 각각 재고 차이를 봅니다. "어느 쪽이 맞는가"에 답하며(이슈 #13), 피드백의 질문과는 별개라 판정에서는 뺐습니다. reference order가 근사라는 약점은 [logic.md](logic.md) T4에 있습니다.
- **noise floor.** 같은 imputation끼리 noise seed만 바꿨을 때의 method order 흔들림. "순서가 바뀐다"를 우연과 구분할 때 씁니다.

제안서 3절의 반증 조건은 판정과 함께 따로 보고합니다. 첫째 조건(method 사이 response 차이가 equivalence bound 안)은 판정에서 빠졌고 differential 보조 분석의 결과로만 보고합니다. 판정 3은 response가 없는 경우라 차이도 없으므로 이 조건에 해당하고, 판정 4는 둘째 조건(순서 반전이 equivalence bound보다 작음)에 해당해 가설을 지지하지 않습니다. 제안서의 둘째 조건은 "뒤바뀐 쌍의 비율"의 구간이고 여기서는 order margin의 구간으로 읽습니다 **(해석)**.

주 조건(pc=100%) 결과를 다른 조건으로 일반화하지 않습니다. 범위는 3.4절의 확장 결과가 있을 때만 넓힙니다.

## 5. 실험 설정

확정 뒤에는 `configs/prereg.yaml`이 단일 기준이 되고, 이 표는 그 파일을 가리키도록 바꿉니다. "정하는 곳"은 그 값이 확정되는 단계입니다. Step 0이 아닌 칸(Step 2, 3, 6)은 Step 0에서 값을 정하는 규칙만 적습니다. Step 3이 정한 값은 `prereg-v2`에, Step 6이 정한 값은 `delta-lock`에 기록합니다.

| 항목 | 값 | 정하는 곳 | 상태 |
|---|---|---|---|
| 데이터 | CIFAR-10. train 45000장 + 검증 5000장(층화, seed 0). Step 2, 3, 4(gate)는 검증 사진만 쓰고, Step 5부터 대상 class의 test 1000장 전부를 씀 | Step 0 | 데이터는 출처(제안서 5절). 분리는 제안 |
| 모델 | ResNet-18 CIFAR 변형(3×3 stem, maxpool 없음). 원형(7×7 stem, maxpool)은 32×32에서 layer4가 1×1이라 Grad-CAM이 퇴화하고, 변형은 4×4 | Step 0 | ResNet-18은 출처(제안서 5절, "vanilla ResNet-18"). 변형 선택은 **제안** |
| 학습 | SGD(momentum 0.9), lr 0.01을 25 epoch 뒤 ×0.1(0.001), wd 5e-4, batch 128, 40 epoch. crop과 flip 뒤에 watermark를 삽입 | Step 0 (40 epoch이 gate를 넘는지는 Step 3) | SGD와 초기 lr 0.01은 출처(제안서 5절, ROAD 논문 부록 C.1). epoch 수와 lr을 내리는 시점은 출처(ROAD 논문 부록 C.1)이고 팀 결정(#51). 이전 제안이던 cosine은 쓰지 않음. 나머지는 제안 |
| 모델 출처 | `model_source`. `train`은 이 run이 Step 4에서 직접 학습합니다(기본). `reuse`는 `model_source_run`이 가리키는 run의 `models/checkpoints.json`을 그 run의 `delta-lock` 태그 commit에서 읽어 씁니다. 그 run의 `prereg-v1`이 데이터 분할(`dataset`, `dataset_manifest_sha256`, `target_class`)까지 이 run과 같아야 하고(다르면 인용한 모델의 train 사진에 이 run의 검증·test 사진이 섞일 수 있으므로), 그 run의 행이 이 run이 계획한 job과 id·role·seed·shortcut까지 같아야 합니다. 가중치 파일은 Step 5와 7이 읽는 검사(job·config·텐서 일치)를 그대로 통과하고, 그 run이 기록한 sha256과 같아야 합니다. 쓰는 `checkpoints.json`의 각 행에 `source`(kind, run, commit, checkpoint_sha256, torch_version, device, read_with_torch, read_device)를 넣어, 학습하지 않은 바이트임을 읽는 사람이 볼 수 있게 합니다. `reuse`인 run은 main과 negative control model을 학습하지 못합니다(출처가 둘이 되므로). 두 값은 `prereg-v1` 태그에서 읽으므로 Step 0에서 정합니다. `train`이면 `model_source_run`은 `""`입니다 | Step 0 | **제안(2026-11-23).** 새 ranking만 더하는 실험에서 학습 5시간을 아끼려는 경로입니다. 대가는 결론의 범위입니다: 모델은 인용한 run의 학습 1회이고, 판정이 끝난 run의 모델을 쓰므로 판정에 쓸 때는 "결과를 본 뒤 모델을 골랐다"는 반론이 남습니다. 그래서 탐색에는 바로 쓰고, 판정에는 사전 등록에 출처와 결론 범위를 함께 적습니다 |
| 체크포인트·기록 보존 | 체크포인트, 로그, 스냅샷을 각각 다른 폴더에 둠. 재개용 체크포인트(모델·optimizer·scheduler)는 최근 epoch 하나만 둠. 5 epoch마다 가중치만 스냅샷으로 보존하고, 마지막 epoch은 `weights.pt`로 대신함. 같은 epoch과 마지막 epoch에 검증 정확도(전체·대상 class·비대상 class)와 gate를 기록함. 스냅샷은 모델당 7개(5–35 epoch, 개당 약 45MB)로 19개 모델에 약 6GB이고, 재개용 체크포인트와 `weights.pt`를 더하면 약 8.5GB(40 epoch) | Step 0 | 제안 |
| 정규화 | CIFAR-10 채널 평균과 표준편차(평균 [0.4914, 0.4822, 0.4465], 표준편차 [0.2470, 0.2435, 0.2616]). IG의 baseline 0은 이 정규화 공간에 있음(2절) | Step 0 | 제안 |
| 모델 수 | 주 조건 12개(통과 ≥ 8), negative control model 4개(통과 ≥ 3), 파일럿 3개 | Step 0 | 제안(팀 결정, #51). 12개를 10개로 줄이면 약 1.5시간 절약(40 epoch, MPS 기준). 12는 세 곳에서 나온 값입니다. gate 탈락 여유(12 × 2/3 = 8, 대조 4 × 3/4 = 3), bootstrap의 모델 성분(흔들림이 같으면 분산이 5개보다 2.4배 작고, 구간 폭은 약 1.55배 좁음), equivalence bound를 이 seed들로 재므로 표준편차 추정의 상대오차가 12개에서 21%, 5개에서 35%입니다. 논문은 5회 반복입니다(`target_num_runs=5`) **(해석)** |
| negative control model | pc=0%(학습 사진에 watermark를 넣지 않음). 구조, 학습, 증강, 학습 seed 범위는 주 조건과 같음. 평가는 shortcut-first ranking과 random ranking, 주 조건 모델과 같은 지운 칸과 k, 같은 shortcut image(평가 때 마젠타 watermark를 입힘) | Step 0 | 제안. 제안서에는 없고 교수님 피드백에서 옴. 제안서의 pc는 "shortcut과 label의 상관 비율"이라 "무관하게 넣음"과 구분이 안 되어 여기서 못 박음 |
| 학습 seed | 주 조건 0–11, negative control model 100–103, 파일럿 200–202 | Step 0 | 제안. seed가 바꾸는 것은 초기 가중치, epoch마다의 사진 순서·crop 위치·flip 셋뿐입니다(`training.py`가 `torch.manual_seed(job.seed)` 뒤에 모델을 만들고, epoch마다 `epoch_generator(seed, epoch)`로 셋을 뽑음). 데이터 분할, 평가 사진, watermark, 판정 규칙은 바뀌지 않습니다. 그래서 12개는 독립 표본이 아니라 같은 실험의 초기화 반복이고, 모델 단위 변동(bootstrap cluster), equivalence bound 산출, gate 통과 판정에 쓰입니다 **(확인됨: 코드)** |
| 대상 class | 3(고양이), 실행 전 고정 | Step 0 | 제안 |
| watermark | 단색 마젠타 (255, 0, 255), 알파 블렌딩 x′ = (1−α)x + αp, 오른쪽 아래 | Step 0 | 색과 위치는 제안 |
| watermark 크기 | 12×12 (제안서는 "작은 영역 R"이라고만 적음). 모델 없이 센 k가 12×12는 14개, 8×8은 6개(기준 10개 미달), 16×16은 24개. 실제 검증 사진 200장으로 Step 2에서 다시 확인 | Step 0 (팀 결정, #21, #51) | **확인됨** (합성 사진 계산). Step 2의 재확인만 남음 |
| α (watermark를 섞는 세기) | `alpha_candidates`({0.3, 0.5}) 중 gate ≥ `gate_main_min`(0.8)이고, 비대상 class의 clean 정확도가 negative control model보다 `alpha_max_clean_drop`(0.02) 넘게 낮지 않은 **가장 큰 값**. 하락은 `negative control 정확도 − 파일럿 정확도`로 잰다 | Step 3 (규칙은 Step 0, #21) | 규칙은 **확인됨**. 값은 Step 3에서 채움. 하나도 통과하지 못하면 오류로 멈춤 |
| pc | 100%. 제안서 7절은 pc를 "shortcut과 label의 상관 비율"로 정의하므로, watermark가 대상 class 학습 사진 전부에 있고 다른 class에는 없다고 읽음 | Step 0 | 값은 출처(제안서 7절). 읽는 방식은 팀 확인(#50) |
| gate | 모델이 watermark를 정답의 단서로 쓰는지 재는 비율. 역할마다 다르게 잼. **주 조건 모델**(과 파일럿): 검증 사진 중 대상 class 사진(약 500장)에서 watermark 제거(shortcut image → clean image) 시 예측 class가 바뀌는 비율, ≥ 0.8. **negative control model**: 검증 사진 중 대상 class가 아닌 사진(약 4500장)에서 clean image는 대상 class가 아닌데 shortcut image는 대상 class로 예측되는 비율, ≤ 0.05. 학습에 쓴 train 사진과 측정에 쓰는 test 사진은 쓰지 않음 | Step 0 | 주 조건은 제안. **negative control model의 정의와 기준은 run-001을 보고 바꿨습니다.** 이전 정의(주 조건과 같은 방식, ≤ 0.1)로는 4개 중 1개만 통과했습니다(0.104, 0.114, 0.102, 0.086). 바뀐 사진을 방향별로 나누면 고양이에서 빠진 사진, 고양이로 들어온 사진, 다른 class끼리 바뀐 사진이 섞여 있었고, 대상 class가 아닌 사진을 watermark가 대상 class로 바꾼 비율은 0.010~0.019(주 조건 모델은 0.82~0.83)였습니다. 12×12 칸이 원래 애매한 사진의 예측을 흔드는 효과가 의존 여부와 무관하게 약 0.1을 만든 것이라, 이전 정의는 의존이 아니라 칸에 대한 민감도를 쟀습니다 **(해석)**. 학습 설정은 바꾸지 않았고, run-002부터 적용. 이전 정의의 값(칸에 대한 민감도)은 negative control model의 response를 해석할 때 필요하므로(3.4절) Step 4 기록 `provenance/step4-finish.json`의 `negative_control_any_change`에 모델마다 남김. 통과 기준과 판정에는 쓰지 않음. 이 기록은 run-002 뒤에 더해 run-003부터 생김 |
| method | Integrated Gradients, Guided Backprop, Saliency, Grad-CAM + random ranking | Step 0 | 출처(제안서 7절) |
| watermark shape | `watermark_shapes`. 기본은 빈 목록(채점 안 함). #69 run은 9개 전부를 등록하고, k는 지운 개수가 watermark 칸 수 이하인 k(1~14%)를 코드가 고름(3.5절) | Step 0 | **제안(2026-11-24, #69)** |
| IG | `baselines` 0(정규화 공간), 64 step. 검증 사진 100장에서 completeness 오차 중앙값 ≤ 5%가 아니면 128 step | Step 0 (검사는 Step 3) | 제안. Captum 기본값은 50 step |
| attribution map의 채널 합 | 절댓값 합(주), 부호 유지 합(보조), Grad-CAM은 그대로 | Step 0 | 제안 |
| Grad-CAM layer | `model.layer4`(마지막 단계의 출력, 4×4). `grad_cam_layer` | Step 0 | 제안(팀 결정, #51) |
| k 눈금 | 1~30 매 1%, 35, 40, 45, 50, 60, 70, 80, 90, 99 (39개) | Step 0 | 제안(팀 결정, #51). 논문 코드의 비율 10~90%(`noretrain_params.json`)가 모두 들어가도록 70과 90을 더함 |
| 지운 개수, 동점 | `int(1024·k/100)`, 사진마다 고정 seed로 동점 처리 | Step 0 | 지운 개수는 출처(Quantus). 동점 처리는 제안 |
| σ | 0.01 (핵심 결과). 0.1은 확장 | Step 0 | 출처(ROAD 논문 공개 코드와 Quantus 기본값은 0.01, 논문 본문 5.2절은 0.1로 문헌 안에서 다름, 제안서 6절). 주와 확장의 구분은 제안(팀 결정, #51) |
| noise seed | 3개. 1은 파일럿의 summary range 선정과 본 모델의 보조 범위 선정, 2와 3은 response 측정. 두 채움이 공유 | Step 0 | 제안 |
| 채움 dtype | float64로 계산·저장, 모델 입력만 float32 | Step 0 | 제안 (2절의 dtype 동작 때문) |
| NLI 이웃 가중치 | 직접 이웃 1/6, 대각 1/12 | Quantus | 출처(Quantus 코드) |
| exposure 기준 | leaked part **전체 노름 ÷ noise 노름 ≥ `exposure_min_ratio`** (watermark를 덮은 정도는 조건에 넣지 않음). 값은 `configs/prereg.yaml`에서 읽음. σ=0.01에서 1.0이고, σ=0.01의 측정 비율이 5~13배라 배수를 1~3으로 바꿔도 exposure인 k가 같음. σ=0.1은 같은 배수에서 k가 13/14로 거의 줄지 않으므로 확장에서 따로 정함 | Step 0 (팀 결정, #21). σ별 값은 확장 전에 | **확인됨** (합성 사진 측정). σ=0.1의 기준은 **미정** |
| summary range | exposure인 k 중 counterfactual imputation의 정답 class 확률이 `probability_window`(0.1~0.9) 안인 k가, random ranking을 뺀 4 method 중 `min_methods`(2)개 이상에서 나오는 k. k 8개 이상 | 조건은 Step 0, 확률 창과 k 목록은 Step 3(`steps/step3_pilot.py`, `prereg-v2`에 고정) | **확인됨** (규칙). 값은 Step 3. k가 8개 미만이면 `PilotError`로 Step 3 실패 |
| 순서가 확실한 쌍의 최소 개수 N | 파일럿에서 순서가 확실한 쌍이 몇 개인지 보고 팀이 정함. 0개면 Step 3이 `PilotError`로 멈추고 팀에 알림 | 조건은 Step 0, 값은 Step 3(파일럿의 counterfactual 점수 차이를 보고 `prereg-v2`에 고정) | 규칙은 팀 결정(#50). 값은 Step 3 (파일럿은 모델 1개라 구간이 거침) |
| leaked part scale | 0, 0.5, 1 | Step 0 | 제안 |
| placebo leaked part | 초록 (0, 255, 0) watermark, 같은 크기와 위치. 각 (사진, method, k)에서 크기를 leaked part와 맞춤 | Step 0 (맞추는 규칙은 Step 6에서 잠금) | 제안 |
| equivalence bound | 0.03 고정. response(정답 class 확률의 차이) 단위. 판정 3, placebo leaked part, negative control model에서 "반응이 없다"고 볼 범위 | 팀이 Step 0 전에 정하고 Step 6에서 잠금 | 팀 결정(#50, 0.03으로 시작). 다시 보려면 Step 6 잠금 전에 counterfactual 결과만 보고 정함. 근거의 빈 곳은 6절 |
| 구간 | 4절. bootstrap B는 `bootstrap_draws`(5000), 난수 seed는 `bootstrap_seed`(0), 동등 구간의 양측 수준은 `interval_alpha_equivalence`(0.10), 차이 구간과 Holm의 수준은 `interval_alpha_difference`(0.05). `stats.py`는 기본값 없이 인자로 받고, 호출부가 이 항목을 읽어 넘김 | Step 0 | 제안. B는 percentile 구간에 1000~2000회면 된다는 문헌보다 큼. 동등 판정(90% 구간)은 TOST와 같고(Lakens 2017), Holm 가족 크기는 사전에 6쌍으로 고정 |
| 추론 배치 | 256. 점수 칸의 키에 들어가지 않아 숫자를 바꾸지 않음 | Step 0 | 제안(팀 결정, #51). 논문 코드는 32 |
| 계산 비용 | 학습은 CIFAR 변형이 epoch당 약 67초(개발 머신의 MPS), 추론은 약 2700장/초. 40 epoch이면 파일럿 3개 약 2.2시간, 본 학습 16개 약 11.9시간 | 측정 | 개발 머신에서 저장소 밖 스크립트로 잰 값을 환산한 참고값. 실행 예산은 서버에서 학습, attribution, NLI, 저장 시간을 잰 뒤 정함(#51) |

## 6. 열린 문제

**정해야 하는 칸**

- σ=0.1에서의 exposure 기준 (5절의 **미정**). watermark 크기, α 규칙, exposure 기준(σ=0.01)은 #21에서, equivalence bound(0.03으로 시작)와 N을 정하는 방식은 #50에서 정했습니다.
- 인과 귀속 범위. 판정 1의 단조·placebo 조건을 네 method 전부에서 볼지(현재 4절), 반전한 쌍의 두 method에서만 볼지(#21의 제안) 정하지 않았습니다(#50).
- **제안서와 달라지는 곳.** 제출한 제안서와 다르므로 팀 승인이 필요합니다.
  - 제안서 8절의 순위 차이(뒤바뀐 쌍의 비율)와 학습 seed로 정하는 허용 범위(equivalence bound)를 판정에 쓰지 않고 order margin과 고정 equivalence bound를 제안합니다. 제안서 둘째 반증 조건의 통계량이 달라집니다. 반전은 counterfactual imputation에서 순서가 확실한 쌍에서만 판정합니다(PR #16 리뷰).
  - 제안서 첫째 반증 조건(method 사이 response 차이)은 판정에서 빠지고 보조 분석이 됩니다. 정답 여부는 확률에 선형이 아니라서 response 차이로 순서 유지를 말할 수 없다는 리뷰(PR #16)를 따랐습니다.
  - 제안서 6절은 "바꾸는 것은 채움 방식 하나뿐"이라고 하는데, 자체 ROAD 루프(`quantus.ROAD` 클래스를 못 씀, 2절), summary range 평균과 k 눈금, CIFAR 변형 ResNet, 대상 class의 test 1000장만 평가하는 것도 다릅니다.
  - 보조 지표의 분모가 제안서 8절은 δ의 크기이고 여기서는 noise의 크기입니다.
  - 보조 σ=0.1은 제안서 6절이 둘 다 쓴다고 하지만 확장으로 미룹니다.
- **pc를 읽는 방식.** 제안서의 "상관 비율 100%"를 "대상 class 학습 사진 전부에만 watermark"로 읽었고, 팀이 같은 뜻으로 확인했습니다(#50).

**검증에서 나온 설계 구멍**

맨눈 읽기, 사실 검증, 누출 감사(mandela)로 이 문서를 검토해 나온 것입니다. 정하기 전에는 Step 2~3을 코드로 쓰거나 판정 1을 검사할 수 없는 곳이 있습니다.

- **Step 2의 규칙.** exposure 기준과 크기를 고르는 규칙은 확인이 필요합니다. Step 2의 기본 α와 재시도 때의 실행 이름은 3.1절에 적었습니다.
- **파일럿 1개가 본 모델 12개를 대표하는가.** summary range는 파일럿에서 고정해, 본 모델 결과로 고르는 선택 편향은 없앴습니다. 대신 파일럿 모델의 확률 곡선이 본 모델과 다르면 확률이 이미 1이나 0에 붙은 k가 평균에 들어와 response가 희석됩니다. Step 5가 고정한 k 중 확률이 0.1~0.9 밖인 칸의 비율을 보고용으로 기록하지만, 얼마를 넘으면 어긋났다고 볼지 기준은 정하지 않았습니다. 본 모델에서 다시 고른 범위를 보조 분석으로 내서 차이를 봅니다.
- **equivalence bound를 잰 칸에서 정함.** equivalence bound는 학습 seed로 정하고 같은 모델의 칸에서 잽니다. 정답 class 확률이 0.9 이상인 칸이 빠져 양의 response 쪽으로 편향이 생길 수 있고, 선정용 사진과 측정용 사진을 나누는 안이 있습니다.
- **equivalence bound 0.03의 근거 (PR #16 리뷰, geon-2, 217행).** 0.03은 근거 없이 정한 임의값입니다. 두 가지가 비어 있습니다. 하나는 어떤 지표에 적용하는 값인지입니다. 판정 3과 placebo leaked part의 동등 검사는 response(정답 class 확률의 차이)에 쓰이므로 확률 단위여야 하는데 문서에 단위가 없습니다. 확률 3%p와 정답률 3%p는 같은 크기가 아닙니다(확률 0.49에서 0.53은 정답 여부가 바뀌고 0.80에서 0.84는 안 바뀝니다). 다른 하나는 그 정도 차이를 작다고 보는 이유입니다. 후보는 (가) 제안서 8절대로 학습 seed끼리 response가 흔들리는 폭에서 정하는 것(같은 모델의 칸에서 재면 위의 편향 문제가 남아 선정용 사진을 나눠야 함), (나) negative control model의 response 분포에서 정하는 것, (다) ROAD 점수가 움직여 순서를 바꿀 수 있는 최소 크기에서 거꾸로 정하는 것입니다. 정하는 시점은 Step 3 파일럿 이후이고, 값은 `delta-lock`에서 잠급니다. 그때까지 5절의 0.03은 임시값이며 판정 3과 판정 1의 동등 조건 결과는 이 값에 따라 달라집니다.
- **placebo leaked part의 색.** 초록은 마젠타와 색 방향이 반대라 모델이 반대 부호로 반응할 수 있습니다. 판정 1의 검사는 부호를 가리지 않습니다. 색 평균 placebo는 NLI가 선형이라 회색 placebo 하나와 같고, 같은 마젠타를 다른 위치로 옮기면 leaked part가 0이 됩니다(3.4절). 남은 후보는 [#71](https://github.com/devkade/khu-xai-AI3008-road-leak/issues/71)에서 정합니다. **(확인됨: 코드 계산)**
- **negative control model.** 정의는 정했습니다(pc=0%, 같은 지운 칸으로 평가). 남은 한계는 이 대조군이 평탄하지 않을 때 NLI 효과와 처음 보는 패턴에 대한 반응을 가르지 못한다는 점입니다(4절, 3.4절).
- **gate를 재는 사진.** 정했습니다(주 조건은 검증 사진 중 대상 class 사진, negative control model은 대상 class가 아닌 사진, Step 4). 남은 것은 대상 class 검증 사진 약 500장이 주 조건 gate의 비율을 잴 만큼 충분한지입니다. 파일럿(Step 3)에서 gate의 흔들림을 보고 확인합니다.
- **눈가림이 약속에 기댐.** `tests/test_invariants.py`는 이름만 확인합니다. shortcut image에 NLI를 거는 호출을 Step 7 패키지에만 두고 Step 5가 import하지 못하게 하는 구조가 필요합니다. 잠금에도 코드, 모델, 분석 코드와 판정표의 해시가 없습니다.
- **reference order와 gate가 같은 모델과 지도를 거침.** 둘이 서로를 확인만 할 수 있습니다. clean image의 실제 값으로 채운 점수(NLI도 gate도 안 거침)를 독립 기준으로 더하는 안이 있습니다. 판정에는 쓰지 않는 보조 분석이라 심각도는 중간입니다.

**확인해야 하는 것**

- 확률 조건(0.1과 0.9)과 placebo leaked part가 leaked part와 얼마나 비슷하게 번지는지. 모델을 돌린 적이 없어 둘 다 Step 3 이후에 처음 알 수 있습니다.
- 모델 수와 epoch. 12개, 40 epoch이 gate를 넘는지는 Step 3에서 처음 압니다. 부족하면 Step 4의 규칙대로 설정을 바꿔 전체를 다시 학습합니다.
- Guided Backprop를 포함한 Captum attribution map의 정확성 테스트. 없으면 4개 method를 유지하기 어렵습니다.
- 교수님이 다시 읽으라고 한 [1] Blücher와 [5] ROAD의 정독. 지금까지는 키워드 검색과 해당 절 읽기까지만 했고, 정독 결과에 따라 판정 1의 조건이 바뀔 수 있습니다.
- Quantus와 공식 구현 비교(Step 1).
- GPU 환경과 큰 파일 저장소(`models/`).


**실험 전 코드 검토에서 분리한 사항 (확인됨: main `612ec05` 대조 / 제안: 팀 합의).** 모델별 비교 입력·공통 image pair의 표본 단위·GPU 변환·설정 전달·run별 태그는 구현에서 바로잡습니다. pc의 뜻, equivalence bound 산정, N이 부족할 때의 처리, 인과 귀속 대상과 결론 범위는 구현이 대신 결정하지 않습니다([#50](https://github.com/devkade/khu-xai-AI3008-road-leak/issues/50)). 학습률·규모·shortcut·채움·계산 자원 등 실행별 값은 별도로 기록하고 사전 등록합니다([#51](https://github.com/devkade/khu-xai-AI3008-road-leak/issues/51)). 이 수정은 `configs/prereg.yaml`의 실험 숫자를 바꾸지 않습니다.
