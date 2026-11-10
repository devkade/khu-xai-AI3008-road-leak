# Step 1 checks

측정기 점검입니다. 채움 산술 자체가 맞는지 모델 없이 봅니다. 항등식, 누출이 0일 때의 비트 일치, 그리고 같은 정의를 구현한 다른 코드와의 비교입니다.

## Sub-features

- **S1.** 항등식: `L_M(x′) − L_M(x) − L_M(δ)`의 최대 절댓값이 float64에서 1e-9 미만.
- **S2.** shortcut 영역을 전부 지우면 두 풀이가 정확히 같음(kept 영역이 같으므로).
- **S3.** 같은 정의를 구현한 다른 코드와 지운 칸에서 1e-6 안에서 일치.
- **S4.** `checks/identity.json`을 한 번 쓰고, reference의 종류에 따라 `checks/impl-compare.json`(official) 또는 `checks/impl-compare-independent.json`(independent)을 씀. 독립 비교는 공식 파일에 쓰지 않으므로 Step 3의 공식 조건을 흉내 내지 못합니다.

## How to get to it (user POV)

- `roadleak.steps.step1_checks`의 `run_checks`, `zero_leak_gap_for`, `load_reference`, `official_compare_done`. 스칼라 계산은 `roadleak.imputation`의 `identity_gap`, `zero_leak_gap`, `reference_gap`이 맡습니다. 풀이 배열 자체는 `imputation`과 `step7` 두 모듈 밖으로 나오지 않습니다(`tests/test_invariants.py`가 `_nli` import를 이 두 모듈로 제한합니다; `step7/imputations.py`도 `_nli`를 씁니다).
- 사용 Step. Step 1(측정기 점검). `official_compare_done`은 Step 3의 시작 조건을 "뜻"하지만, 지금 src/의 어떤 코드도 이 함수를 불러 Step 3을 막지 않습니다. `tests/test_step1.py`만 이 함수를 씁니다.

## Driving it with scripts/drive_checks.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. 합성 이미지 한 장.

- **S1.** `PASS the identity gap is below 1e-9 in float64 max 2.78e-16`.
- **S3.** `PASS our solver matches an implementation written from the definition max gap ...`. drive 안에 Road의 가중치(직접 1/6, 대각 1/12, 경계에서 가중치를 빼는 방식)로 구현한 독립 풀이가 있습니다.
- **공식 참조.** `ROAD_REFERENCE`가 `tleemann/road_evaluation` 체크아웃을 가리키면 그 구현과 비교합니다. 체크아웃은 `git clone https://github.com/tleemann/road_evaluation data/road_evaluation`로 gitignore된 `data/`에 두고 `ROAD_REFERENCE=$PWD/data/road_evaluation .agents/skills/verify-roadleak/scripts/run_all.sh checks`로 돌립니다. 비교의 한쪽은 Quantus 0.6.0의 `noisy_linear_imputation(noise=0)`입니다(`imputation._nli.solve`가 이 함수를 그대로 부르고 전역 RNG만 되돌림). 다른 쪽은 공식 `NoisyLinearImputer(noise=0)`입니다. 지운 칸은 random, 오른쪽 아래 블록, 이미지 테두리를 k 1·30·99로 9가지입니다. `e6b9987`에서 출력은 `PASS Quantus NLI (noise=0) matches the official road_evaluation imputer max gap 7.68e-08 over 9 masks (<commit>)`입니다. 공식 imputer가 결과를 float32로 내므로 이 크기(float32 반올림, 약 6e-8)가 바닥입니다. 없으면 `SKIP`이고 **통과로 세지 않습니다.** 이 drive는 `Reference.independent`를 쓰므로 `checks/impl-compare.json`(official)은 아예 만들지 않습니다.
- **S4.** `PASS an independent comparison lands in its own file, not in the official one`, `PASS the official file is absent, so Step 3 cannot treat this as the official check`.
- **S2.** `PASS the no-leak case is bitwise equal`.
- `PASS a changed run directory cannot be written twice`(`checks/identity.json`의 `write_once` 재시도).

출력은 총 6개 `PASS`와 1개 `SKIP`로 7줄이고, S1~S4 네 sub-feature에 걸칩니다.

## Gotchas

- 공식 참조는 저장소에 커밋하지 않습니다. 네트워크가 필요한 CI에서 조용히 통과하는 것처럼 보이지 않게 `SKIP`을 따로 표시하고, `ROAD_REFERENCE`를 줬는데 읽지 못하면 `SKIP`이 아니라 `FAIL`입니다.
- 공식 비교는 `checks/impl-compare.json`, 독립 구현 비교는 `checks/impl-compare-independent.json`에 씁니다. `official_compare_done`은 공식 파일만 인정하도록 **쓰여 있지만**, 지금 그 함수를 불러 Step 3을 막는 src/ 코드는 없습니다(테스트만 있음). "Step 3의 시작 조건"이라는 말은 설계 의도이지 강제된 사실이 아닙니다.
- 공식 어댑터는 공식 imputer의 규약을 따릅니다. 이미지 한 장 `(C,H,W)` float32, mask `(H,W)`에서 0이 지운 칸입니다. 공식 `road` 패키지는 Python 3.12에서 import되지 않으므로(`road/gpu_dataloader.py`의 `import imp`) `road/imputations.py`만 단독으로 로드합니다. 그 파일의 `road.gisp.models.gsmv` import(GAN imputer, NLI에는 안 씀)는 로드하는 동안만 빈 모듈로 채웁니다. 공식 풀이가 도중에 예외를 내면 drive는 죽지 않고 `FAIL`로 기록합니다.
- 독립 풀이는 정의를 그대로 옮긴 것이고, Quantus와 같은 경계 처리를 씁니다. 경계 처리를 빼면 가장자리 픽셀에서 0.53까지 벌어집니다(실제로 겪었습니다). 그래서 항등식만으로는 부족하고 이 비교가 필요합니다.
- float32에서는 1e-9가 성립하지 않습니다(약 6e-8). 이 검사는 float64 전용입니다.
