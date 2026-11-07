# Step 1 checks

측정기 점검입니다. 채움 산술 자체가 맞는지 모델 없이 봅니다. 항등식, 누출이 0일 때의 비트 일치, 그리고 같은 정의를 구현한 다른 코드와의 비교입니다.

## Sub-features

- **S1.** 항등식: `L_M(x′) − L_M(x) − L_M(δ)`의 최대 절댓값이 float64에서 1e-9 미만.
- **S2.** shortcut 영역을 전부 지우면 두 풀이가 정확히 같음(kept 영역이 같으므로).
- **S3.** 같은 정의를 구현한 다른 코드와 지운 칸에서 1e-6 안에서 일치.
- **S4.** 두 수치를 `checks/identity.json`과 `checks/impl-compare.json`에 한 번씩 씀.

## How to get to it (user POV)

- `roadleak.checks.step1`의 `run_checks`, `zero_leak_gap_for`, `load_reference`. 스칼라 계산은 `roadleak.imputation`의 `identity_gap`, `zero_leak_gap`, `reference_gap`이 맡습니다. 배열은 `imputation` 밖으로 나오지 않습니다(`tests/test_invariants.py`가 `_nli` import를 두 모듈로 제한합니다).
- 사용 Step. Step 1(측정기 점검), Step 3 시작 조건.

## Driving it with scripts/drive_checks.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. 합성 이미지 한 장.

- **S1.** `PASS the identity gap is below 1e-9 in float64 max 2.78e-16`.
- **S2.** `PASS the no-leak case is bitwise equal`.
- **S3.** `PASS our solver matches an implementation written from the definition max gap ...`. drive 안에 Road의 가중치(직접 1/6, 대각 1/12, 경계에서 가중치를 빼는 방식)로 구현한 독립 풀이가 있습니다.
- **공식 참조.** `ROAD_REFERENCE`가 `tleemann/road_evaluation` 체크아웃을 가리키면 그 구현과 비교합니다. 없으면 `SKIP`이고 **통과로 세지 않습니다.**
- **S4.** `PASS the checks write identity.json and impl-compare.json`, `PASS a changed run directory cannot be written twice`.

## Gotchas

- 공식 참조는 저장소에 커밋하지 않습니다. 네트워크가 필요한 CI에서 조용히 통과하는 것처럼 보이지 않게 `SKIP`을 따로 표시하고, `ROAD_REFERENCE`를 줬는데 읽지 못하면 `SKIP`이 아니라 `FAIL`입니다.
- 공식 비교는 `checks/impl-compare.json`, 독립 구현 비교는 `checks/impl-compare-independent.json`에 씁니다. Step 3의 시작 조건은 공식 파일만 인정합니다(`official_compare_done`).
- 공식 어댑터는 공식 imputer의 mask 규약(0이 지운 칸, `(H,W)`)을 따릅니다. 이 프로젝트의 Python 3.12에서는 공식 저장소의 `road` 패키지가 import되지 않아(`import imp`), 모듈을 단독으로 로드합니다.
- 독립 풀이는 정의를 그대로 옮긴 것이고, Quantus와 같은 경계 처리를 씁니다. 경계 처리를 빼면 가장자리 픽셀에서 0.53까지 벌어집니다(실제로 겪었습니다). 그래서 항등식만으로는 부족하고 이 비교가 필요합니다.
- float32에서는 1e-9가 성립하지 않습니다(약 6e-8). 이 검사는 float64 전용입니다.
