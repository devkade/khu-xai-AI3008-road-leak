# 설계 D3, D2에서 수정 3을 뺀 구조

라벨 규칙입니다. **MEASURED**는 내가 실행해 확인한 것, **READ**는 파일에서 읽은 것, **GUESS**는 추측입니다.

D3는 설계 D2의 복사본에서 수정 3(태그 안 코드로 verify를 한 번 더 돌리는 `imputation/_tagged.py`와 그것을 부르는
자리 전부)을 뺀 것입니다. 수정 1(이름)과 수정 2(데이터셋 manifest 출처)는 그대로 둡니다.

**뺀 이유.** `delta-lock` 태그에서 verify를 돌리는 것은 절반만 돕습니다. 그 호출 자체가 잠긴 경로 안에 있고,
잠긴 경로를 고칠 수 있는 사람은 호출을 지울 수도 있고 태그를 약한 verify 위로 옮길 수도 있습니다
(MEASURED, D2 DESIGN.md 0.2절과 attacks/RESULTS.md). 진짜 방어는 절차입니다. Step 6과 Step 7 작성자가
다른 사람이고(docs/experiment.md 3.2절 4번), CI가 Step 7 앞에서 `delta-lock` 태그 안의 `verify_delta_lock`을
돌립니다. 이 절에서 코드가 할 수 있는 일은 끝났고, 나머지는 0절과 3절에 적습니다.

0절에 수정별 판정이 있습니다. 나머지 절은 D2의 문서를 D3의 측정값으로 갱신한 것입니다.

입장은 하나입니다. 모듈은 "그 코드가 무엇을 볼 수 있는가"로 나눕니다. Step은 얇은 스크립트이고 패키지가 아닙니다.
설계 A의 Step 정렬은 E6 같은 변경에서 여러 디렉터리를 건드렸고(READ, design-A/replay.md), 설계 B의 데이터 흐름은
한 Step을 읽는 데 패키지 여섯 곳을 열게 했습니다(READ, design-B/DESIGN.md 4절 1번). 설계 C의 얇은 코어는 가장 작았지만
파일 이름이 흩어져 E8에서 12개 파일이 바뀌었습니다(READ, design-C). D는 C의 얇은 코어를 쓰고, 출처에 관한 것만
`provenance/`로 모으고, 이름은 `paths.py` 한 곳에 둡니다.

스켈레톤은 세 이음매만 만들었습니다. S1 눈가림과 출처, S2 이어 하기, S3 잠금입니다.
MEASURED입니다. 패키지 1616줄, `run_step7.py` 63줄, 테스트 337줄, pyright 0 errors, pytest 29 passed,
공격 91건 중 73건 차단입니다(design-D3-only, OLD 참조 행 제외). D는 1548줄, 295줄, 26 passed, 82건 중 66건,
D2는 1719줄, 337줄, 29 passed, 94건 중 76건이었습니다.

## 0. 세 가지 수정과 D3의 판정

| 수정 | 한 일 | 판정 | 근거가 되는 측정 하나 |
|---|---|---|---|
| 1 이름 | `BlindingError`를 없애고 `provenance/prereg.py`의 `DeltaLockRequired` 하나로 합침 | **닫힘** (D2에서 유지) | 스켈레톤 코드와 테스트에서 GLOSSARY `_Avoid_` 낱말 적중이 0건입니다(MEASURED, 0.3절) |
| 2 데이터셋 manifest | manifest는 `Run.dataset_manifest()`만 발급하고, 점수기가 인자로 받지 않고 직접 가져와 쌍마다 다시 따짐 | **대체로 닫힘** (D2에서 유지) | "호출자가 자기 manifest를 준다"가 점수기에서 `ProvenanceError`입니다. `object.__new__`로 manifest를 위조해도, ImagePair 안의 sha를 위조해도 막힙니다. 점수기를 아예 안 쓰는 경로는 그대로 열려 있습니다(MEASURED) |
| 3 자기 자신을 못 보는 verify | **뺐습니다.** `imputation/_tagged.py`와 그 호출 전부를 지웠습니다 | **구조로는 포기, 절차로 적음** | `provenance/lock/verify.py`를 약하게 고치는 것과, 그 수정을 잠긴 경로 편집과 묶는 것과, 태그를 약한 verify 위로 옮기는 것 셋 다 D3에서는 걸리는 모듈이 없습니다(MEASURED, NOT blocked, attacks/RESULTS.md I7). docs/experiment.md에는 이것을 절차로 적어야 합니다 |

### 0.1 수정 2가 바꾼 자리

D의 서명은 `load_image_pairs(records, manifest, descriptor)`였습니다. manifest가 호출자의 인자였기 때문에,
shortcut image를 데이터셋 기록이라고 주면서 그에 맞는 manifest를 같이 만들면 출처 검사를 통과했습니다.

D2는 세 가지를 바꿨습니다.

1. `DatasetManifest` 타입을 만들고 생성자를 비공개로 했습니다. `Run.dataset_manifest()`만 발급합니다.
   로더는 `DatasetManifest`가 아니면 `ProvenanceError`를 냅니다. pyright도 `dict`를 거부합니다(MEASURED T6).
2. `ImagePair`가 자기를 발급한 manifest 파일의 sha256(`manifest_sha256`)을 들고 다닙니다.
3. 점수기는 manifest를 인자로 받지 않습니다. `score_cells`가 `run.dataset_manifest()`를 직접 부르고
   `manifest.require(pair)`로 쌍마다 네 가지를 다시 따집니다. 쌍의 manifest sha, 커밋된 manifest 안의 id,
   clean 픽셀의 sha, 그리고 shortcut이 `apply_shortcut(descriptor, clean)`과 비트 단위로 같은지입니다.

커밋된 파일 쪽 고정못은 셋입니다. 작업 복사본이 HEAD와 같아야 하고, 파일의 sha256이 `prereg-v1` 태그 안
`configs/prereg.yaml`의 `dataset_manifest_sha256`과 같아야 하고, `write_once`가 두 번째 판본을 거부합니다.
그래서 manifest를 고쳐서 커밋해도 막힙니다(MEASURED, `hashes to 6b071053b69f, but tag prereg-v1 registered 0e5c...`).

**그래도 뚫리는 것.** 두 가지를 측정했습니다.

- `prereg-v1` 태그를 같이 옮기면 통과합니다. manifest를 다시 쓰고 그 sha를 prereg.yaml에 다시 적고
  `git tag -f prereg-v1`을 하면 `dataset_manifest()`가 받아들입니다(MEASURED, NOT blocked).
  `delta-lock`에는 있는 원격 태그 대조가 `prereg-v1`에는 없기 때문입니다. 넣으면 push 없이 옮기는 것은 막히고,
  force push는 여전히 통과합니다(I7에서 측정된 그대로).
- 점수기를 거치지 않으면 아무것도 막지 않습니다. 위조한 쌍을 `counterfactual_imputation`에 바로 넣으면
  erased region이 진짜 쌍의 actual imputation과 같습니다. 다만 그 길로는 road row도 shard도 생기지 않습니다.
  문서 3.2절이 인정한 "손으로 만들어 `model.predict`에 넣는" 구멍과 같은 종류입니다.

### 0.2 수정 3을 뺀 이유와, D3에 남긴 절차

D2는 `imputation/_tagged.py`로 `delta-lock` 태그 시점의 패키지를 임시 폴더에 풀고 별도 프로세스에서
`verify_delta_lock`을 한 번 더 돌렸습니다. `LeakedImputation.__init__`과 `score_cells._guard`가 불렀고,
둘 다 잠긴 경로 안에 있었습니다. D2 DESIGN.md 0.2절이 실험으로 답한 세 질문은 이것이었습니다. (a) 작업 트리
코드는 태그 코드의 결과를 프로세스 경계 너머로 믿지 않고 종료 코드와 json 한 줄만 받고, 비교 대상 해시는 작업
트리가 `git rev-parse`로 직접 다시 읽었습니다. (b) 태그를 붙인 시점에 이미 verify가 약했던 경우는 구조로 못 막고,
태그 안 `verify.py`의 blob id를 기록해서 보이게만 만들었습니다. 태그를 약한 verify 위로 옮기고 force push하면
그 기록도 약한 것으로 바뀌어 통과했습니다(MEASURED, NOT blocked, D2 attacks/RESULTS.md). (c) 기계가 사는 값.
코드 109줄(`_tagged.py` 98, 호출 쪽 11)로 패키지가 11.0% 늘었고, 검사 한 번의 비용이 두 배가 됐습니다(MEASURED).
사는 것은 하나였습니다. D에서는 `verify.py`를 약하게 고치면 어떤 자동 검사에도 흔적이 남지 않았는데, D2에서는
그 수정이 효과를 내려면 잠긴 경로를 함께 고쳐야 하고 그 순간 태그 안의 verify가 거부한다는 점이었습니다.

**그런데 그 값이 가짜였습니다.** 잠긴 경로를 고칠 수 있는 사람은 `imputation/_tagged.py` 호출 자체를 지울 수도
있었습니다(D2 MEASURED, NOT blocked, "the Step 7 author deletes the tagged check"). 그 수정은 잠긴 경로 안에
있으므로 흔적은 남지만, "막는다"가 아니라 "CI나 리뷰어가 태그 코드를 한 번 돌리면 보인다"로 바뀐 것이고, 그 CI는
구조가 아니라 사람이 설정하는 저장소 밖의 일입니다. 태그를 약한 verify 위로 옮기는 공격도 못 막았습니다. 즉 수정 3이
실제로 막는 공격은 하나도 없었고, 두 벌의 verify가 있다는 사실 자체가 복잡성과 109줄의 대가만 늘렸습니다.

**D3의 결정.** `imputation/_tagged.py`와 그것을 부르는 코드 전부를 지웠습니다. `provenance/lock/verify.py`를
약화시키는 공격, 그것과 잠긴 경로 편집을 같이 하는 공격, `delta-lock` 태그를 약한 verify 위로 옮기는 공격 세
가지는 D3에서 전부 NOT blocked이고 그래야 정직합니다(MEASURED, attacks/RESULTS.md I7). 실제 방어는 절차입니다.
Step 6 작성자와 Step 7 작성자가 다른 사람이고(docs/experiment.md 3.2절 4번), CI가 Step 7 시작 전에 `delta-lock`
태그 안의 코드로 `verify_delta_lock`을 한 번 돌리고, 태그 뒤에 `provenance/` 아래 생긴 diff는 리뷰어가 봅니다.
이 저장소에는 아직 CI가 없습니다. 이 절차는 설정하지 않으면 존재하지 않는 약속일 뿐입니다.

### 0.3 수정 1과 `_Avoid_` grep 결과

`BlindingError`는 GLOSSARY.md의 `눈가림` 항목이 `_Avoid_: 블라인드, blinding`이라고 적은 이름이었습니다.
`provenance/prereg.py`에 이미 있던 `DeltaLockRequired`로 합쳤습니다. 같은 뜻의 예외가 두 개일 이유가 없고,
Step 7 작성자가 보는 메시지도 "delta-lock이 필요하다"가 맞습니다. 줄 수는 늘지 않았습니다.

그다음 GLOSSARY.md의 모든 `_Avoid_` 줄에서 낱말을 뽑아 스켈레톤, 토이, DESIGN.md, RESULTS.md에 대해 grep했습니다
(스크립트는 한 줄 루프, MEASURED). 고친 것은 여섯 군데입니다.

| 낱말 | 자리 | 한 일 |
|---|---|---|
| blinding | `imputation/__init__.py`, `scoring/cells.py`, `tests/test_seams.py` | `DeltaLockRequired`로 바꿈 |
| blind | `provenance/lock/verify.py`의 `(not blind)` | `(docs/experiment.md 3.2 눈가림)`으로 바꿈 |
| patch | `types.py`의 `on a square patch` | `on a square watermark area`로 바꿈 |
| score row | `types.py`의 `RoadRow` docstring | GLOSSARY의 `road row`로 바꿈 |
| main condition | `types.py`의 `ShortcutDescriptor` docstring | `주 조건 pc=100%`로 바꿈 |
| ε | DESIGN.md 네 곳, `counterfactual_imputation`의 지역 변수 `z` | `stored noise`로 바꾸고 변수는 `out`으로 바꿈 |
| 표시 | DESIGN.md 첫 줄의 "표시 규칙" | "라벨 규칙"으로 바꿈 |

남은 적중은 넷이고 전부 부분 문자열이거나 뜻이 다릅니다. 근거를 답니다.

- `certain pair`는 `order-certain pairs`(GLOSSARY의 용어)와 `uncertain pairs`, `certain=false`에만 걸립니다.
  `certain`은 `pairs.json`의 열 이름이고 설계 브리프가 그 이름을 정했습니다.
- `z`는 `size`, `frozen` 같은 낱말 안에 걸립니다. 코드에 홀로 쓰인 `z`는 없습니다. `z_cf`는 남겼습니다.
  `_Avoid_`가 막은 것은 counterfactual imputation을 `z`라고 부르는 것이고, `z_cf`는 그 이름이 아닙니다.
- `patch`는 RESULTS.md의 "replaced `apply` at runtime" 설명을 고친 뒤 한 군데도 없습니다.
- `blinding`은 RESULTS.md의 비교표에서 "D에서 쓰던 이름이 이것이었다"고 인용하는 한 줄에만 남습니다. 일부러 남겼습니다.
- 바로 위의 표 자체가 낱말들을 적고 있으므로 grep은 이 문서에서도 적중합니다. 금지된 낱말을 보고하는 문서라서 그렇습니다.

## 1. 구조

### 1a. 디렉터리

`(스텁)`은 docstring만 있는 파일입니다. 나머지는 전부 동작하고 공격을 받았습니다(MEASURED).

```
roadleak_d/
  types.py              ImagePair, DatasetManifest, ShortcutDescriptor, apply_shortcut, load_image_pairs,
                        ErasedRegion, StoredNoise, RoadSpec, RoadRow, ModelRole, erased_region, draw_stored_noise
  paths.py              out/<run>/ 아래 모든 파일 이름과 LOCKED_PATHS
  provenance/
    gitio.py            읽기 전용 git 질의
    prereg.py           Prereg, Undecided, DeltaLockRequired, SOURCE_TAG (값마다 소유 태그)
    run.py              Run -> Preregistered, write_once, dataset_manifest
    lock/schema.py      LockFile, GatePassedModels, OrderCertainPairs
    lock/write.py       write_lock, select_gate_passed
    lock/verify.py      verify_delta_lock, DeltaLockClearance 발급 (Step 6 작성자 소유)
    lock/read.py        DeltaLockValues, changed_since_lock
  imputation/
    __init__.py         Imputation, CounterfactualImputation, LeakedImputation, counterfactual_imputation,
                        leaked_part_size, identity_gap
    _nli.py             비공개 L_M 풀이
  scoring/
    key.py              Model, AttributionMaps, cell_inputs, cell_key
    cells.py            자체 ROAD 루프, shard 쓰기, 이어 하기 판정
    collect.py          행 수 검사, manifest 쓰기와 검증
  step7/
    __init__.py         물리 봉인. run_step7 외의 importer는 ImportError
    imputations.py      ActualImputation, PlaceboImputation
    selfcheck.py        진짜 Quantus와 1e-9 비교
  attribution/          (스텁) Captum 지도와 random ranking
  models/               (스텁) 학습과 gate
  analysis/
    pairs.py            pairs.json 쓰기 (OrderCertainPairs)
    verdict.py          (스텁) 판정표. 잠기는 경로
run_step7.py            step7을 import할 수 있는 유일한 바깥 파일
tests/audit.py          import 경계 감사 B1-B4
tests/test_boundary.py  감사를 pytest에서 돌림
tests/test_seams.py     세 이음매 테스트 27개
```

패키지의 `.py` 파일은 26개입니다(`__init__.py` 7개와 스텁 3개 포함, MEASURED `find skeleton/roadleak_d -name '*.py' | wc -l`; D2는 27개였고 `_tagged.py` 하나가 빠졌습니다).

### 1b. 핵심 타입, 만드는 곳, 읽는 곳

| 타입 | 만드는 곳 | 읽는 곳 | 어기면 |
|---|---|---|---|
| `ImagePair(id, label, clean, shortcut, clean_record_sha256, manifest_sha256, descriptor)` | `types.load_image_pairs`만 | 모든 Step | 직접 생성은 `ProvenanceError` (MEASURED) |
| `DatasetManifest(entries, sha256)` | `Run.dataset_manifest()`만 | 로더와 점수기 | 직접 생성도 위조도 `ProvenanceError` (MEASURED) |
| `ShortcutDescriptor(size, alpha, color, corner)` | 데이터 로더 | `apply_shortcut`, `PlaceboImputation`, 셀 키 | 바뀌면 셀 키가 바뀜 (MEASURED) |
| `ErasedRegion(pair_id, k, idx)` | `scoring/cells.py` 루프만 | imputation | 루프 밖에서는 만들 이유가 없음 |
| `StoredNoise(noise_seed, pair_id, k, values)` | 루프만 (`draw_stored_noise`) | `counterfactual_imputation` | leaked imputation은 stored noise를 받지 못함 |
| `CounterfactualImputation` | 누구나 | 루프 | `@final`, 상속은 타입 오류 (MEASURED T3) |
| `LeakedImputation` 하위형 | `step7/`만, `DeltaLockClearance`와 태그 안 verify의 통과 필요 | 루프 | `DeltaLockRequired` 또는 `TaggedVerifyError` (MEASURED) |
| `RoadRow` 10개 열 | 루프 | collect, analysis | 채움 배열 열이 없음 |
| `RoadSpec(ks, sigma, tie_seed, batch)` | Step 스크립트가 prereg 값으로 | 루프, 키 | `batch`는 키에서 빠짐 |
| `Model(id, role, checkpoint_sha256, predict)` | `Model.from_checkpoint` | 루프, 잠금 | 해시와 predictor가 같은 바이트에서 나옴 |
| `AttributionMaps(name, maps, sha256)` | `attribution/` (스텁) | 루프, 키 | 지도 내용의 해시가 키에 들어감 |
| `Run` / `Preregistered` | `Run.new`, `Run.preregistered` | 모든 쓰기 | prereg-v1 전에는 Step 3 이후 함수에 못 넘김 (MEASURED T4) |
| `DeltaLockClearance` | `provenance/lock/verify.py`만 | step7, 루프, read | 위조는 `LockError` (MEASURED) |
| `LockFile` 10개 필드 | `lock/write.py` | `verify`, `read` | 모르는 키는 `LockError` (MEASURED) |
| `OrderCertainPairs` | `analysis/pairs.py` | lock, verdict | 불확실 쌍을 지우면 수가 안 맞아 `LockError` |
| `GatePassedModels` | `select_gate_passed`만 | write, run_step7 | 손으로 고른 부분집합을 넣을 인자가 없음 (MEASURED) |
| `DeltaLockValues` | `DeltaLockValues(clearance)` | Step 7, 8, 9 | 값마다 태그가 `SOURCE_TAG`로 고정됨 |

### 1c. Step 0-9와 모듈

입력과 출력은 docs/experiment.md 3.1절 그대로입니다(READ).

| Step | 모듈 | 입력에서 출력 | 이 Step의 문턱 |
|---|---|---|---|
| 0 | `provenance/prereg.py`, `paths.py` | `configs/prereg.yaml`, 태그 prereg-v1 | 빈 값은 `Undecided` |
| 1 | `imputation/identity_gap` | `checks/identity.json`, `checks/impl-compare.json` | float64 강제 |
| 2 | `imputation/leaked_part_size` | `checks/exposure.json` | 스칼라만 나옴 |
| 3 | `models/`, `attribution/` (스텁) | `pilot/`, prereg 갱신, 태그 prereg-v2 | actual 계열은 만들 수 없음 |
| 4 | `models/` (스텁) | `models/gate.json` | `write_once` |
| 5 | `scoring/`, `analysis/pairs.py` | `maps/`, `scores/counterfactual/`, `pairs.json`, 그리고 그 manifest | 채움은 counterfactual 하나뿐 |
| 6 | `provenance/lock/` | `lock.json` | 모델 목록은 규칙으로 도출 |
| 7 | `step7/`, `run_step7.py` | `scores/actual/`, `manifest.json`, `checks/step7-selfcheck.json` | clearance, 태그에서 읽기, Quantus 자체 검사 |
| 8 | `analysis/` (스텁) | `analysis/` | `collect`가 manifest와 행 수를 봄 |
| 9 | `analysis/verdict.py` (스텁) | 보고서 | 잠긴 경로라 태그 뒤 수정이 막힘 |

### 1d. 이미 정한 다섯 가지를 구현한 자리

- **D1 이어 하기와 깨끗한 트리.** 규칙을 바꾸지 않았습니다. parquet shard는 저장소의 실제 `.gitignore`가 무시하므로
  `git status --porcelain`에 안 나옵니다. Step 7을 중간에 끊고 다시 시작해도 `verify_delta_lock`이 통과합니다
  (MEASURED, TOY_OUTPUT.txt의 `git status mid-run` 줄과 attacks I6의 "interrupt Step 7" 행). 작은 json은 점수가 다 끝난 뒤에
  한 번 쓰고 커밋합니다. Step 7 끝에 `manifest.json`이 모든 shard의 sha256을 적고 `collect`가 그것을 검사합니다.
- **D2 잠기는 코드.** `lock.json`의 `locked_paths`가 `imputation/`, `scoring/`, `step7/`, `analysis/verdict.py`의
  git 해시를 적습니다. `verify`가 HEAD에서 다시 계산합니다(MEASURED, 태그 뒤 `imputation/` 수정이 차단됨).
  `analysis/`의 다른 파일과 Step 스크립트는 잠기지 않고 `changed_since_lock`이 보고합니다(MEASURED).
- **D3 verify의 자리.** `provenance/lock/verify.py`입니다. `step7`이 부릅니다. clearance는 여기서만 발급됩니다.
  Step 7 작성자가 검사를 약하게 하려면 `provenance/`를 고쳐야 하고 그 커밋이 diff에 보입니다. 다만 막히지는 않습니다(2절 I7).
  D2가 넣었던 두 번째 검사(태그 안 코드로 다시 verify를 돌리는 것)는 빠졌습니다. 0.2절이 그 이유입니다.
- **D4 Step 7 수락 검사.** `selfcheck.py`가 진짜 `noisy_linear_imputation(shortcut, idx, noise=sigma)`를 부릅니다.
  전역 RNG 상태를 저장하고 복원합니다. 같은 상태에서 noise=sigma와 noise=0을 두 번 불러 Quantus가 쓴 stored noise를 얻고,
  그것으로 만든 scale 1 ActualImputation을 Quantus 결과와 비교합니다. 우리 풀이끼리의 비교가 아닙니다.
  MEASURED, 100행에서 최대 차이 4.44e-16입니다.
- **D5 lock.json과 pairs.json.** 필드는 `schema_version`, `run`, `pairs_sha256`, `gate_passed_models`(id와 체크포인트 sha256),
  `summary_range_sha256`(prereg-v2 태그에서 읽은 값), `equivalence_bound`, `direction_prediction`, `placebo_size_rule`,
  `locked_paths`, `counterfactual_manifest_sha256`입니다. `pairs.json`은 `{a, b, certain, counterfactual_diff_ci95}`의 목록과
  `n_certain`, `n_uncertain`입니다. 불확실 쌍은 `certain=false`로 남습니다. N은 고르지 않았습니다.
  `prereg-v2`에서 읽고 미정이면 `Undecided`가 납니다(MEASURED).

### 1e. 알려진 구멍을 구조로 막은 방법

설계 A, B, C는 모두 `ImagePair(clean=shortcut, shortcut=shortcut)`를 공개 점수기에 넣어 actual imputation을 얻을 수 있었습니다
(READ, 세 RESULTS.md). D는 `ImagePair`의 생성자를 비공개로 만들고 `load_image_pairs`만 발급하게 했습니다.
D2는 거기에 manifest의 출처를 묶었습니다. 0.1절에 자세히 적었습니다.

MEASURED입니다. 손으로 만든 `ImagePair`는 `ProvenanceError`입니다. `object.__new__`로 생성자를 건너뛰어도 점수기가
`clean image sha256 ...은 커밋된 manifest의 것이 아니다`로 막습니다. 자기 dict를 manifest라고 주면 로더가 거부하고
pyright도 거부합니다. `DatasetManifest`를 `object.__new__`로 위조하면 로더는 통과하지만 점수기가 거부합니다.
ImagePair 안의 manifest sha를 커밋된 값으로 위조해도 픽셀 해시에서 걸립니다. 커밋된 manifest를 바꿔치기하면 `Immutable`입니다.

**그래도 남는 것.** 0.1절의 두 가지입니다. `prereg-v1` 태그를 같이 옮기는 것과, 점수기를 아예 거치지 않는 것입니다.

## 2. 불변식별로 막는 구조와 남는 우회

행 번호 근거는 `attacks/RESULTS.md`입니다. 전부 MEASURED입니다.

| 불변식 | 막는 구조와 메커니즘 | 남는 우회 |
|---|---|---|
| I1 눈가림 | `step7/__init__.py`의 import 관문(ImportError), `LeakedImputation.__init__`이 요구하는 clearance와 태그 안 verify와 "step7 안에 정의되어야 한다"는 검사, `score_cells`의 overload(타입), 점수기가 직접 가져오는 `DatasetManifest`로 쌍마다 하는 출처 검사 | 첫 import 뒤의 `importlib`는 캐시를 돌려줌. `prereg-v1` 태그를 옮기면서 manifest를 다시 쓰는 것. Step 5 코드가 `_nli`를 공개 경로로 다시 계산해 손으로 더하고 `model.predict`를 직접 부르는 것(문서 3.2절이 인정한 구멍). `model.predict`는 공개여야 함 |
| I2 float64와 같은 stored noise | `ImagePair`가 float64만 받음, 루프가 stored noise를 혼자 뽑아 z_cf를 건네줌, 채움 출력의 dtype과 kept region을 루프가 검사, float32 캐스트는 한 줄이고 감사 B4가 지킴 | step7 안의 채움이 erased region에 자기 난수를 더하는 것은 런타임에서 안 막힘. scale 1은 자체 검사가 잡지만 placebo는 못 잡음. predictor 내부의 반올림은 볼 수 없음 |
| I3 자체 ROAD 루프 | 감사 B3이 두 파일 밖의 quantus import와 `.ROAD` 속성 접근을 막음. 별칭 형태도 잡힘 | `importlib.import_module("quantus").ROAD`는 못 잡음 |
| I4 숫자는 prereg에서 | `Prereg.__getitem__`이 미정 값에 `Undecided`, 잠금 소유 값에 `DeltaLockRequired`, 태그 소유 값에 `WrongSourceTag`를 냄. `SOURCE_TAG` 한 표가 출처를 정함 | 모듈 상수 `SIGMA = 0.02`는 안 잡힘. D는 숫자 리터럴 lint를 일부러 넣지 않았음(A와 C에서 우회가 쉬웠음, READ). 태그 뒤 값 변경의 기록(R342)은 사람 몫 |
| I5 out/ 불변 | `write_once`가 이미 있거나 index나 HEAD에 있는 경로를 거부, 입력이 다르면 `StaleCell`, 저장소의 기존 pre-commit 스크립트 | 평범한 `open()`은 라이브러리가 못 막음(스테이징하면 `check_out_immutable.sh`가 exit 1, MEASURED). git이 무시하는 parquet은 훅이 못 보고 manifest만 잡음 |
| I6 이어 하기 | 셀 키가 체크포인트 해시, 지도 해시, 사진과 출처 해시(manifest sha 포함), spec, noise seed, 채움 설명(태그 verify의 blob id 포함), Quantus 버전, CODE_SALT를 덮음. 다르면 `StaleCell`이고 shard는 그대로 둠 | 코드 변경은 키에 없음(CODE_SALT는 손으로 올림). 잠금 뒤에는 `locked_paths`가 잡지만 잠금 전에는 못 잡음. `Model(...)`을 직접 만들어 남의 해시를 적는 것. 픽셀이 바뀐 경우는 이제 셀 키가 아니라 manifest 검사가 먼저 막음(MEASURED, `StaleCell`에서 `ProvenanceError`로 바뀜) |
| I7 잠금 값은 정해진 태그에서만 | `verify`가 태그, blob, 깨끗한 트리, 조상, 원격 태그, summary range 해시, `locked_paths` 해시, counterfactual manifest 해시를 봄. `DeltaLockValues`가 값마다 태그를 고정 | 태그를 옮기고 force push하면 통과함. `require_push=False`면 원격 검사가 없음. `provenance/`는 여전히 안 잠김, `verify.py`를 약하게 고쳐도 걸리는 모듈이 없음(D3는 두 번째 verify를 포기함). git이 무시하는 shard를 지워도 verify는 통과하고 manifest만 잡음 |
| I8 통과 모델은 전부 | `select_gate_passed`가 gate.json과 prereg-v2의 모델 수를 맞추고 규칙으로 목록을 만듦. `write_lock`에 부분집합 인자가 없음. `run_step7`이 잠금 목록과 정확히 같은지 봄. 루프가 모델 id와 체크포인트를 잠금과 대조 | 커밋된 gate 값 하나를 뒤집는 것은 수 검사를 통과함. 분석 스크립트가 일부 모델 행을 안 읽는 것은 아무 모듈도 소유하지 않음 |

I8에 대해 구조가 할 수 있는 말은 이것뿐입니다. 잠금 뒤에는 목록을 못 바꿉니다. 잠금 전의 gate 값은 Step 4가 쓴 숫자를 믿습니다.

## 3. 정직한 약점

1. **`verify.py`를 약하게 고치는 것을 구조로는 막지 못합니다.** 가장 중요한 약점입니다. Step 7 작성자가 `verify.py`의
   검사 한 줄을 주석 처리하고 커밋하면 작업 트리 verify는 여전히 clearance를 냅니다(MEASURED). D2는 태그 안 코드로
   같은 검사를 한 번 더 돌려 봤지만, 그 호출 자체가 잠긴 경로에 있어서 호출을 지울 수 있는 사람과 검사를 약화시킬
   수 있는 사람이 같았고(D2 MEASURED, NOT blocked), 실제로 막는 공격이 없었습니다. D3는 그 둘째 검사를 지우고
   정직하게 절차로 적었습니다. 깨끗한 체크아웃에서 태그 코드를 돌리는 CI와, Step 6/7 작성자 분리와, 태그 뒤
   `provenance/` diff 리뷰가 그 절차입니다(0.2절). 이 저장소에는 아직 그 CI가 없습니다.
2. **`provenance/`가 잠기지 않습니다.** verify 자신을 잠글 수 없기 때문입니다. 1번과 같은 구멍입니다.
3. **`prereg-v1` 태그에 원격 대조가 없습니다.** 데이터셋 manifest의 고정못이 그 태그이므로, 태그를 옮기면 manifest를
   다시 쓸 수 있습니다(MEASURED, NOT blocked). `delta-lock`과 같은 `remote_tag` 대조를 넣으면 push 없는 이동은 막힙니다
   (GUESS, 약 5줄).
3. **import 관문은 첫 import만 봅니다.** 캐시된 모듈은 다시 검사하지 않습니다(MEASURED). 두 번째 벽인 clearance는 남습니다.
4. **셀 키에 코드가 없습니다.** CODE_SALT는 사람이 올립니다. src 트리를 키에 넣으면 개발 중 모든 편집이 shard를 무효로 만듭니다.
5. **스켈레톤이 옛 코드보다 큽니다.** MEASURED, 패키지 1616줄 대 현재 `src/roadleak` 425줄입니다. "코드는 적게"라는 목표와
   충돌합니다. 줄의 대부분은 출처, 잠금, 키입니다. 줄이려면 `provenance/lock`의 네 파일을 하나로 합칠 수 있지만,
   그러면 쓰기와 검사와 읽기가 한 파일에 모여 D3의 전제가 깨집니다.
6. **trace.csv의 159행이 `test`입니다.** 통계와 학습과 지도는 스텁이라 그 칸의 방어는 아직 약속입니다.
   `skeleton_backed`가 yes인 행은 90개입니다(MEASURED).
7. **manifest가 Step의 끝에만 써집니다.** 중간에 멈추면 manifest가 없고, 그 상태의 shard를 검증할 방법은 셀 키뿐입니다.
   D1이 요구한 규칙이라 그대로 뒀습니다.
8. **placebo 크기 규칙이 하나만 구현되어 있습니다.** 문서가 측도를 정하지 않았기 때문입니다. 다른 규칙은 예외를 냅니다.
9. **돌려보지 않은 것.** 진짜 CIFAR, Captum, torch, 진짜 원격(로컬 bare 저장소만 씀), mypy입니다.

## 4. 사람이 정해야 하는 것

스켈레톤에 들어간 값은 전부 임시입니다. 나는 아무것도 조용히 정하지 않았습니다.

| 항목 | 안과 대가 |
|---|---|
| 순서가 확실한 쌍의 최소 개수 N | 문서가 미정으로 둡니다. D는 고르지 않았고 `prereg-v2`에서 읽습니다. 값이 없으면 `Undecided`가 나서 판정 0을 계산할 수 없습니다(MEASURED). 낮게 시작하면 판정 0이 안 걸리고 높으면 판정 불가가 잦습니다 |
| equivalence bound의 값과 단위 | 임시 0.03입니다. 문서 6절이 임의값이라고 인정합니다(READ). 코드는 float 하나를 받기만 하므로 값이 바뀌어도 구조는 안 바뀝니다 |
| `locked_paths`의 범위 | D2는 네 경로입니다. 넓히면(`src/` 전체) Step 7 중 버그 수정이 막히고, 좁히면 분석 코드 변경을 못 잡습니다. `provenance/`는 넣을 수 없습니다 |
| placebo 크기를 맞추는 측도 | `l2_total_on_erased`만 구현했습니다. 다른 측도는 `PlaceboRuleError`입니다 |
| exposure 기준 | `leaked_part_size`는 전체 크기를 noise 크기로 나눈 값입니다. 칸당 기준으로 바꾸면 이 함수 한 줄과 Step 2가 바뀝니다 |
| 태그 이름과 두 번째 run | `delta-lock`은 이름이 하나뿐이라 run-002에서 다시 못 붙입니다. `delta-lock/run-002` 같은 형태를 쓰면 `paths.py` 한 줄과 lock-delta 스킬이 바뀝니다 |
| `require_push` | 기본값이 없습니다. 끄는 것은 인자로 보입니다. 운영에서 항상 True로 할지는 사람이 정합니다 |
| 원격 태그 보호 | force push를 막는 유일한 방법이고 저장소 밖 설정입니다(MEASURED, 막지 못함) |
| gate를 재는 사진 | 문서에 없습니다. test로 재면 통과 모델이 측정 사진 위에서 골라집니다 |
| 판정 4의 분모와 판정 1 조건의 적용 단위 | R249와 R257이 비어 있습니다. `verdict.py`를 쓰기 전에 정해야 합니다 |
| 숫자 리터럴 lint를 넣을지 | D는 뺐습니다. 넣으면 I4의 모듈 상수 우회를 조금 줄이고, 테스트 한 파일과 거짓 양성이 늡니다 |
| `prereg-v1`에 원격 태그 대조를 넣을지 | 0.1절의 남은 구멍을 줄입니다. 오프라인 실행에서 `require_push=False`가 하나 더 필요해집니다 |
| `verify.py` 약화를 잡는 CI를 둘지 | D3가 구조로 포기하고 절차로 넘긴 유일한 항목입니다. 깨끗한 체크아웃에서 태그 안 `verify_delta_lock`을 Step 7 전에 돌리는 것이고, 저장소 밖 설정이라 아직 없습니다(0.2절) |

## 5. 현재 코드에서 D로

| 현재 | 판정 | D에서의 자리와 이유 |
|---|---|---|
| `imputation/__init__.py` | split | `ImagePair`와 영역과 stored noise는 `types.py`, 채움은 `imputation/__init__.py`. 한 모듈이 세 일을 했음 |
| `imputation/_nli.py` | keep | `imputation/_nli.py` 그대로. 감사 B2가 import를 제한 |
| `road.py` | split | 루프와 collect는 `scoring/cells.py`와 `scoring/collect.py`, 키는 `scoring/key.py`. `Spec.digest`는 drop |
| `clearance.py` | drop | `DeltaLockClearance`가 대체. 토큰은 같고 쓸 때마다 git으로 다시 검사 |
| `step7/lock.py` | split | `provenance/lock/`의 네 파일. 검사 항목이 3개에서 13개로 늘었음 |
| `step7/__init__.py` | keep (바뀜) | 이름을 유지하고 import 관문을 넣음 |
| `config.py` | keep (확장) | `provenance/prereg.py`. `SOURCE_TAG`, `DeltaLockRequired` 추가 |
| `ranking.py` | keep | `attribution/` (스텁) |
| `watermark.py` | split | `types.apply_shortcut`과 `ShortcutDescriptor`로. 설정이 출처 기록의 일부가 되었기 때문 |
| `tests/test_invariants.py` | drop | `tests/audit.py`와 `tests/test_boundary.py`가 대체. 정규식 이름 검사는 위조가 쉬움 |
| `tests/test_env.py` | keep | 문서 2절이 요구 |
| `tests/test_road.py` | split | 루프 테스트와 셀 키 테스트. 옛 digest 테스트는 drop |
| `tests/test_step7_lock.py` | split | `tests/test_seams.py`의 S3 절로 확장 |
| `tests/test_exposure_window.py`, `test_imputation.py`, `test_ranking.py`, `test_config.py`, `test_watermark.py` | keep | 경로만 바뀜 |
| `scripts/check_out_immutable.sh`, `.githooks/pre-commit`, CI | keep | I5의 2차 방어선입니다(MEASURED, exit 1) |
| lock-delta 스킬 | 고쳐야 함 | `roadleak.step7.lock.verify_delta_lock`이 `roadleak_d.provenance.lock.verify.verify_delta_lock`로, `road.collect`가 `scoring.collect.collect`로 바뀜. `write_lock`이 pairs.json과 counterfactual manifest를 먼저 요구함 |
| prereg-change 스킬 | 거의 그대로 | `SOURCE_TAG`를 보면 값이 어느 태그 소유인지 알려 줄 수 있음(GUESS) |
| new | | `types.py`, `paths.py`, `provenance/*`, `scoring/key.py`, `scoring/collect.py`, `step7/selfcheck.py`, `analysis/pairs.py`, `run_step7.py`, `tests/audit.py` |

## 6. NEW_TERMS

GLOSSARY.md에 없는 개념입니다. 쓰려면 먼저 용어집에 올려야 합니다. 나는 이름을 코드에 썼고 여기 적습니다.

| 이름 | 뜻 | 왜 필요한가 |
|---|---|---|
| shortcut descriptor | shortcut image를 만든 설정(크기, 세기, 색, 위치) | 출처 검사와 셀 키가 이 값을 기록해야 함 |
| dataset record | 데이터셋이 준 clean image 한 장과 그 label | 로더가 무엇을 받았는지 가리킬 이름이 필요함 |
| dataset manifest | id마다 clean image의 sha256을 적은 파일 | shortcut image가 clean image인 척하지 못하게 하는 기준 |
| cell | (모델, noise seed, ranking, 채움) 하나 | 이어 하기의 단위. GLOSSARY에는 road row만 있음 |
| cell key | 셀의 입력 전부를 덮는 sha256 | 오래된 셀을 재사용하지 않는 근거 |
| shard | 셀 하나의 점수 행을 담은 parquet 파일 | git이 무시하는 큰 산출물 |
| shard manifest | shard의 sha256 목록 파일 | git이 못 보는 산출물의 무결성 기준 |
| locked path | lock.json이 해시를 적는 코드 경로 | D2가 필요로 하는 이름 |
| leaked imputation | leaked part scale이 0이 아닌 채움 전부 | actual imputation과 placebo imputation의 상위 개념 |
| code salt | 루프나 풀이의 뜻이 바뀔 때 사람이 올리는 문자열 | 셀 키에 코드가 없다는 사실을 드러내는 이름 |

10개입니다. `tagged attestation`은 D2의 개념이었고 D3는 수정 3을 뺐으므로 뺐습니다.

## 7. 파일 위치

- `DESIGN.md` 이 문서
- `trace.csv` 348행 (type 3, import 6, runtime 81, test 159, human 93, none 6, skeleton_backed yes 90).
  D3에서 바뀐 행은 없습니다. R173-R176의 메커니즘은 그대로 `runtime`이고, D2가 추가했던 "태그 안 코드로 한 번 더 돈다"는
  사실만 빠졌습니다. `skeleton_backed`가 no에서 yes로 간 행도 없습니다(MEASURED)
- `skeleton/roadleak_d/`, `skeleton/run_step7.py`, `skeleton/tests/`
- `attacks/RESULTS.md`, `attacks/run_attacks.py`, `attacks/rows.json`, `attacks/run.log`, `attacks/typecheck/`
- `replay.md`
- `toy_run.py`, `toy_lib.py`, `TOY_OUTPUT.txt`
- 줄 수 (MEASURED `wc -l`): 패키지 1616 (D 1548, +4.4%; D2 1719), `run_step7.py` 63 (D, D2와 같음), 테스트 337 (D 295, D2와 같음).
  D2의 109줄(`_tagged.py` 98, 호출 11)을 뺐습니다. 수정 2가 남긴 약 50줄은 그대로입니다.
- `make_trace.py`, `scratch-repo/`
