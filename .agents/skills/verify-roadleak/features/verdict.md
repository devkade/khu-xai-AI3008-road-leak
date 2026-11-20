# Verdict (Step 9)

`experiment.md` 4절의 판정표를 순수 함수로 구현했습니다. 입력은 숫자(구간, p값, 쌍 상태)이고 점수를 읽지 않습니다. `steps/step9_verdict.py`는 잠금 대상 경로입니다(규칙이 결과보다 먼저 고정됨).

## Sub-features

- **VE1.** bootstrap: 행(사진)을 다시 뽑음. `clusters`와 `pair_ids`를 주면 모델과 image pair를 독립으로 다시 뽑고 뽑힌 ID 목록을 모든 모델이 공유함. seed로 결정적.
- **VE2.** 구간은 percentile, p값은 양측 sign. Holm은 **설계된 개수**(6쌍, 4 method)를 쓰고 첫 실패에서 멈춤.
- **VE3.** response = actual − counterfactual, summary range ∩ exposure인 k에서 사진별로 짝지음. Step 7은 `actual-s0.5`, `actual-s1`, `placebo`를 함께 저장하므로 `actual_label`로 하나를 고릅니다. 기본값은 `"actual"`이고, 접두어가 아니라 **정확히 같은 이름**으로만 고릅니다. 이름이 없으면 `has no imputation named exactly {actual_label!r}`로 거부됩니다. "접두어가 두 개 이상을 가리키면 오류" 같은 접두어 로직은 소스에 없습니다.
- **VE4.** order margin = counterfactual 부호 × actual 차이. 음수면 반전.
- **VE5.** 판정 0~7을 0, 1, 2, 6, 3, 7, 4, 5 순서로 봄: 설계 미충족 → 반전+세 조건 → 반전만 → 동률화(반전 없이 순서가 확실한 쌍이 기존 ROAD에서 붙음) → 어느 method도 response 없음 → 양성 대조 미검출(반전 검출력 미확인) → response 있고 반전 없음 → 판정 불가.

## How to get to it (user POV)

- `roadleak.stats`의 `bootstrap`, `interval`, `sign_p_value`, `holm`, `response_by_method`, `order_margin_by_pair`, `summarise`, `per_photo`, `road_score_by_photo`, `Levels`, `is_monotone`, `is_placebo_flat`, `is_negative_control_flat`, `reversed_pairs`, `counterfactual_direction`.
- `roadleak.steps.step9_verdict`의 `VerdictInput`, `Interval`, `verdict`, `design_shortfall`, `check_input`. `VerdictInput`은 `monotone`/`placebo_flat`/`negative_control_flat`/`reversed_pairs`와 `order_tie_bound`/`tied_pairs`/`positive_control_detected`를 기본값 없이 요구합니다. 앞의 넷은 위 `stats` 함수들로, 뒤의 셋은 Step 8의 `_tied_pairs`와 `_positive_control`로 만듭니다. `check_input`은 `methods`가 비었거나, `interval_alpha`가 (0,1) 밖이거나, `responses`의 키 집합이 `methods`와 다르거나, 반전 쌍이 order-certain 쌍이 아니거나 95% 구간이 0 아래에 있지 않거나, 동률화 쌍이 order-certain 쌍이 아니면 `VerdictError`를 냅니다. `order_tie_bound`가 0 이하여도 `VerdictError`입니다.
- 사용 Step. Step 8(값 계산), Step 9(판정).

## Driving it with scripts/drive_verdict.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. 합성 구간과 합성 점수 표.

- **VE1, VE2.** `PASS the bootstrap is seeded`, `PASS the interval brackets the estimate`, `PASS Holm stops at the first failure with the designed count`.
- **VE3, VE4.** `PASS response is actual minus counterfactual`, `PASS a reversed pair has a negative order margin`. 이 drive는 `actual_label`을 따로 넘기지 않으므로 기본값(`"actual"`) 경로만 확인합니다.
- **VE5.** `PASS rows 0 to 7 are reachable` (각 행을 실제로 만듦), `PASS a reversal comes before a tie, and a tie before no response`, `PASS no response stays row 3 when the positive control is not detected`, `PASS an interval exactly on the bound counts as inside`.
- 증거: `<run>/evidence/verdict/verdict_rows.json`.

## Gotchas

- Holm의 n은 **설계된 6쌍/4 method**입니다. 순서 불확실로 빠진 쌍이 있어도 줄이지 않습니다(사전 등록 보호).
- equivalence bound가 0 이하이면 판정 대신 `VerdictError`입니다. "미정"이라는 별도 경로는 없고, 설계 미충족(판정 0)이 먼저 걸립니다. 값을 지어내지 않습니다.
- 판정 5는 "어느 행에도 해당하지 않음"입니다. 어느 구간이 막았는지 보고서에 적어야 합니다.
- 실제 값은 Step 5와 Step 7이 쓴 parquet 점수에서 나옵니다. 그 점수의 imputation 라벨(scale별, leak control)은 점수 파일이 아니라 커밋된 actual manifest를 `scoring.collect.actual_labels`로 읽어 정합니다. 이 drive는 합성 입력입니다.
