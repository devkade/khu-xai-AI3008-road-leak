# Pairs (Step 5)

Step 5가 `pairs.json`을 씁니다. method 쌍마다 counterfactual 점수 차이의 구간을 내고, 0을 포함하지 않는 쌍만 순서가 확실합니다. 불확실한 쌍도 `certain: false`로 남겨서 파일이 그것을 숨기지 못하게 합니다.

## Sub-features

- **PA1.** method 쌍 6개를 한 번씩, 입력 순서와 무관하게.
- **PA2.** 차이가 확실한 쌍은 `certain: true`, 동점이면 `false`이고 구간이 0을 포함.
- **PA3.** `pairs.json`은 한 번만 쓰고, 다시 쓰면 거부. 불확실한 쌍도 파일에 남음.
- **PA4.** reference order: coverage를 평균해 높은 순서. random 통제는 제외.
- **PA5.** ROAD order와 reference order의 일치도를 계산(낮은 점수가 앞).

## How to get to it (user POV)

- `roadleak.analysis.pairs`의 `order_certain_pairs`, `write_pairs`, `coverage_by_method`, `reference_order`, `compare_with_road`.
- `roadleak.provenance.lock.schema.OrderCertainPairs`가 파일 스키마입니다.
- 사용 Step. Step 5(pairs.json), Step 6(해시로 잠금), Step 8~9(반전 판정과 V2).

## Driving it with scripts/drive_pairs.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. 합성 점수 표(사진 40쌍)와 합성 이미지 3장.

- **PA1~PA3.** `PASS six method pairs are listed once each`, `PASS a clear difference is certain`, `PASS an identical pair stays uncertain and is kept`, `PASS pairs.json keeps every pair, including the uncertain ones`.
- **PA4.** `PASS the reference order puts the shortcut-first ranking first`, `PASS the random control is not in the reference order`.
- **PA5.** `PASS the ROAD order is compared with the reference`.
- 증거: `<run>/evidence/pairs/reference_order.json`.

## Gotchas

- reference order는 coverage만 씁니다(모델 없음). 그래서 ROAD와 다를 수 있고, 그 불일치가 V2의 결과입니다. 일치하도록 맞추지 않습니다.
- `pairs.json`의 쌍 순서는 method 이름 정렬로 고정했습니다. 같은 입력이면 같은 파일이 나옵니다.
- 실제 Step 5는 이 함수들을 실제 counterfactual 점수로 부릅니다. 이 drive는 합성 표입니다.
