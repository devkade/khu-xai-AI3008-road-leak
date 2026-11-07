# Exposure geometry

모델이 없어도 정해지는 부분입니다. 지운 칸이 shortcut 영역을 얼마나 덮는지(coverage), shortcut을 먼저 지우는 ranking 두 가지, 그리고 영역이 일부만 덮이는 k가 몇 개인지 셉니다.

## Sub-features

- **EG1.** `shortcut_area`: 오른쪽 아래 `size`×`size` 마스크.
- **EG2.** `shortcut_neighbor_ring`: 영역을 8방향으로 둘러싼 바깥 픽셀. 영역 자체는 뺌.
- **EG3.** `shortcut_first_map`: 영역 픽셀을 먼저 지우는 ranking. 영역 안은 읽기 순서로 결정적.
- **EG4.** `shortcut_neighbor_first_map`: 둘레 픽셀을 먼저 지우는 ranking.
- **EG5.** `coverage`: 지운 칸이 영역을 덮은 비율.
- **EG6.** `partially_covered_k`: 영역이 일부만 덮이는 k 목록. 12×12에서 14개, 8×8에서 6개, 16×16에서 24개.
- **EG7.** 영역을 완전히 덮으면 leaked part가 정확히 0, 일부만 덮으면 0보다 큼. 둘레만 지워 coverage 0이어도 leaked part는 0보다 큼.

## How to get to it (user POV)

- `roadleak.attribution.model_free`의 함수들. `roadleak.types.ShortcutDescriptor`, `erased_region`.
- 사용 Step. Step 2(모델 없는 확인), Step 5(ranking 이름), Step 3(요약 구간 후보).

## Driving it with scripts/drive_exposure.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. 합성 이미지 한 장(마젠타 12×12)과 `load_image_pairs`.

- **EG6.** k 눈금 전체와 홀수 5~49 구간에서 센다. 출력 `PASS partially covered k on the experiment grid, 12x12 14 (expected 14)` 등 6줄.
- **EG7.** 완전 덮임·부분 덮임·둘레만 지움을 각각 확인. 출력 3줄이 `PASS`.
- **EG5.** k가 커질수록 coverage가 줄지 않는지(단조) 확인.
- 측정 표는 `<run>/evidence/exposure/coverage_and_leak.tsv`에 남습니다.

## Gotchas

- **exposure 기준은 아직 정해지지 않았습니다.** `docs/experiment.md` 5절이 leaked part의 크기를 noise와 비교한다고만 적고, 전체 크기인지 칸당인지, 배수 기준이 얼마인지 정하지 않았습니다(#21). 이 drive는 기하까지만 확인하고 그 판단은 하지 않습니다.
- 둘레는 영역에 8방향으로 닿는 바깥 칸 25개입니다(모서리 L자). `shortcut_neighbor_first`는 이 25칸을 먼저 지우고, 그 뒤는 값이 0이라 `erased_region`의 tie seed가 순서를 정합니다. 그래서 "k가 커지면 영역으로 들어간다"는 보장이 없고, coverage 0은 k=2(20칸)에서 참입니다. k=5(51칸)면 둘레 25칸을 넘어 tie로 고른 26칸이 섞입니다.
- ranking은 **무엇이 먼저인지**만 정합니다. 그 뒤 칸들의 순서는 tie 처리에 맡기므로, 같은 seed면 같은 순서이지만 다른 seed면 달라집니다.
- ranking의 영역 안 순서는 읽기 순서입니다. method가 아니라 기하 확인용이라 동점 순서가 결과를 바꾸지 않습니다.
