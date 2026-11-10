# ROAD 점수와 재개

모델 하나를 (noise seed × ranking × 채움) 칸마다 점수 매겨 parquet 샤드 하나씩 씁니다. 중단되어도 같은 호출을 다시 하면 빠진 칸만 계산합니다. 평균을 내기 전에 모든 칸의 행 수를 검사합니다.

## Sub-features

- **SC1.** 칸마다 샤드 하나. 행 수 = k 개수 × 이미지 쌍 수.
- **SC2.** 끝난 칸은 다시 호출하면 건너뜀.
- **SC3.** 지운 샤드는 그 칸만 다시 계산함.
- **SC4.** `collect`가 manifest를 먼저 확인하고, manifest와 샤드 집합이 어긋나거나 샤드가 바뀌면 `ManifestError`, 기대한 셀이 빠지면 `RowCountError`로 알림. `write_manifest(run, "actual", labels=..., selfcheck=...)`는 `labels`에 `by_scale`과 `leak_control`이 다 있고 `selfcheck` 결과가 있어야 하며, 아니면 `ManifestError`.
- **SC5.** 확률은 0과 1 사이.
- **SC6.** 셀 키가 가중치, attribution map, spec, 이미지 쌍, seed, imputation 설명, Quantus 버전, code salt를 덮으므로 입력이 바뀌면 `StaleCell`로 거부하고 새 run을 요구함. 옛 `Spec.digest`가 `ks`, `sigma`, `tie_seed`, 쌍 id만 해시하던 결함은 닫혔습니다. `RoadSpec`에는 더 이상 `digest`가 없고, `cell_inputs`가 위 모든 값을 하나의 키로 덮습니다.
- **SC7.** 샤드를 읽을 수 없게 덮어쓰면 `score_cells` 호출이 `CorruptCell`로 거부함(manifest와 무관하게 파일 자체를 읽지 못하거나 행 수가 다름).

## How to get to it (user POV)

- `roadleak.scoring.cells.score_cells(run, model=..., pairs=..., rankings=..., imputation=..., noise_seeds=..., spec=..., clearance=None)`와 `roadleak.scoring.collect`의 `collect`, `write_manifest`, `verify_manifest`, `actual_labels`. 에러: `StaleCell`, `CorruptCell`(`cells.py`), `ManifestError`, `RowCountError`(`collect.py`). `run`은 `Preregistered`입니다(`Run(repo, "run-001").preregistered()`, `prereg-v1` 태그 필요). `clearance`는 leaked imputation을 점수할 때만 필요합니다.
- 사용 Step. Step 3(파일럿), Step 5(counterfactual 점수), Step 7(actual 점수, 잠금 뒤).

## Driving it with scripts/drive_scoring.py

Preconditions: 합성 이미지 3장(`load_image_pairs`로 발급), 예측기(고정 난수 가중치), ranking 2개, `RoadSpec(ks=(10,50), sigma=0.01, tie_seed=0, batch=2)`, noise seed 1과 2.

- **SC1.** `score_cells`를 처음 호출. 출력 `PASS first run computes 4 cells (2 seeds x 2 rankings)`와 `PASS rows = cells x ks x pairs 24 rows`.
- **SC2.** 같은 호출을 다시. 출력 `PASS a finished run is skipped on re-run`.
- **SC3.** `1-r1-counterfactual.parquet`를 지우고 다시 호출. 출력 `PASS a deleted shard is the only cell recomputed`.
- **SC4.** 먼저 `write_manifest`로 manifest를 쓰고 `verify_manifest`로 확인(출력 `PASS the manifest covers every shard`), 그다음 샤드에 `b"x"`를 붙여 변조한 뒤 다시 `verify_manifest`(출력 `PASS the manifest catches a tampered shard`). 샤드를 지우는 것은 SC3입니다.
- **SC5.** 확률 범위를 `p_correct`에서 확인.
- **SC6.** 같은 칸에 다른 가중치, 다른 map, 다른 spec을 넣고 호출. 셋 다 `StaleCell`로 거부되어야 합니다. 출력 `PASS changed weights are refused, not reused` 등 3줄.
- **SC7.** 샤드를 `b"not parquet"`로 덮어쓰고 `score_cells`를 다시 호출. 출력 `PASS an unreadable shard is reported as corrupt`.

한 줄 명령은 `run_all.sh scoring`입니다. 점수 CSV는 `<run>/evidence/scoring/scores_counterfactual.csv`입니다.

## Gotchas

- 셀 키(`cell_inputs`)가 가중치, map, spec, seed, imputation, Quantus 버전, salt를 모두 덮으므로 입력 하나만 바뀜 추가 학습이나 재학습도 새 샤드를 요구합니다(옛 `Spec.digest` 결함은 닫혔음).
- 샤드 파일은 `out/` 아래 쓰면 `.gitignore`(`out/**`, json·csv·md만 예외)에 걸려 git에 안 올라갑니다. 증거 확인은 파일 시스템에서 읽습니다.
- `batch`는 점수에 영향을 주지 않아야 합니다(`tests/test_scoring.py`가 고정). 이 drive는 batch=2로 고정합니다.
- 합성 예측기의 확률은 의미가 없습니다. 숫자를 근거로 모델 성능을 말하지 않습니다.
- `write_manifest(run, "actual", labels=...)`의 `labels` 계약과 `actual_labels`는 이 drive가 직접 구동하지 않습니다. `features/end-to-end.md`의 drive와 `tests/test_scoring.py`가 다룹니다.
