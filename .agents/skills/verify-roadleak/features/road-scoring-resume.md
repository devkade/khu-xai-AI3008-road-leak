# ROAD 점수와 재개

모델 하나를 (noise seed × ranking × 채움) 칸마다 점수 매겨 parquet 샤드 하나씩 씁니다. 중단되어도 같은 호출을 다시 하면 빠진 칸만 계산합니다. 평균을 내기 전에 모든 칸의 행 수를 검사합니다.

## Sub-features

- **SC1.** 칸마다 샤드 하나. 행 수 = k 개수 × 이미지 쌍 수.
- **SC2.** 끝난 칸은 다시 호출하면 건너뜀.
- **SC3.** 지운 샤드는 그 칸만 다시 계산함.
- **SC4.** `collect`가 빠진 칸을 `RowCountError`로 알림.
- **SC5.** 확률은 0과 1 사이.
- **SC6.** 알려진 결함. 모델 가중치나 attribution map이 바뀌어도 오래된 샤드를 재사용함.

## How to get to it (user POV)

- `roadleak.road.score_model(...)`과 `roadleak.road.collect(...)`.
- 사용 Step. Step 3(파일럿), Step 5(counterfactual 점수), Step 7(actual 점수, 잠금 뒤).

## Driving it with scripts/drive_scoring.py

Preconditions: 합성 이미지 3장(`load_image_pairs`로 발급), 예측기(고정 난수 가중치), ranking 2개, `RoadSpec(ks=(10,50), sigma=0.01, tie_seed=0, batch=2)`, noise seed 1과 2.

- **SC1.** `score_model`을 처음 호출. 출력 `PASS first run computes 4 cells`와 `PASS rows = cells x ks x pairs 24 rows`.
- **SC2.** 같은 호출을 다시. 출력 `PASS a finished run is skipped on re-run`.
- **SC3.** `1-r1-counterfactual.parquet`를 지우고 다시 호출. 출력 `PASS a deleted shard is the only cell recomputed`.
- **SC4.** 다른 샤드를 지우고 `collect`. 출력 `PASS collect raises on a missing cell 1 cells missing or wrong: [...]`.
- **SC5.** 확률 범위를 `p_correct`에서 확인.
- **SC6.** 같은 `model_id`로 다른 가중치와 뒤집은 ranking을 넣고 호출. `KNOWN stale shards are reused ... recomputed with other weights and maps: 0`이 나오면 결함이 아직 있습니다. `FIXED`가 나오면 고쳐진 것이므로 이 줄을 `check`로 바꿉니다.

한 줄 명령은 `run_all.sh scoring`입니다. 점수 CSV는 `<run>/evidence/scoring/scores_counterfactual.csv`입니다.

## Gotchas

- SC6은 `RoadSpec.digest`가 `ks`, `sigma`, `tie_seed`, 이미지 쌍 id만 해시하기 때문입니다. 실험 중 같은 `model_id`로 모델을 다시 학습해 점수를 다시 내면 **조용히 틀린 점수가 남습니다.** 이 결함이 `KNOWN`인 동안은 모델이나 map을 바꾼 뒤 반드시 새 `out_dir`을 씁니다.
- 샤드 파일은 `out/` 아래 쓰면 `.gitignore`(`out/**`, json·csv·md만 예외)에 걸려 git에 안 올라갑니다. 증거 확인은 파일 시스템에서 읽습니다.
- `batch`는 점수에 영향을 주지 않아야 합니다(`tests/test_road.py`가 고정). 이 drive는 batch=2로 고정합니다.
- 합성 예측기의 확률은 의미가 없습니다. 숫자를 근거로 모델 성능을 말하지 않습니다.
