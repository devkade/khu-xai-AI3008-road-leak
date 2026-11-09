# Data

Step 0이 정하는 데이터입니다. train 45,000과 validation 5,000(층화, seed 0), 그리고 Step 5부터 쓰는 대상 class test 1,000입니다. 여기서 dataset manifest(id → clean image sha256)를 만들어 커밋하고, 이후 모든 이미지 쌍의 출처 기준이 됩니다.

## Sub-features

- **DA1.** 세 split의 크기와 id 구간: train 0~, validation 50,000~, test 60,000~.
- **DA2.** train과 validation은 겹치지 않고 class마다 같은 수를 뺌(층화).
- **DA3.** `build_splits`에는 seed 매개변수가 없습니다(`stratified_split`이 내부에서 `seed=0`을 고정). 같은 입력으로 두 번 부르면 같은 분할이 나옵니다(결정적). 다른 seed로 분할하는 것은 이 함수로는 할 수 없고, drive도 시험하지 않습니다.
- **DA4.** test split은 대상 class만.
- **DA5.** 이미지는 float64 [0,1]. uint8은 한 곳(`to_float64`)에서만 변환.
- **DA6.** dataset manifest는 id당 sha256 하나이고 결정적(두 번 만들어도 같음). `write_once`라 두 번 못 씀. `write_dataset_manifest`는 모든 항목이 64자 문자열인지도 검사합니다(16진수인지는 보지 않음).
- **DA7.** `Split.records()`가 내는 레코드에서 `load_image_pairs`로 쌍을 발급하고, 화소를 바꾸면 manifest 검사에서 거부. 레코드는 float64여야 하고 manifest는 `Run`이 발급한 것이어야 합니다.

## How to get to it (user POV)

- `roadleak.data`의 `build_splits`, `stratified_split`, `target_class_test`, `to_float64`, `dataset_manifest`, `write_dataset_manifest`.
- `roadleak.types.load_image_pairs`와 `Run.dataset_manifest()`가 manifest를 읽습니다.
- 사용 Step. Step 0(manifest), Step 2·3(validation), Step 5 이후(test).

## Driving it with scripts/drive_data.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. 합성 CIFAR 모양 배열(50장/class)로 작게 돌립니다. 실제 CIFAR 다운로드는 이 drive에 없습니다.

- **DA1~DA5.** 출력 6줄: 크기, id, dtype, 대상 class, 겹침 없음, 층화.
- **DA3.** `PASS the split is deterministic`(DA3의 유일한 출력).
- **DA6.** `PASS the manifest has one sha256 per validation image`, `PASS the manifest is stable`, `PASS the manifest is written once, and its sha256 is returned`, `PASS a second write is refused`.
- **DA7.** `PASS records become issued pairs`, `PASS a changed pixel is refused against the committed manifest`.

증거는 `<run>/evidence/data/data.json`입니다.

## Gotchas

- 이 drive는 축소판입니다(450/50/50). 실제 45,000/5,000/1,000은 같은 함수에 실제 CIFAR를 넣어 돌립니다. 크기가 커서 메모리는 float64로 45,000×3×32×32×8 ≈ 1.1GB입니다.
- id는 split마다 고정 구간이라 manifest가 실행 사이에 안정적입니다. split 이름이나 구간을 바꾸면 이전 manifest와 다른 파일이 됩니다.
- manifest는 Step 0에서 한 번만 씁니다. 데이터를 바꾸려면 새 run입니다.
