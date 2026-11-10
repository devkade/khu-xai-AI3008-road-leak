# Training

`roadleak.training`은 Step 3/4(#22, PR8b)가 쓰는 학습 도구입니다. ResNet-18 CIFAR 변형을 epoch마다 체크포인트하고, 중단된 학습을 이어 가며, `scoring.key.Model.from_checkpoint`가 받는 predictor를 만듭니다. 이 도구는 Step을 모르고, `roadleak.steps.step4_models`가 prereg에서 학습 작업을 뽑아 이 도구를 돌립니다.

## Sub-features

- **TR1.** 같은 `TrainJob`과 `TrainConfig`로 두 번 학습하면 `weights.pt`의 sha256이 같습니다. seed가 다르면 다릅니다.
- **TR2.** `stop_after=1`로 epoch 0만 끝내고 멈추면(`stop_after`는 그 번호의 epoch를 시작하기 전에 멈춤) `epoch-000.pt`만 있고 `weights.pt`는 없습니다. `stop_after` 없이 다시 부르면 이어서 끝까지 돌고, 중단 없이 한 번에 돌린 것과 같은 sha256을 냅니다. 증강(셔플, crop offset, flip)이 (seed, epoch)의 순수 함수라서, 재개에 따로 저장한 RNG 상태가 필요 없습니다.
- **TR3.** `weights.pt`가 이미 있으면 다시 학습하지 않고 그 파일의 sha256만 돌려주고, 파일의 mtime도 그대로입니다.
- **TR4.** 체크포인트의 `job`/`config`가 주어진 인자와 다르면 재개를 거부합니다(`ResumeError`).
- **TR5.** `crop_and_flip`은 offset이 pad(4)이고 flip이 없으면 원본을 그대로 돌려줍니다. 학습 쪽 watermark(`apply_shortcut_batch`)는 crop 없는(pad만큼 offset, flip 없음) 배치에서 `types.apply_shortcut`과 1e-6 안에서 같고, 대상 class가 아닌 행은 바뀌지 않습니다.
- **TR6.** `predictor(blob, cfg, device)`는 (B,3,H,W) float32 pixel-space 입력을 받아 (B,10) softmax 확률을 돌려주고, `scoring.key.Model.from_checkpoint`가 그대로 받습니다. checkpoint hash는 weights 바이트의 sha256입니다.

## How to get to it (user POV)

- `roadleak.training`의 `TrainJob`, `TrainConfig`, `train`, `network`, `predictor`, `crop_and_flip`, `apply_shortcut_batch`.
- `roadleak.steps.step4_models`의 `plan`(Step 3 파일럿과 Step 4 본 학습 모두), CLI `train`/`finish`(#22의 서버 런북은 이 모듈의 docstring).
- 사용 Step. Step 3(파일럿), Step 4(본 조건·negative control, `models/gate.json`과 `models/checkpoints.json`).

## Driving it with scripts/drive_train.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. CPU만 쓰고, 합성 이미지 32장, batch 16, 2 epoch. 실제 CIFAR 다운로드도 GPU도 쓰지 않습니다.

- **TR1.** `PASS the same job trained twice gives the same weights sha256`, `PASS a different seed gives a different weights sha256`.
- **TR2.** `PASS stopping after epoch 0 writes the epoch checkpoint and no weights.pt yet`, `PASS resuming an interrupted run finishes at the same weights as an uninterrupted run`.
- **TR3.** `PASS rerunning after weights.pt exists does not retrain`.
- **TR4.** `PASS resume refuses a job that does not match the checkpointed one`.
- **TR5.** `PASS the training-side watermark matches types.apply_shortcut on target-class rows, unchanged elsewhere`.
- **TR6.** `PASS the predictor returns a (B,10) probability matrix that sums to 1 per row`, `PASS Model.from_checkpoint accepts the predictor and its checkpoint hash is the weights sha256`.

## Gotchas

- 이 drive는 실제 학습이 아닙니다. 합성 이미지 32장, 2 epoch, CPU만 씁니다. gate 값, 체크포인트 수, epoch당 실제 시간은 전혀 재지 않습니다. 서버의 실제 숫자는 `roadleak.steps.step4_models`를 서버에서 직접 돌려야 나옵니다.
- `torch.use_deterministic_algorithms(True)`는 `train` 안에서만 켜지고 끝나면 복원됩니다. 이 drive가 보이는 결정론은 CPU에서 확인한 것이고, GPU(CUDA)에서도 비트 단위로 같은지는 `#22`의 "먼저 확인할 것" 항목이 서버에서 직접 재야 합니다.
- `step4_models.plan`의 seed 범위·개수·prereg-v2 의존은 `tests/test_step4_models.py`가 덮습니다. 이 drive는 다루지 않습니다.
- `step4_models`의 `train`/`finish` CLI는 이 drive가 구동하지 않습니다. 실제 CIFAR-10 다운로드와 `prereg-v1` 태그가 필요하기 때문입니다. `finish`는 `tests/test_step4_finish.py`가 합성 분할로 다룹니다. 계획된 모델마다 한 행, 두 번째 실행 거부, 다른 shortcut으로 학습한 가중치 거부(`training.trained_weights`), 모델이 빠지면 두 파일 모두 쓰지 않음을 확인합니다.
