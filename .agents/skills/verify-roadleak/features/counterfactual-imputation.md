# Counterfactual imputation

watermark가 없었다면의 이웃으로 지운 칸을 채운 값(counterfactual imputation)과, 채움이 만든 leaked part의 크기를 계산합니다. actual imputation과의 차이(leaked part)는 이 단계에서 배열로 나오지 않고 스칼라 크기로만 나옵니다.

## Sub-features

- **ID1.** 분해 항등식. `L_M(x′) − L_M(x) − L_M(δ)`가 float64에서 1e-9보다 작음.
- **ID2.** watermark를 전부 지우면 leaked part가 정확히 0.
- **ID3.** watermark를 일부만 지우면 leaked part가 0보다 큼.
- **ID4.** watermark를 하나도 지우지 않고 바로 옆 칸만 지워도 leaked part가 0보다 큼.
- **ID5.** 채움은 float64이고 kept region에서 shortcut image를 그대로 둠.
- **ID6.** 저장된 noise가 (seed, 이미지 쌍, k)에서 결정적이고 σ가 그것만 곱함.

## How to get to it (user POV)

- 라이브러리 함수 `roadleak.imputation.CounterfactualImputation`, `identity_gap`, `leaked_part_size`와 `roadleak.types`의 `erased_region`, `draw_stored_noise`.
- 사용 Step. Step 1(항등식), Step 2(leaked part의 크기), Step 5(점수).

## Driving it with scripts/drive_imputation.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. 합성 이미지 한 장(마젠타 12×12, α 0.5)을 씁니다. 이미지 쌍은 `ImagePair` 생성자가 아니라 `load_image_pairs`로만 만들 수 있으므로, drive가 `scratch/datarepo`에 커밋된 dataset manifest를 만들고 그 manifest로 발급합니다.

- **ID1.** 지운 칸 10, 100, 400개로 `identity_gap`을 잼. 출력 `PASS identity gap below 1e-9 in float64 max 2.78e-16`.
- **ID2.** 오른쪽 아래 12×12를 전부 지운 `leaked_part_size`. 출력 `PASS ... exactly 0 when the whole watermark is erased`.
- **ID3.** watermark 절반만 지움. 출력 `PASS ... positive when half the watermark is erased`.
- **ID4.** watermark 바로 위 두 줄만 지움. 출력 `PASS ... only the neighbours are erased 1.110e+00`.
- **ID5, ID6.** `CounterfactualImputation(0.01)(pair, region, noise)`의 dtype, kept region, σ 배율을 확인. `region`은 `ErasedRegion`, `noise`는 `StoredNoise`입니다.

한 줄 명령은 `.agents/skills/verify-roadleak/scripts/run_all.sh imputation`입니다. 증거는 `<run>/evidence/imputation/imputation.json`입니다.

## Gotchas

- 항등식은 **float64에서만** 1e-9입니다. float32 입력이면 약 6e-8이라 실패합니다(`docs/experiment.md` 2절).
- Quantus는 `noise=0`이어도 전역 난수를 부릅니다. `imputation._nli.solve`가 호출 전후로 난수 상태를 저장하고 복원하므로 다른 코드의 난수가 흔들리지 않습니다.
- ID2는 완전히 0이어야 하므로 `==`로 비교합니다. 허용 오차를 넣으면 이 기능의 핵심 주장을 약하게 검증하게 됩니다.
- 이웃 칸 인덱스는 이미지 한 장(오른쪽 아래 12×12)에 맞춰져 있습니다. watermark 크기나 위치를 바꾸면 `ring` 인덱스를 고칩니다.
