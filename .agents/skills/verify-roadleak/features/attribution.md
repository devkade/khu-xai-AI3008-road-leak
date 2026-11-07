# Attribution maps

method 네 개의 attribution map과 random 통제를 만들고, map이 같은 입력에서 같은 값으로 재생성되는지, IG가 completeness를 만족하는지 확인합니다.

## Sub-features

- **AT1.** `integrated_gradients`, `guided_backprop`, `saliency`, `grad_cam` 네 method가 (N, H*W) float 배열을 냄.
- **AT2.** 같은 입력에서 같은 배열이 나옴.
- **AT3.** 기본은 채널 절댓값 합, `signed=True`는 부호 유지. Grad-CAM은 채널이 하나라 그대로.
- **AT4.** random 통제는 seed로 결정적이고 method가 아님.
- **AT5.** IG completeness: `|sum(attr) - (f(x) - f(0))| / |f(x) - f(0)|`의 중앙값이 64 step에서 5% 아래.
- **AT6.** map 해시는 내용 해시라서 같은 배열이면 같고 1e-9만 달라도 다름.

## How to get to it (user POV)

- `roadleak.attribution.methods`의 `attribution_maps`, `random_ranking`, `ig_completeness_gap`, `METHODS`.
- `roadleak.scoring.key.AttributionMaps`가 map 배열을 받아 `sha256`을 계산합니다(셀 키에 들어감).
- 사용 Step. Step 5(점수), Step 3(IG 검사), 판정의 method 목록.

## Driving it with scripts/drive_attribution.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. 작은 conv net과 32×32 입력 4장.

- **AT1, AT2.** method마다 두 번 만들어 shape와 배열 일치를 봄. 출력 `PASS integrated_gradients: regenerating the maps gives the same array` 등 8줄.
- **AT3.** `PASS signed maps keep the sign, the default sums absolute values`.
- **AT4.** `PASS the random control is seeded`와 `PASS the random control differs by seed`.
- **AT5.** `PASS IG completeness median error is under 5% at 64 steps median 0.00xx`.
- **AT6.** `PASS the map hash is a content hash`.
- 증거: `<run>/evidence/attribution/map_hashes.txt`, `ig_completeness.txt`.

## Gotchas

- Guided Backprop은 ReLU에 backward hook을 겁니다. Captum이 그때 경고를 냅니다(정상).
- Grad-CAM은 conv layer가 필요합니다. 32×32 입력에서 `conv`(padding 1)는 32×32 feature를 내므로 1×1로 퇴화하지 않습니다. 원형 ResNet-18은 layer4가 1×1이라 퇴화합니다(`docs/experiment.md` 5절).
- IG completeness는 zero baseline 기준입니다. baseline을 바꾸면 값이 달라지므로 5절의 `baselines 0(정규화 공간)`과 같은 기준에서만 비교합니다.
- 이 drive는 작은 합성 net으로 돕니다. 실제 ResNet-18 CIFAR 변형의 정확성은 PR8b 뒤에 확인합니다.
