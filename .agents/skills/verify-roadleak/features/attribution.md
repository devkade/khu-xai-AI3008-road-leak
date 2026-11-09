# Attribution maps

method 네 개의 attribution map과 random 통제를 만들고, map이 같은 입력에서 같은 값으로 재생성되는지, IG가 completeness를 만족하는지 확인합니다.

## Sub-features

- **AT1.** `integrated_gradients`, `guided_backprop`, `saliency`, `grad_cam` 네 method가 (N, H*W) float 배열을 냄.
- **AT2.** 같은 입력에서 같은 배열이 나옴.
- **AT3.** 기본은 채널 절댓값 합, `signed=True`는 부호 유지. Grad-CAM은 채널이 하나라 그대로.
- **AT4.** random 통제는 seed로 결정적이고 method가 아님.
- **AT5.** IG completeness: `|sum(attr) - (f(x) - f(0))| / |f(x) - f(0)|`의 중앙값이 64 step에서 5% 아래. `f(x)==f(0)`인 사진은 `nan`이고, 호출자는 `np.nanmedian`을 씁니다.
- **AT6.** map 해시는 `dtype.str`과 `shape`를 앞에 붙인 뒤 해시하므로, 값이 같아도 dtype이나 shape가 다르면 해시가 다릅니다. 같은 배열이면 같고 1e-9만 달라도 다릅니다.

## How to get to it (user POV)

- `roadleak.attribution.methods`의 `attribution_maps(model, x, target, method, *, layer=None, ig_steps=64, signed=False)`, `random_ranking(n, n_pix, seed)`, `ig_completeness_gap`, `METHODS`.
- `grad_cam`은 `layer=`가 없으면 `ValueError("grad_cam needs a layer")`, 모르는 method는 `ValueError`(`choose from METHODS`)를 냅니다.
- `roadleak.scoring.key.AttributionMaps(name, maps)`는 map 배열을 받고, 해시 계산 자체는 `roadleak.types.sha_array`가 합니다(셀 키에 들어감).
- 사용 Step. Step 5(점수), Step 3(IG 검사), 판정의 method 목록.

## Driving it with scripts/drive_attribution.py

Preconditions: `doctor.sh`가 `DOCTOR OK`. 작은 conv net과 32×32 입력 4장.

- **AT1, AT2.** method마다 `shape (N, H*W) and finite`와 재생성 배열 일치를 봄(`grad_cam`은 `layer=net.conv` 필요). 출력 8줄, 예 `PASS integrated_gradients: shape (N, H*W) and finite (4, 1024)`, `PASS integrated_gradients: regenerating the maps gives the same array`.
- **AT3.** `PASS signed maps keep the sign, the default sums absolute values`.
- **AT4.** `PASS the random control is seeded`와 `PASS the random control differs by seed`.
- **AT5.** `PASS IG completeness median error is under 5% at 64 steps median 0.0004 max 0.0005 undefined 0/4`. 세부 문자열은 `median {:.4f} max {:.4f} undefined {n}/{total}`.
- **AT6.** `PASS the map hash is a content hash`.
- 증거: `<run>/evidence/attribution/map_hashes.txt`, `ig_completeness.txt`.

## Gotchas

- Guided Backprop은 ReLU에 backward hook을 겁니다. Captum이 그때 경고를 냅니다(정상).
- Grad-CAM은 conv layer가 필요합니다. 32×32 입력에서 `conv`(padding 1)는 32×32 feature를 내므로 1×1로 퇴화하지 않습니다. 원형 ResNet-18은 layer4가 1×1이라 퇴화합니다(`docs/experiment.md` 5절).
- IG completeness는 zero baseline 기준입니다. baseline을 바꾸면 값이 달라지므로 5절의 `baselines 0(정규화 공간)`과 같은 기준에서만 비교합니다.
- 이 drive는 작은 합성 net으로 돕니다. 실제 ResNet-18 CIFAR 변형의 정확성은 PR8b 뒤에 확인합니다.
