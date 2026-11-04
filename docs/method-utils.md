# 실험용 method 유틸

설명 방법(attribution method)이 준 중요도를 픽셀 순서(ranking)로 만들고, 그 앞쪽을 지운 칸(erased region)으로 골라 채우는 함수입니다. 예를 들어 CIFAR-10 한 장에서는 RGB 채널을 합친 32×32 중요도로 1024칸을 정렬합니다. 채널 번호는 지울 칸의 인덱스에 포함하지 않습니다.

**(확인됨)** Captum의 IG, Guided Backprop, Saliency, Grad-CAM과 무작위 대조군(random ranking)을 같은 shape으로 연결합니다. Quantus 0.6.0의 NLI 함수로 counterfactual imputation과 leaked part를 계산합니다. 실행 기준은 [experiment.md](experiment.md) 2절과 Step 3·5입니다.

## 바로 실행

```sh
uv sync --locked
uv run python examples/method_utils.py --n-steps 16 --sigma 0.01 --percentage 10 --seed 0
```

**(확인됨)** 합성 사진 한 장과 학습하지 않은 작은 CNN으로 다섯 종류를 연결하는 예제입니다. 중요도 크기, 지운 개수, 채움 dtype, leaked part 크기만 출력합니다. counterfactual imputation만 모델에 넣어 출력이 유한한지 확인합니다. 학습이나 ROAD 점수 계산은 하지 않습니다. 위 숫자는 실행 확인용이며 사전 등록 값이 아닙니다.

## 학습한 모델에 연결

`model`은 class logit을 반환하는 평가 모드의 모델입니다. `clean`과 `watermarked`는 같은 사진에서 얻은 N,C,H,W Tensor이며 모델 입력 공간에 있어야 합니다. 예를 들어 watermark는 Normalize 전에 넣고, 두 사진에 같은 Normalize를 적용합니다. `labels`는 정답 class입니다. IG 설정과 k, noise 크기는 확정한 설정에서 읽어 전달합니다.

```python
from roadleak.attribution import attribution_map
from roadleak.imputation import counterfactual_components
from roadleak.ranking import pixel_ranking, erased_indices

model.eval()
maps = attribution_map(
    model, watermarked, labels, "integrated_gradients",
    baselines=ig_baseline, n_steps=ig_steps,
    internal_batch_size=ig_batch_size, reduction="abs_sum",
)

for i, image_seed in enumerate(image_seeds):
    ranking = pixel_ranking(maps[i].cpu().numpy(), seed=image_seed)
    for k in percentages:
        indices = erased_indices(ranking, k)
        filled, leaked = counterfactual_components(
            clean[i].detach().cpu().numpy(),
            watermarked[i].detach().cpu().numpy(),
            indices, sigma=sigma, seed=noise_seeds[i],
        )
        # filled만 float32 Tensor로 바꿔 모델에 넣습니다.
        # leaked는 모델 없이 크기를 계산할 때 씁니다.
```

**(확인됨)** 같은 ranking에서 k를 바꿔야 지운 영역이 앞쪽부터 누적됩니다. 반환한 두 배열은 C,H,W float64입니다. 지우지 않은 칸(kept region)은 watermarked image와 비트 단위로 같고, leaked part는 erased region 밖에서 0입니다. epsilon은 지역 NumPy generator에서 생성하며 Quantus의 전역 RNG 상태는 복구합니다. 이 함수는 순차 호출용입니다.

## method별 인자와 재현

| 이름 | 인자와 동작 |
|---|---|
| `integrated_gradients` | `n_steps` 필수. `baselines` 기본값은 모델 입력 공간의 0. `internal_batch_size`로 적분 배치를 나눔 |
| `guided_backprop` | 모델의 ReLU가 `nn.ReLU`여야 함. 함수형 ReLU에는 Captum hook이 걸리지 않음 |
| `saliency` | Captum에는 `abs=False`로 요청. 채널을 합칠 때만 절댓값 여부를 적용 |
| `gradcam` | 모델 안의 `layer` 필수. 양수 성분을 쓰고 bilinear로 입력 크기에 맞춤. `layer4`가 1×1인 원형 ResNet-18에서는 상수 지도가 됨 |
| `random` | `seed` 필수. 사진마다 고정 seed로 한 장씩 호출하면 배치 구성에 영향받지 않음 |

**(확인됨)** 모든 map은 N,H,W Tensor이며 gradient를 붙이지 않습니다. 픽셀 method의 `reduction="abs_sum"`은 채널별 절댓값 합, `"sum"`은 부호 유지 합입니다. Grad-CAM은 채널이 이미 합쳐져 있어 그대로 씁니다. 정규화는 하지 않습니다. ranking에는 상대적인 중요도만 필요합니다. 작은 해석 가능한 CNN에서 네 method의 값을 확인하고, ResNet-18의 Guided Backprop는 명시적인 guided ReLU 역전파와 비교합니다.

**(확인됨)** `pixel_ranking`은 H,W NumPy 배열 한 장을 받습니다. 같은 값인 칸끼리만 저장된 seed로 섞고, 중요도가 다른 칸의 순서는 유지합니다. `erased_indices`는 0 이상 100 미만의 k를 받고 내림으로 개수를 정합니다. 0개는 그대로 반환하며 전체 삭제는 NLI 풀이가 유일하지 않아 거부합니다. RGB 한 칸 삭제는 Quantus의 shape 문제를 피하도록 채널마다 풉니다.

**(제안)** 재현에 필요한 모델·사진 식별자, method, target, 채널 합 규칙, Grad-CAM layer, IG baseline·step 수, 사진별 ranking seed, noise seed·sigma, k와 ordered indices를 호출하는 쪽의 실행 기록에 남깁니다. 모델 입력에서만 float32로 바꾸고 채움은 자르지 않습니다. 두 채움을 비교할 때는 이 noise 규칙과 ordered indices를 공유해야 합니다.

**(미완료)** IG completeness의 실제 검증 사진 검사, Quantus와 공식 ROAD 구현 비교, 실험값 사전 등록, 학습, 사진별 ROAD 점수 루프, Step 7 잠금 검사는 별도 작업입니다. 이번 유틸은 actual imputation을 조립하거나 평가하지 않습니다.

API 근거: [Captum IG](https://captum.ai/api/integrated_gradients.html), [Guided Backprop](https://captum.ai/api/guided_backprop.html), [LayerGradCam](https://captum.ai/api/layer.html), [Quantus NLI](https://quantus.readthedocs.io/en/latest/docs_api/quantus.functions.perturb_func.html).
