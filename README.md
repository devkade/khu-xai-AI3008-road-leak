# roadleak

Captum attribution method를 공통 호출하고 `N,H,W` 중요도 Tensor를 반환합니다.

```sh
uv sync --locked
```

```python
from roadleak.attribution import attribution_map

maps = attribution_map(
    model.eval(), images, labels, "integrated_gradients",
    baselines=0.0, n_steps=64, internal_batch_size=16,
)
```

`images`는 모델 입력 공간의 `N,C,H,W` float Tensor, `labels`는 대상 class Tensor입니다.

- `integrated_gradients`: `baselines`, `n_steps`, `internal_batch_size` 지정.
- `guided_backprop`: 모델에 `nn.ReLU` 모듈 사용.
- `saliency`: 입력 gradient 계산.
- `gradcam`: `layer=model.layer4`처럼 대상 layer 지정.
- `random`: `seed` 지정.

픽셀 method의 채널 합은 `reduction="abs_sum"`(기본) 또는 `"sum"`입니다. Grad-CAM은 양수 성분을 입력 크기로 보간합니다. Quantus는 `quantus[captum]` 의존성으로 함께 설치됩니다.
