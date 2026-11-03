# khu-xai-AI3008-road-leak

ROAD imputation-leakage experiment (KHU AI3008 XAI team project).

Design notes live in the Kadisian vault: `1_project/KHU26-4-2/xai/research/xai-road-leak-experiment-method.md`.
Repository layout is not decided yet.

## Watermark shortcut

단색 RGB 템플릿을 직사각형 영역에 알파 블렌딩하는 `WatermarkShortcut` 클래스입니다.
RGB 색, 알파, 패치 높이·너비, 위치를 조절할 수 있습니다.
예제의 자홍색·알파 0.3·8×8·오른쪽 아래 설정은 구현 확인용 기본값이며 최종 실험 설정을 확정한 것은 아닙니다.

### 환경

Python 3.9 이상, PyTorch가 필요합니다. 예제는 torchvision과 Pillow도 사용합니다.
기존 팀 환경에 설치되어 있다면 다시 설치할 필요가 없습니다.
CPU 환경에서 새로 시작한다면 저장소 폴더의 터미널에서 실행합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-shortcuts.txt --index-url https://download.pytorch.org/whl/cpu
```

VS Code에서 **Python: Select Interpreter**로 `.venv`를 선택합니다.
학교 GPU 환경에서는 해당 환경에 맞는 PyTorch 설치 방법을 사용합니다.
아래 예제에서 `python`은 이 의존성이 설치된 인터프리터를 뜻합니다.

### 사용

```python
from shortcuts import WatermarkShortcut

shortcut = WatermarkShortcut(
    color=(255, 0, 0),    # RGB, 각 값 0~255: 빨강
    alpha=0.3,            # 0: 원본 그대로, 1: 완전히 불투명
    size=(8, 8),          # (높이, 너비), 정수 8도 가능
    position=(24, 24),    # (위쪽 좌표, 왼쪽 좌표), 0부터 시작
)

# clean: ToTensor()를 적용한 float Tensor [3, 32, 32], 값 범위 [0, 1]
patched, region_mask = shortcut(clean)
delta = patched - clean
```

- `position`은 `"top_left"`, `"top_right"`, `"bottom_left"`, `"bottom_right"`, `"center"`도 지원합니다.
- CIFAR-10 이미지는 32×32입니다. 8×8 패치를 오른쪽 아래에 놓을 때 시작 좌표는 `(24, 24)`입니다. 클래스는 입력 크기를 읽으므로 패치가 들어가는 다른 크기도 지원합니다.
- 범위를 벗어나는 크기·위치, 유효하지 않은 RGB·알파는 오류를 냅니다. 패치를 임의로 잘라 붙이지 않습니다.
- 원본은 바꾸지 않으며 출력 이미지의 dtype과 device를 유지합니다.
- 마스크는 `[H, W]` 크기의 boolean Tensor이며, **설정한 패치 영역 R**을 뜻합니다. 알파가 0이거나 원본과 색이 같아도 R은 표시됩니다. 실제 변경 픽셀 마스크나 ROAD의 삭제 마스크 M과는 다릅니다.
- 고정 색·위치이므로 seed 없이 재현됩니다. `dataclasses.asdict(shortcut)`으로 설정을 기록할 수 있습니다.

패치 영역에만 다음 식을 적용합니다. RGB 템플릿 `color`는 내부에서 255로 나눕니다.

```text
patched_R = (1 - alpha) * clean_R + alpha * color
```

**단색은 템플릿을 말합니다.** 알파가 1보다 작으면 최종 패치 안에는 원본의 질감도 남습니다.

### 데이터셋과 연결

CIFAR-10을 별도로 저장해서 복제할 필요 없이 기존 데이터셋의 이미지를 불러올 때 적용할 수 있습니다.
클래스 선택·삽입 비율·라벨 정책은 이 클래스 밖에서 처리합니다. 다음은 한 대상 클래스에만 삽입하는 예입니다.

```python
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
import torch

class PatchedCIFAR10(Dataset):
    def __init__(self, root, shortcut, target_class, train=True, download=False):
        self.base = CIFAR10(root=root, train=train, download=download,
                            transform=ToTensor())
        self.shortcut = shortcut
        self.target_class = target_class

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        clean, label = self.base[index]
        if label == self.target_class:
            patched, region = self.shortcut(clean)
        else:
            patched = clean.clone()
            region = torch.zeros(clean.shape[1:], dtype=torch.bool)
        return {"clean": clean, "patched": patched, "region_mask": region,
                "delta": patched - clean, "label": label}

dataset = PatchedCIFAR10("data", shortcut, target_class=3, download=True)
sample = dataset[0]
```

대상 클래스 `3`은 사용 예이며 확정한 실험 설정이 아닙니다. 원래 라벨은 변경하지 않습니다.
`(patched, region_mask)`를 함께 반환하므로 일반 `Compose`의 이미지 변환 사이에 바로 끼우지 말고 예제처럼 나눠 받습니다.
공간 증강을 쓴다면 **크롭·뒤집기 → clean 보관 → 패치 삽입 → Normalize** 순서로 처리합니다.
분석에 쓰는 clean과 patched는 같은 증강 결과에서 만들어져야 합니다.
정규화 전 이미지를 NLI용으로 보관하고, 모델 입력에는 학습 때와 같은 정규화를 적용합니다.

XAI에서 미분할 대상은 **완성된 patched 이미지**입니다. 필요하면 `patched.detach().requires_grad_(True)`로 새 입력을 만드세요.
clean에서 주입 함수까지 거슬러 미분하면 블렌딩의 `1-alpha` 계수가 섞여 모델 입력에 대한 gradient와 달라집니다.

### 미리보기

데이터 다운로드 없이 합성 32×32 이미지로 동작을 확인합니다.

```powershell
python -m examples.preview_watermark --synthetic --color 255 0 0 --alpha 0.3 --size 8 8 --position bottom_right
```

실제 CIFAR-10으로 확인합니다. 처음 실행할 때만 `--download`가 필요합니다.

```powershell
python -m examples.preview_watermark --download --color 255 0 0 --alpha 0.3 --size 8 8 --top-left 24 24
```

`outputs/watermark_preview.png`에 원본·주입 결과·영역 마스크·확대한 차이를 저장하고, 옆의 JSON 파일에 설정을 저장합니다.
미리보기는 비교를 위해 표시된 모든 이미지에 패치를 붙입니다. 학습 시 삽입 정책과는 별개입니다.

### 검사

```powershell
python -m unittest discover -s tests -v
```

원본/영역 밖 보존, RGB 혼합값, 알파 0/1, 크기·위치, 잘못된 입력 거부, 재현성, gradient 연결을 확인합니다.
이 검사는 패치 주입 코드에 대한 검사입니다. 모델의 실제 shortcut 의존성은 별도 학습·검증이 필요합니다.

## Pixel Lens shortcut

`PixelLensShortcut`은 워터마크와 독립된 **클래스별 국소 컨볼루션 주입기**입니다.
색 템플릿이나 알파 블렌딩을 사용하지 않습니다. 이미지와 정답 라벨을 받아 해당 클래스의 고정 필터를 선택합니다.
위치는 기존 클래스별 배치 또는 직접 지정한 공통 위치를 사용할 수 있습니다.

### 논문 설정과 재현 범위

출처는 [Pixel Lens](https://doi.org/10.1049/aie2.70003)의 §3.1, §4.1입니다.
CIFAR-10 기본값은 패치 5×5, 필터 5×5, blur parameter 0.1입니다.
필터의 무작위 계수 하나를 1로 두고 나머지 24개를 `U[0, 0.1]`에서 뽑습니다.
클래스마다 커널과 패치 위치를 고정하고, 클래스별 패치 영역은 서로 겹치지 않습니다.
`blur_parameter`는 필터 계수의 범위이며 워터마크의 혼합 비율 `alpha`와는 다른 값입니다.

Pixel Lens에 미기재된 세부 사항은 [CUDA 저자 코드](https://github.com/vinusankars/Convolution-based-Unlearnability/blob/main/final_filter_unlearnable.py#L68-L128)를 참고하여 다음처럼 명시적으로 보완했습니다.
**Pixel Lens 저자 코드와 완전히 동일한 구현이라고 검증한 것은 아닙니다.**

| 항목 | 이 구현에서 채택한 처리 |
|---|---|
| RGB | 같은 공간 필터를 R·G·B 각각에 독립 적용. 채널 혼합 없음 |
| 컨볼루션 | PyTorch `conv2d` 연산 사용. 별도의 커널 뒤집기 없음, stride=1, bias 없음 |
| 경계 | 이미지 바깥 zero padding. 크기 보존을 위해 `kernel_size // 2` 사용; 기본값은 2 |
| 적용·정규화 | 전체 이미지를 필터링한 다음 RGB·공간 전체의 최댓값 하나로 나눔 |
| 국소화 | 정규화된 결과의 해당 5×5 영역만 원본 복사본에 덮어씀 |
| 0 나눗셈 | 필터 결과가 전부 0이면 그대로 0 유지. 작은 양수에 epsilon을 덧붙이지 않음 |
| 기본 위치 추출 | 겹치지 않는 격자 후보 중 클래스 수만큼 seed로 선택. 격자 샘플링은 이 구현의 선택 |
| 공통 위치 모드 | `position`을 지정하면 모든 클래스에 동일한 영역을 사용. 논문 기본 배치와 다른 통제 실험 모드 |
| 결과 저장 | float Tensor 유지. CUDA의 데이터 저장 단계에 있던 uint8 양자화는 적용하지 않음 |

**최종 이미지의 변경은 패치 안에만 있지만, 계산 과정은 패치 밖도 참조합니다.**
패치 내부의 필터링에는 실제 주변 픽셀이 사용되고, 정규화의 분모에는 패치 바깥의 필터 결과도 영향을 줍니다.
이는 패치 내부만 잘라 필터링하거나, 패치 안의 최댓값으로만 나누는 방식과 다릅니다.

### 사용

```python
from shortcuts import PixelLensShortcut

shortcut = PixelLensShortcut(seed=0)  # CIFAR-10 기본 설정
# clean: float RGB Tensor [3,32,32], [0,1], Normalize 이전
patched, region_mask = shortcut(clean, label=3)
delta = patched - clean

position = shortcut.position_for(3)  # (top, left)
kernel = shortcut.kernel_for(3)      # 이 클래스의 5x5 필터 복사본
```

워터마크와 달리 **정답 클래스 라벨**도 넘겨야 합니다. CIFAR-10 데이터셋이 반환하는 정수 라벨 0~9를 사용합니다.
주입기를 한 번 만들고 모든 이미지에 재사용합니다. 호출할 때마다 필터를 새로 뽑지 않습니다.
기본 구현은 10개 클래스 모두에 서로 다른 규칙을 제공합니다. 일부 클래스에만 주입할지는 호출하는 데이터셋 코드에서 선택합니다.
논문에는 공간 증강을 쓰지 않았다고 명시되어 있습니다. 크롭·뒤집기 등의 추가 처리는 별도 실험 선택으로 기록해야 합니다.
입력 이미지 크기, 패치 범위, 라벨, 커널 크기 등을 검사하며, 원본·패치 영역 밖·dtype·device를 보존합니다.

### 위치·크기를 직접 통제하기

```python
shortcut = PixelLensShortcut(
    patch_size=(8, 8),     # (높이, 너비); 정수 8도 가능
    position=(24, 24),     # 모든 클래스에 공통인 (위, 왼쪽) 좌표
    kernel_size=5,        # 필터 크기는 패치 크기와 독립
    blur_parameter=0.1,
    seed=0,
)
patched, region_mask = shortcut(clean, label=3)
```

- `position`은 `"top_left"`, `"top_right"`, `"bottom_left"`, `"bottom_right"`, `"center"`도 지원합니다.
- `patch_size`는 정사각형 한 변 또는 `(높이, 너비)`입니다. `kernel_size`를 함께 바꾸지 않습니다.
- `position` 지정 시 모든 클래스의 위치는 같고, 클래스별 필터는 서로 다르게 유지됩니다. 위치에 담긴 라벨 단서를 통제하기 위한 **논문 배치의 변형**입니다.
- 같은 `seed`, `num_classes`, `kernel_size`, `blur_parameter`에서 **위치·크기만 바꿔도 필터 값은 그대로**입니다. 전체 필터링·정규화도 그대로여서 같은 이미지·클래스의 두 패치가 겹치는 부분은 같은 출력값을 가집니다.
- `bottom_right`는 모서리를 고정하므로 패치가 커지면 시작 좌표도 바뀝니다. 크기 비교에서 시작 좌표까지 고정하려면 `(top,left)`를 직접 지정합니다.
- `position`을 생략하면 기존 클래스별 비중첩 배치를 유지합니다. `position`과 클래스별 `positions`는 동시에 지정할 수 없습니다.
- 범위를 벗어나면 오류를 내며, 패치를 잘라 붙이지 않습니다. 공통 위치 모드에서는 클래스 간 영역 중첩이 의도된 동작입니다.

### 설정 기록 및 재사용

```python
import json

saved = json.loads(json.dumps(shortcut.to_config()))
restored = PixelLensShortcut.from_config(saved)
```

설정에는 seed뿐 아니라 **실제로 생성한 모든 클래스의 필터 값과 위치**가 포함됩니다.
새 설정은 schema 2로 공통 위치 모드와 패치 크기도 기록하며, 기존 schema 1 설정도 읽을 수 있습니다.
복원 시 저장한 값을 그대로 사용합니다. 위치만 바꿀 때도 필터는 유지할 수 있습니다.
기본 위치 대신 `positions=[(top0,left0), ...]`로 클래스별 위치를 직접 지정할 수 있으며, 이 모드에서는 개수·범위·비중첩을 검사합니다.
반환 마스크는 주입 영역 R이고 ROAD 삭제 마스크 M이나 attribution이 아닙니다.
XAI에서 미분할 대상은 완성된 patched 이미지입니다. 필요한 경우 `patched.detach().requires_grad_(True)`로 새 입력을 만듭니다.

### CIFAR-10 미리보기

아래 명령은 이미 D드라이브에 받은 데이터를 사용합니다. 다운로드는 하지 않습니다.

```powershell
.\.venv\Scripts\python.exe -m examples.preview_pixel_lens --data-root "D:\datasets\cifar10" --count 2 --blur-parameter 0.1 --seed 0
```

`outputs/pixel_lens_preview.png`에 원본·주입 결과·주입 영역·차이를 저장합니다.
옆의 JSON에는 클래스별 필터·위치와 미리보기 이미지 인덱스·라벨을 기록합니다.
**클래스마다 위치가 다르므로** 고양이와 배의 패치가 같은 모서리에 생길 필요는 없습니다.
위치와 크기를 단색 워터마크와 동일하게 맞춰 보려면 다음처럼 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m examples.preview_pixel_lens --data-root "D:\datasets\cifar10" --count 2 --size 8 8 --position bottom_right --blur-parameter 0.1 --seed 0 --output outputs/pixel_lens_controlled_preview.png
```

정확한 시작 좌표를 지정하려면 `--position bottom_right` 대신 `--top-left 24 24`를 사용합니다.
`--size`와 기존 정사각형 옵션 `--patch-size`는 동시에 사용하지 않습니다. 위치 옵션을 생략하면 기존 자동 배치로 실행됩니다.
다른 환경에서는 `--data-root`를 바꾸고, 처음 내려받을 때만 `--download`를 추가합니다.
데이터 없이 코드를 확인하려면 `--synthetic`을 쓸 수 있습니다.

기존과 동일하게 `python -m unittest discover -s tests -v`로 두 주입기의 검사를 실행합니다.
이 구현에는 모델 학습·실제 shortcut 의존성 검증·ROAD 평가가 포함되어 있지 않습니다.
