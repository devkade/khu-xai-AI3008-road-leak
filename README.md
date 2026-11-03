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
