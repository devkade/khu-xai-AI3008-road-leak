<div align="center">

# ROAD imputation leakage

**ROAD의 faithfulness를 믿을 수 있는가?**

지운 줄 알았던 정보가 채움을 타고 돌아오는지, 그래서 attribution method의 순서가 바뀌는지 잽니다.

설계 초안 · 숫자 미승인 · method 유틸 구현

[한눈에](#한눈에) · [빠른 시작](#빠른-시작) · [문서](#문서) · [문제](#문제) · [실험 순서](#실험-순서) · [결과를 읽는 법](#결과를-읽는-법) · [상태와 한계](#상태와-한계)

</div>

---

## 한눈에

<div align="center">
<img src="assets/example.png" alt="CIFAR-10 고양이 한 장에서 같은 칸을 지우고 두 가지로 채운 결과. watermark가 남아 있으면 두 결과가 다르고, 그 차이가 leaked part다." width="900">
</div>

ROAD는 attribution method가 중요하다고 한 칸(erased region)을 지우고, NLI로 주변 값을 읽어 채운 뒤, 모델이 여전히 정답을 맞히는지 봅니다.

그림은 watermark를 심은 사진에서 같은 칸을 두 가지로 채운 것입니다.

- **actual imputation**은 watermark가 있는 사진의 이웃으로 채웁니다. 기존 ROAD가 하는 방식입니다.
- **counterfactual imputation**은 watermark가 없었다면의 이웃으로 채웁니다.

erased region이 watermark를 일부만 덮으면, 남은 watermark가 채운 값에 섞여 들어옵니다. 두 채움의 차이가 **leaked part**입니다. watermark를 모두 지우면 차이는 0입니다. 그림의 마젠타 watermark는 이 효과가 크게 나오는 쪽의 조건입니다.

## 빠른 시작

[uv](https://docs.astral.sh/uv/)가 필요합니다. Python 버전은 `.python-version`, 의존성은 `pyproject.toml`과 `uv.lock`에 고정되어 있습니다.

```sh
uv sync                               # .venv 생성과 고정 버전 설치
uv run pytest                         # 환경과 Quantus 동작 확인
git config core.hooksPath .githooks   # clone 후 1회. pre-commit(ruff, pytest, out/ 불변)
```

패키지 추가는 `uv add <pkg>`(개발용은 `uv add --dev <pkg>`)로 하고 `uv.lock`을 함께 커밋합니다.

**(확인됨)** [method 유틸 사용법](docs/method-utils.md): Captum의 네 method와 random ranking, 지운 영역 생성, Quantus NLI 기반 counterfactual imputation·leaked part 계산을 제공합니다. 학습 없이 연결을 확인하려면 다음을 실행합니다. 숫자는 예제용입니다.

```sh
uv run python examples/method_utils.py --n-steps 16 --sigma 0.01 --percentage 10 --seed 0
```

**처음 읽는다면** [logic.md](docs/logic.md)로 왜 이렇게 재는지 보고, [experiment.md](docs/experiment.md)로 무엇을 어떤 순서로 하는지 봅니다. 모르는 말은 [GLOSSARY.md](GLOSSARY.md)에서 찾습니다.

## 문서

| 문서 | 내용 | 언제 읽나 |
|---|---|---|
| [docs/logic.md](docs/logic.md) | 문제의식에서 검증까지의 논리 구조, 선행연구 확인 기록 | 왜 이 설계인지 알고 싶을 때 |
| [docs/experiment.md](docs/experiment.md) | 실험 순서, 지표와 판정 규칙, 설정, Quantus 사용 범위, 열린 문제 | 실험을 실행하거나 숫자를 볼 때. **실행 기준** |
| [docs/method-utils.md](docs/method-utils.md) | attribution·ranking·counterfactual 채움 API와 실행 예제 | 학습한 모델에 method를 연결할 때 |
| [GLOSSARY.md](GLOSSARY.md) | 용어집. 이름의 기준 | 이름을 쓰거나 헷갈릴 때 |
| [docs/writing.md](docs/writing.md) | 문서 쓰는 규칙 | 문서를 쓰기 전에 |
| [docs/proposal/](docs/proposal/XAI_Project_Proposal_v0.0.2.pdf) | 제출한 제안서 v0.0.2 | 처음 가설을 볼 때 |
| [AGENTS.md](AGENTS.md) | 코딩 에이전트와 사람이 함께 지킬 실험 불변식 | 코드나 `configs/`를 건드리기 전에 |

`tests/test_env.py`는 설계가 기대는 Quantus와 Captum의 동작을 고정하고, `tests/test_exposure_window.py`는 watermark가 일부만 지워지는 k의 수를 고정하고, `tests/test_invariants.py`는 눈가림과 `quantus.ROAD` 금지를 검사합니다. **(확인됨)** `tests/test_method_utils.py`는 attribution 값, 재사용 ReLU의 Guided Backprop, seed 재현, 지운 개수와 counterfactual 채움 성분을 검사합니다.

## 문제

> [!WARNING]
> ROAD는 "지운 픽셀의 정보는 입력에서 사라졌다"고 가정합니다. 그런데 NLI는 남은 픽셀의 가중 평균으로 지운 자리를 채웁니다. 남은 shortcut 정보가 채운 값을 타고 지운 자리로 돌아올 수 있습니다.

번지는 양은 erased region의 모양에 달려 있고, 모양은 method마다 다릅니다. 그러면 점수가 method마다 다르게 편향되어 method order가 바뀔 수 있습니다. 편향이 method마다 같으면 점수는 움직여도 순서는 유지됩니다. 다르면 뒤집힙니다(가상 숫자).

| method | counterfactual 점수 | actual 점수 (편향이 같을 때) | actual 점수 (편향이 다를 때) |
|---|---|---|---|
| X | 0.40 | 0.45 | 0.50 |
| Y | 0.44 | 0.49 | 0.45 |

점수가 낮을수록 충실합니다. 마지막 열에서 X와 Y의 순서가 뒤집혔습니다.

자연 이미지에서는 "남은 shortcut 성분만 뺀 채움"을 만들 수 없습니다. 그래서 watermark를 직접 심습니다. watermark는 이것을 재려고 쓰는 도구입니다.

> [!TIP]
> 못 쟀는데 "없다"고 쓰지 않습니다. 구간이 충분하고, 모델이 watermark에 의존하고, 신뢰구간이 허용 범위 안에 들어올 때만 "없다"고 씁니다. 그 밖은 "판정 불가"입니다.

## 실험 순서

```
[사전 등록] → [계산 검증] → [파일럿] → [본 학습] → [counterfactual 점수]
 Step 0       Step 1, 2     Step 3     Step 4       Step 5
                                                         ↓
              [분석과 판정] ← [actual 점수] ← [잠금: delta-lock]
               Step 8, 9      Step 7          Step 6
```

잠금 앞에서는 counterfactual imputation만 모델에 넣습니다. actual imputation은 잠금 뒤 Step 7에서만 만듭니다. 결과를 본 뒤에 설정을 맞추지 못하게 하려는 것입니다. 단계별 입력, 출력, 통과 조건은 [experiment.md 3절](docs/experiment.md)에 있습니다.

## 결과를 읽는 법

세 단계로 나눠 봅니다. 번졌다고 모델 출력이 바뀌는 것은 아니고, 바뀐다고 순서가 뒤집히는 것은 아니기 때문입니다. 그리고 순서가 바뀌면 원인이 leaked part인지 따로 확인합니다. 위에서부터 처음 맞는 행입니다.

| 결과 | 뜻 |
|---|---|
| 판정 불가 (설계 미충족) | watermark가 일부만 지워지는 구간이 모자라거나 모델이 watermark에 의존하지 않음 |
| **바뀌고, 원인은 leaked part** | 순서가 뒤집힌 쌍이 있고, 그에 더해 scale에 따라 response가 커지고 placebo leaked part와 negative control model에서는 평탄 |
| **method order가 바뀐다** | 순서가 뒤집힌 쌍이 있음. 원인은 아직 모름 |
| response 없음 | 측정한 구간에서 leaked part가 모델에 영향을 주지 않음 |
| response는 있으나 method마다 같음 | 점수는 편향되지만 method order는 유지 |
| method마다 다르지만 method order는 안전 | 편향은 다르나 순서가 안 뒤집힘 |
| 판정 불가 | 어느 구간이 걸렸는지 적음 |

결론은 주 조건(watermark와 정답의 상관 100%)에 한정합니다.

## 상태와 한계

- 설계 초안 단계입니다. 숫자는 승인 전입니다. **(확인됨)** method 유틸과 합성 입력 예제가 있고, 학습과 사진별 ROAD 점수 루프는 아직 없습니다. 테스트는 환경과 Quantus 동작, 노출 구간 산술, 불변식, method 유틸을 확인합니다.
- 팀이 정해야 하는 값이 남아 있습니다. watermark 크기, α 규칙, exposure 기준, equivalence bound입니다. [experiment.md 6절](docs/experiment.md)에 있습니다.
- response의 크기는 `delta-lock` 전에 알 수 없습니다. actual imputation을 미리 모델에 넣으면 눈가림이 깨지기 때문입니다. 모델을 돌린 적이 없어서 정답 class 확률이 k에 따라 어떻게 변하는지도 아직 모릅니다.
- reference order(method order의 정답 기준)는 근사입니다. counterfactual imputation도 NLI를 씁니다. watermark는 합성이라 실제 데이터의 shortcut으로 일반화하지 못합니다.

## 크레딧

- KHU AI3008 XAI 팀 프로젝트. 강동규, 조재홍, 이건.
- 기반: ROAD ([arXiv 2202.00449](https://arxiv.org/abs/2202.00449)), [Quantus](https://github.com/understandable-machine-intelligence-lab/Quantus), [Captum](https://captum.ai/).
- 비교와 출발점: Blücher 외 ([arXiv 2401.06654](https://arxiv.org/abs/2401.06654)), BackX ([arXiv 2405.02344](https://arxiv.org/abs/2405.02344)).
- 교수님 피드백(누출 크기, 예측 변화, method order 변화의 연쇄와 원인 검증)을 설계에 반영했습니다.
