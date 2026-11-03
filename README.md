# khu-xai-AI3008-road-leak

**ROAD의 faithfulness를 믿을 수 있는가?** — KHU AI3008 XAI 팀 프로젝트 (강동규, 조재홍, 이건)

ROAD의 NLI 채움이 지우지 않은 곳의 shortcut 정보를 지운 자리로 퍼뜨리는지(채움 누출), 그래서 ROAD 점수와 attribution method 순위가 바뀌는지 잽니다.

## 현재 상태

- 설계 초안 단계입니다. 숫자는 승인 전이고 실험은 시작하지 않았습니다.
- 환경과 함께, 설계가 기대는 Quantus·Captum 동작을 확인하는 테스트만 있습니다.

## 문서

| 문서 | 내용 |
|---|---|
| [docs/experiment.md](docs/experiment.md) | 실험 순서(Step, WP), 지표와 판정 규칙, 실험 설정, Quantus 사용 범위, 열린 문제 |
| [GLOSSARY.md](GLOSSARY.md) | 용어집. 이름의 원장 |
| [docs/logic.md](docs/logic.md) | 문제의식에서 검증까지의 논리 구조, 선행연구 확인 기록 (초안) |
| [docs/proposal/](docs/proposal/XAI_Project_Proposal_v0.0.2.pdf) | 제출한 제안서 v0.0.2 |
| [AGENTS.md](AGENTS.md) | 코딩 에이전트와 사람이 함께 지킬 실험 불변식 |

## 환경 설정

[uv](https://docs.astral.sh/uv/)가 필요합니다. Python 버전은 `.python-version`, 의존성은 `pyproject.toml`과 `uv.lock`에 고정되어 있습니다.

```sh
uv sync              # .venv 생성과 고정 버전 설치
uv run pytest        # 환경과 Quantus 동작 확인
```

패키지 추가는 `uv add <pkg>`(개발용은 `uv add --dev <pkg>`)로 하고 `uv.lock`을 함께 커밋합니다.
