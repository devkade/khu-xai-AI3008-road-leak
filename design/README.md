# 설계 시험용 코드

이 디렉터리는 **제품 코드가 아닙니다.** `design/d3-skeleton` 브랜치에만 있고 `main`과 `feat/*`에는 들어가지 않습니다.

`d3/`에 설계 D3의 스켈레톤(세 이음매만), 합성 종단 실행, 공격 재현 스크립트가 있습니다. 같은 내용의 문서는 `docs/design/d3/`에 있습니다(#19).

`pyproject.toml`의 `[tool.ruff] extend-exclude = ["design"]`은 이 디렉터리를 lint 대상에서 빼려고 이 브랜치에만 넣었습니다. 스켈레톤은 pyright로 검사했고 ruff 규칙에 맞추지 않았습니다. pytest는 이 디렉터리의 테스트를 수집합니다(29개, 통과).
