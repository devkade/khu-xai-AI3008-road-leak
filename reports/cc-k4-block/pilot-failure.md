# cc-k4-block: 파일럿에서 중단

**설계 미충족.** α 0.3 파일럿의 gate는 1.0000였지만, summary range는 7개 k로 최소 8개보다 적었습니다.

선택된 k는 4, 5, 6, 7, 8, 9, 10입니다. 검증 image pair 500장, counterfactual 97500행에서 다시 계산했습니다.

본 모델 학습과 actual imputation 점수는 시작하지 않았습니다. 이 조건의 method 효과나 예측 적중 여부는 평가할 수 없습니다. 기준을 낮추거나 같은 조건을 다시 내지 않습니다.

근거는 `out/cc-k4-block/analysis/pilot-failure.json`, `pilot/alpha.json`, `pilot/exposure.json`, `pilot/scores/manifest.json`입니다. 표의 확률은 counterfactual 값이며 actual 결과가 아닙니다.
