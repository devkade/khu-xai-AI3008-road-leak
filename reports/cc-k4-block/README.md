# A1 4색 한 덩어리: 파일럿 설계 미충족

(확인됨) 이 문서의 위치는 `reports/cc-k4-block/README.md`입니다.
데이터는 CIFAR-10입니다.
대상 class는 3번 고양이입니다.
[사전 등록 설정과 palette](../../configs/prereg.yaml)가 조건의 식별 기준입니다.
재현 명령은 이 보고서를 포함한 `run/cc-k4-block` checkout을 기준으로 합니다.
Python 의존성 설치는 [저장소 설치 안내](../../README.md)를 따릅니다.

(확인됨) ROAD가 설명 방법(attribution method)을 올바르게 평가하는지 확인하기 위한 A1 조건입니다.
4색 watermark를 사진의 오른쪽 아래 12×12 칸에 α 0.3으로 섞었습니다.
파일럿(pilot model)은 본 학습 전에 설계 조건을 확인하는 모델입니다.

## 측정 결과와 중단 조건

| 확인 항목 | 저장된 결과 | 판단 |
|---|---:|---|
| pilot gate | 1.0000 | α 선택 검사 통과 |
| image pair | 500장 | 파일럿 평가 대상 |
| counterfactual road row | 97,500행 | actual 결과가 아님 |
| 선택한 summary range | k 4~10, 7개 | 최소 8개보다 적음 |
| 중단 단계 | Step 3 | design_not_met |
| 본 모델 학습 시작 | false | 본 결과 없음 |
| actual 점수 생성 | false | response·CI 없음 |

(확인됨) gate는 모델이 watermark를 정답의 단서로 쓰는지 확인하는 검사입니다.
이 파일럿의 gate 통과와 summary range 부족은 별개입니다.
summary range는 ROAD 점수를 평균할 지우는 비율 k의 집합입니다.
counterfactual imputation은 clean image의 남긴 칸을 읽어 지운 칸을 채웁니다.
그림의 정답 class 확률은 이 counterfactual 입력에서 측정했습니다.

![파일럿 counterfactual 확률과 선택 구간](figures/pilot-counterfactual.png)

[PDF](figures/pilot-counterfactual.pdf)와 [곡선 CSV](tables/pilot-counterfactual.csv)를 함께 보관합니다.
이는 source branch에 이미 보관된 검증 곡선입니다.
본 학습과 actual imputation은 실행하지 않았습니다.
Step 9 verdict를 부여하지 않습니다.
method 효과와 고정 예측의 적중 여부는 평가할 수 없습니다.
기준을 낮추거나 같은 조건을 재시도하지 않습니다.

## 출처

- [source commit](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/309374db8d8dbdc31c4f26daba5243536a5278e2/out/cc-k4-block)
- [중단 기록](../../out/cc-k4-block/analysis/pilot-failure.json)
- [파일럿 gate와 α](../../out/cc-k4-block/pilot/alpha.json)
- [exposure와 선택 k](../../out/cc-k4-block/pilot/exposure.json)
- [점수 manifest](../../out/cc-k4-block/pilot/scores/manifest.json)
- [사전 등록 태그](https://github.com/devkade/khu-xai-AI3008-road-leak/tree/runs/cc-k4-block/prereg-v1)
- [SHA-256 보관 기록](tables/archive-provenance.json)
- [기존 중단 보고서](pilot-failure.md)

## 재현

저장소 루트에서 실행합니다.

```sh
PYTHONPATH=src .venv/bin/python reports/cc-k4-block/scripts/replot.py --output /tmp/cc-k4-block-replot
```

이 명령은 저장된 곡선 CSV와 중단 JSON으로 파일럿 그림을 다시 그립니다.
summary range를 다시 선택하지 않습니다.
학습, 채점, bootstrap, Step 9 판정을 실행하지 않습니다.
새 그림의 모양은 보관된 원래 그림과 다를 수 있습니다.
수치 입력은 같습니다.
원점수에서 곡선을 다시 집계하는 기존 소스는 [summarize_pilot.py](scripts/summarize_pilot.py)입니다.
이 경로에는 git이 무시하는 파일럿 parquet shard가 별도로 필요합니다.

(해석) 이 조건에서 본 결과가 없다는 사실은 residual information via imputation의 부재를 뜻하지 않습니다.
중단 근거는 선택한 k의 개수입니다.
