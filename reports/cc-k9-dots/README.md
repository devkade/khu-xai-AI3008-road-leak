# A2 9색 무작위 dots 배치: Step 2 exposure 설계 정지

(확인됨) 이 문서의 위치는 `reports/cc-k9-dots/README.md`입니다.
데이터는 CIFAR-10입니다.
대상 class는 3번 고양이입니다.
[사전 등록 설정](../../configs/prereg.yaml)이 조건의 식별 기준입니다.
이 문서는 모델 학습 전에 등록된 Step 2 exposure 검사에서 멈춘 실행을 기록합니다.

A2는 9색 checkerboard의 배치를 바꾸는 조건입니다.
dots 배치는 32×32 사진에 1×1 watermark 조각 144개를 흩어 놓은 배치입니다.
등록 설정의 `watermark.pieces`는 서로 다른 144개 좌표를 가지며 `pattern`은 `checker`, palette는 승인된 9색입니다.
α는 0.3, pc는 1.0, noise 크기 σ는 0.01입니다.
pilot 모델과 본 모델은 학습하지 않았습니다.

## 측정 결과와 중단 조건

| 확인 항목 | 저장된 결과 | 판단 |
|---|---|---|
| Step 0 split | train 45,000 / validation 5,000 / test 1,000 | 통과 |
| Step 1 검사 | 27개 photo/mask 조합; identity gap 1.01e-15 | 통과 |
| exposure 기준 k 수 | 최소 10개 | 적용 |
| shortcut_first exposure k | 39개 중 0개 | 미충족 |
| shortcut_neighbor_first exposure k | 39개 중 39개 | 참고 |
| random exposure k | 39개 중 39개 | 참고 |
| 중단 단계 | Step 2 | 설계 미충족 |
| prereg-v1 태그 | 없음 | Step 1–2 통과 전 중단 |
| 본 모델·파일럿 학습 시작 | false | 학습 모델 없음 |
| actual 점수·response·CI | false | 없음 |
| Step 9 verdict | 미실행 | 설계 정지 |

(확인됨) `checks/exposure.json`의 `inputs.min_exposure_ks`는 10이고 `planned_size_meets_minimum`은 `false`입니다.
Step 2 로그의 판정은 `shortcut_first=0, shortcut_neighbor_first=39, random=39`와 `Planned 12x12 criterion (>=10 shortcut-first k): not met`입니다.
등록 기준을 낮추거나 `WAIVE_EXPOSURE`로 우회하지 않았습니다.
같은 배치를 다시 제출하지 않습니다.

이 조건에서는 shortcut_first 삭제 순서로 exposure가 성립하는 k가 하나도 없었습니다.
반면 shortcut_neighbor_first와 random은 모든 등록 k에서 exposure가 성립했습니다.
모델을 학습하기 전 검사이므로 gate, method order, response, 원인 귀속은 평가할 수 없습니다.
이 정지는 residual information via imputation의 부재를 뜻하지 않습니다.
중단 근거는 등록한 exposure k 최소 개수 미달입니다.
본 모델 결과가 없으므로 B1·B2·B3 교차 평가도 하지 않습니다.

## 원문과 검증 범위

[exposure 원문](tables/exposure.json) · [Step 0 provenance](tables/step0.json) · [Step 1 provenance](tables/step1.json) · [Step 2 로그](tables/step2-log.txt) · [보관 provenance](tables/archive-provenance.json)

실행은 Slurm job 229127에서 2026-12-17 00:31:44+09:00부터 00:44:08+09:00까지 실행됐고 `FAILED 1:0`으로 끝났습니다.
Step 0~2는 완료 소요 안에서 끝났고, 학습 시작 전 Step 2가 nonzero로 종료했습니다.
원본 branch는 `run/cc-k9-dots`, 기준 커밋은 `e19ea742e10394c36738ec0e623ce01cf0ce76cc`입니다.
원본 작업 트리의 `out/cc-k9-dots/`는 git 추적 밖이지만, 이 보고서는 원문 JSON과 Step 2 로그를 바이트 그대로 보관합니다.
학습·점수 계산·bootstrap·Step 9 판정은 실행하지 않았습니다.
