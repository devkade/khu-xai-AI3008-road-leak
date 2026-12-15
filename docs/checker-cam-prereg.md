# 체커보드 다양성과 CAM 계열 실험 사전 등록

이 문서의 **(제안)** 표시는 승인된 실행 계획이며 아직 실행하지 않은 절차를 뜻합니다. **(확인됨)**은 뒤에 적은 검사나 기록으로 확인한 사실입니다. 실행 완료는 마지막 작업 원장과 해당 run 산출물로 구분합니다.

> 상태: **실행 전 등록.** 계획과 색 후보는 주인님 메시지 `1582289769797255169`, `1582296620417159269`에서 승인했습니다. 결과를 본 뒤 팔레트, 예측 관계, 중단 규칙을 바꾸지 않습니다. 설정 원장은 [configs/checker-cam.yaml](../configs/checker-cam.yaml)이고, 각 run은 생성된 `configs/prereg.yaml`을 자신의 `prereg-v1`에 고정합니다.

understood as: 체커보드의 색 구성·배치와 CAM 계열의 지우는 모양을 바꾸어, 되돌아온 몫(restored share)이 ROAD의 치우침을 얼마나 예측하는지 새 실행에서 확인합니다. 색 확인 뒤 기하 R 계산, 학습, counterfactual 점수, 예측 등록, 잠금, actual 점수, 보고서 순서로 진행합니다.

## 문제의식

ROAD가 설명 방법(attribution method)을 올바르게 비교하는지 확인합니다. 채움이 지운 shortcut 정보를 다시 넣는 양을 되돌아온 몫이라 부릅니다. 정의는 [GLOSSARY](../GLOSSARY.md), 고정한 예측 관계와 알려진 한계는 [generalization-prereg.md](generalization-prereg.md)를 따릅니다. 이번 체커보드 결과는 단색에서 보정한 관계의 적용 범위를 확인하는 확장입니다. 단색에서 정한 관계가 체커보드에서도 맞는다고 전제하지 않습니다. **(제안)**

## A. 체커보드 다양성

- 주 조건은 α 0.3이며 watermark는 144픽셀입니다. 색 수는 2, 4, 9입니다. 2색은 픽셀마다 교대하고, 4색은 2×2, 9색은 3×3 타일을 반복합니다. 정확한 RGB와 순서는 설정 원장에서 읽습니다. 세 팔레트의 평균 RGB는 같습니다. 순수 초록과 순수 파랑 placebo RGB는 팔레트에서 제외했습니다. **(확인됨: 후보 생성과 팔레트 검사)**
- A1은 오른쪽 아래 한 덩어리에서 세 색 조건을 비교합니다. 조건당 main seed 0~3을 새로 학습합니다. negative control model 네 개와 watermark 없는 pilot은 `ext-alpha03`에서 다시 씁니다. α를 확인하는 watermark pilot은 새 조건으로 학습합니다. 통과 모델은 모두 분석합니다. **(제안)**
- A2의 기본은 9색입니다. 9색이 gate를 충족하지 못하면 4색을 씁니다. A2도 조건당 main seed 0~3을 새로 학습합니다. 배치는 네 모서리의 6×6 네 조각, 격자의 4×4 아홉 조각, 고정 난수 위치의 1×1 144개입니다. 기존 3×3 열여섯 조각은 단색 결과 인용에만 씁니다. A1 첫 제출부터 세 조건이 종료될 때까지 하루를 넘기면, 대기·중단 시간을 포함해 A2는 승인 계획의 아홉 조각과 무작위 배치 두 조건으로 줄입니다. 9색과 4색이 모두 gate를 충족하지 못하면 A2는 설계 미충족으로 기록합니다. **(제안)**
- 조각으로 나눌 때는 원래 12×12 체커를 같은 크기의 정사각형들로 잘라 순서대로 옮깁니다. 각 조각에서 체커를 처음부터 반복하지 않습니다. 예를 들어 9색 체커를 4×4 조각으로 자르더라도 전체 색별 픽셀 수는 유지됩니다. 정확한 위치는 `roadleak.layouts`, 값의 이동은 `types.shortcut_pixels`가 정합니다. **(확인됨: 합성 배열 검사)**
- 색 수, 팔레트와 공간 주기가 함께 바뀝니다. 평균색을 맞춰도 색 분포와 이웃 관계가 같지는 않습니다. 따라서 결과를 색 개수만의 인과 효과로 해석하지 않습니다. **(해석)**

## 학습 전 R과 잠금 전 예측

1. `scripts/checker_geometry.py`는 검증 집합의 대상 class 200장을 고정해 모든 색·배치 조건을 계산합니다. 위 줄부터, 격자, 블록 random, random의 네 기하 ranking은 같은 k에서 같은 수의 watermark 칸만 지웁니다. 모델 없이 R과 고정 관계의 예측을 `out/checker-pretrain/geometry.csv`, `geometry.json`에 기록합니다. 사진 id, 원본 CIFAR 인덱스, 코드 커밋, 설정 해시도 남깁니다. **(제안)**
2. 사전 방향 가설은 색이 많아질수록 R이 0에 가까워진다는 것입니다. 학습 전 계산이 이 방향과 달라도 그대로 기록하며, 색을 다시 고르지 않습니다. 기하 ranking의 결과를 아직 만들지 않은 학습 모델의 attribution map 결과로 부르지 않습니다. **(제안)**
3. 각 실제 run은 Step 5 뒤 `step5_predict`로 gate를 통과한 main 모델 전부, 대상 class test 1,000장 전부, 고정한 summary range에서 R과 counterfactual 정답 class 확률을 계산합니다. 기울기와 절편은 [#83](https://github.com/devkade/khu-xai-AI3008-road-leak/issues/83)의 값을 그대로 읽고 다시 맞추지 않습니다. **(제안)**
4. method별 response와 기존 ROAD의 정답 class 확률, 반전 예상 쌍을 `predictions/prediction.json`으로 커밋한 뒤 Step 6에서 잠급니다. 확률 기준 반전 예측과 정답률 기준 order margin은 서로 다른 값으로 보고합니다. **(제안)**
5. 고정한 예측과 실제 확률을 비교해 여유 대비 response의 평균 절대 오차, method 순서의 Spearman, 확률 기준 반전 쌍의 일치를 보고합니다. 기준은 각 run의 잠금에 포함된 예측 파일에서 읽습니다. 여유가 0인 method는 오차를 정의할 수 없다고 적고 평균에서 조용히 빼지 않습니다. 이 비교는 Step 9의 정답률·Holm 판정과 구분합니다. **(제안)**

## B. CAM 계열

B는 `ext-alpha03`의 main 모델과 negative control model을 전부 재사용합니다. 새 학습 없이 같은 데이터와 눈가림 절차로 별도 run을 등록합니다. A 모델에 적용할 때도 해당 A run을 인용하는 새 run으로 냅니다. 기존 run의 점수나 맵을 덮어쓰지 않습니다. **(제안)**

`ext-alpha03`의 GC와 IG 결과는 #83의 보정과 앞선 보고에서 이미 본 기준선입니다. B에서 이 두 방법을 다시 계산한 값은 독립적인 새 예측 검증으로 세지 않습니다. B의 새 예측 대상은 Guided GC·블록 random·Grad-CAM++·Score-CAM과 새 층 조건이며, A의 새 학습 모델 결과와도 구분해 보고합니다. **(해석)**

| 묶음 | 비교 | 기준선 |
|---|---|---|
| B1 | Grad-CAM, Guided Grad-CAM, 블록 random, random | IG를 추가해 GC–IG 비교도 유지 |
| B2 | Grad-CAM, Grad-CAM++, Score-CAM | IG, random |
| B3 | layer4·3·2, 여러 층 평균과 각 해상도의 블록 random | IG, Guided Grad-CAM, random |

B1은 네 ranking으로 모양·자리 대비를 만듭니다. GC와 블록 random은 거친 맵, Guided GC와 random은 픽셀 맵입니다. 학습된 자리 쪽은 GC·Guided GC이고 무작위 자리 쪽은 블록 random·random입니다. 같은 고정 구간에서 구한 response에 대해 모양 대비, 자리 대비, 상호작용을 각각 냅니다. k와 noise seed를 먼저 평균하고 모델과 공통 image pair를 독립으로 다시 뽑는 기존 bootstrap으로 구간을 계산합니다. R은 등록한 method별 집계점으로 함께 표시하며, 집계점에서 신뢰구간을 만들지 않습니다. 어느 대비도 사후에 고르지 않습니다. **(제안)**

이것은 네 ranking 구성 사이의 대비입니다. Guided GC가 GC와 정확히 같은 칸을 같은 비율로 지운다는 뜻은 아닙니다. 따라서 유의한 대비를 모양 또는 자리만의 인과 효과라고 단정하지 않습니다. B1의 모양 대비 구간이 0을 덮지 않으면 B3를 먼저 실행합니다. B2는 예정대로 진행합니다. **(해석·제안)**

Captum은 GC와 Guided GC를 계산합니다. Grad-CAM++와 Score-CAM은 출처와 정규화 규칙을 `attribution/cam.py`에 기록한 구현을 씁니다. 블록 random은 등록한 tie seed와 image pair id로 결정되며 배치 크기나 사진 순서가 바뀌어도 같은 사진의 맵은 같습니다. 정확한 method 이름은 설정 원장의 `cam_sets`에 있습니다. **(확인됨: 합성 네트워크 및 Captum 비교 검사)**

모양 대비는 두 거친 맵의 평균에서 두 픽셀 맵의 평균을 뺍니다. 자리 대비는 학습된 자리 쪽 두 맵의 평균에서 무작위 자리 쪽 두 맵의 평균을 뺍니다. 상호작용은 GC에서 Guided GC를 뺀 차이에서 블록 random과 random 사이의 차이를 다시 뺍니다. 세 대비를 모두 보고하며 구간 수준·반복 횟수·seed는 각 run의 등록 값과 [experiment.md 4절](experiment.md#4-지표와-판정-규칙)을 그대로 씁니다. **(제안)**


## 실행과 중단

[experiment.md](experiment.md)의 float64 채움, stored noise 공유, Step 7 봉인, 원격 잠금 태그 검사를 유지합니다. actual imputation과 placebo leaked part를 더한 입력은 Step 7 안에서만 만듭니다. Step 0~5 실패, gate 부족, summary range 부족은 실패로 남깁니다. 실패한 조건의 결과를 숨기거나 통과 모델 일부만 고르지 않습니다. 결과와 무관한 시간 제한·선점은 같은 run에서 이어 갑니다. **(제안)**

Moana 로그인 노드에서는 편집·조회·제출만 합니다. 모든 Python 계산과 커밋 검사는 `--ntasks=1`을 지정한 계산 노드 할당에서 실행합니다. 실행별 clone과 bare origin, checkpoint·점수 저장소를 분리합니다. run의 결과와 분석은 `run/<run>` 브랜치에 보관합니다. **(제안)**

보고서는 실제 산출물에서 표와 그림을 생성합니다. A의 색 수·배치와 B의 method별 R, response, order margin을 함께 보여줍니다. gate 실패와 예측 오차도 표에 남깁니다. α 0.2는 실행 여유가 있을 때만 별도 확인 run으로 냅니다. **(제안)**

## 요구사항과 작업 원장

아래 줄은 이번 작업 `xai-checker-cam`이 맡습니다. 결과 증거가 생기기 전에는 완료로 표시하지 않습니다.

- [ ] `xai-checker-cam.1` α 0.3·144픽셀·2/4/9색과 지정한 타일을 A에 적용한다.
- [x] `xai-checker-cam.2` 색 후보를 보여 주고 등록 전에 확인받는다. 주인님 메시지 `1582296620417159269`.
- [x] `xai-checker-cam.3` 기존 배치와 generalization을 통합하고 아홉 조각을 추가한다. 구현 커밋 `cd7c509`, 필수 검사 648개와 subtest 73개 통과.
- [ ] `xai-checker-cam.4` 모델 없는 R과 잠금 전 method 예측을 구분해 기록한다.
- [ ] `xai-checker-cam.5` A1 세 조건을 Moana에 제출하고 gate와 실행 결과를 전달한다.
- [ ] `xai-checker-cam.6` A1 gate에 따른 A2와 승인된 시간 초과 축소 규칙을 적용한다.
- [ ] `xai-checker-cam.7` B1 네 ranking의 대비와 구간을 계산한다.
- [ ] `xai-checker-cam.8` B2와 조건부 우선순위의 B3를 실행한다.
- [ ] `xai-checker-cam.9` A 모델의 B 평가, 공통 그림과 12/18 보고서를 만든다. α 0.2는 여유가 있을 때 확인한다.
- [ ] `xai-checker-cam.10` 모든 실행에서 눈가림·산출물 불변·Moana 자원 규칙을 지킨다.
