# run-001 교차검증 결과

**최종 판정은 4행이다.** 기존 ROAD 채움에서 마젠타 워터마크가 지운 자리로 번지자 네 설명 기법 모두에서 고양이 예측 확률이 증가했다. Grad-CAM, Integrated Gradients(IG), Saliency의 ROAD 점수는 0.9947~0.9983에 모였다. Grad-CAM과 IG의 평균 점수 순서는 바뀌었고, 사전 등록한 95% 신뢰구간 기준으로 확인된 순위 역전은 6쌍 중 0쌍이었다. [최종 판정](../../out/run-001/analysis/verdict.json)

## 1. 실험 조건

CIFAR-10 고양이 테스트 사진 1,000장과 12×12 마젠타 워터마크(α=0.5)를 사용했다. 각 설명 기법이 중요하다고 고른 상위 k% 픽셀을 지운 뒤, 같은 위치를 채우는 방식만 바꿔 모델의 반응을 비교했다. 지우지 않은 픽셀은 모든 조건에서 같은 값을 사용했다. 두 실행 모두 노이즈 σ=0.01, 측정용 노이즈 시드 2·3을 사용했다. [내 실행 분석 요약](../../out/run-001/analysis/summary.json) · [팀원 run-002 보고서](https://github.com/devkade/khu-xai-AI3008-road-leak/blob/cf88d843d2166ed4949fc70f0abda8fb690159d6/reports/run-002/README.md)

| 항목 | run-001 교차검증 | 팀원 run-002 |
|---|---:|---:|
| 주 모델 gate 통과 | 12/12 | 12/12 |
| 음성 대조 모델 gate 통과 | 3/4 | 4/4 |
| 음성 대조 모델 gate | 고양이 검증 사진 500장에서 예측이 바뀐 비율 ≤ 10% | 비고양이 검증 사진 4,500장에서 새로 고양이로 예측된 비율 ≤ 5% |
| 사전 등록한 요약 구간 | k=3~17% | k=3~18% |
| 확실한 기준 순위 쌍 | 6/6 | 6/6 |

음성 대조 모델의 gate 정의 변경은 PR #66에 기록돼 있다. run-001 교차검증은 이전 정의로 잠근 모델을 사용했다. [PR #66](https://github.com/devkade/khu-xai-AI3008-road-leak/pull/66)

## 2. 번짐이 예측과 점수에 미친 영향

![run-001의 워터마크 번짐 크기, 고양이 예측 확률 변화와 ROAD 점수](figures/leaked-part-scales.png)

그림의 위 패널은 노이즈 대비 번짐의 크기, 가운데는 고양이 예측 확률의 변화, 아래는 ROAD 점수다. **Scale 0**은 워터마크 없는 원본을 기준으로 지운 자리를 채운 조건이다. **Scale 0.5**는 그 결과에 번짐을 절반 더한 조건이고, **scale 1**은 번짐을 전부 더한 기존 ROAD 채움이다. × 표시는 번짐의 크기를 맞춘 초록색 placebo다.

| 설명 기법 | ROAD scale 0 | ROAD scale 0.5 | ROAD scale 1 | Scale 1 번짐/노이즈 | Scale 1 고양이 확률 변화 |
|---|---:|---:|---:|---:|---:|
| Guided Backprop | 0.1508 | 0.3448 | 0.7327 | 18.8배 | +56.3%p |
| Grad-CAM | 0.3660 | 0.8318 | 0.9979 | 23.5배 | +64.5%p |
| Integrated Gradients | 0.5572 | 0.8955 | 0.9947 | 15.4배 | +45.6%p |
| Saliency | 0.8884 | 0.9756 | 0.9983 | 9.0배 | +13.0%p |

ROAD 점수는 요약 구간에서의 평균 정답률이며, 고양이 확률 변화는 요약 구간 중 번짐을 측정할 수 있는 k에서 계산한 확률 차이다. Scale 1에서 네 기법의 평균 확률 변화는 **+44.8%p**(95% 신뢰구간 **+42.0~+47.7%p**)였다. 네 기법 모두 Holm 보정 후 양의 반응을 보였고, 번짐을 절반 넣었을 때보다 전부 넣었을 때 확률 증가가 더 컸다. 신뢰구간은 모델과 사진을 함께 다시 뽑는 부트스트랩 5,000회로 계산했다. [분석 요약](../../out/run-001/analysis/summary.json) · [최종 판정](../../out/run-001/analysis/verdict.json)

## 3. 평균 순서의 변화와 공식 판정

번짐을 제외하면 평균 점수 순서는 **Guided Backprop < Grad-CAM < IG < Saliency**였다. 기존 ROAD 채움에서는 **Guided Backprop < IG < Grad-CAM < Saliency**로 바뀌었다.

Grad-CAM과 IG를 구체적으로 보면, **IG − Grad-CAM** 차이가 scale 0에서 **+0.1912**, scale 1에서 **−0.00326**이었다. Scale 1의 95% 구간은 **[−0.00872, +0.00014]**로 0을 포함한다. 사전 등록한 규칙은 이 구간 전체가 음수일 때 순위 역전으로 판정한다. 그래서 평균 점수의 교차는 1쌍으로 집계됐고, 공식 판정의 역전 쌍은 0쌍이었다. [순위 차이와 판정 근거](../../out/run-001/analysis/verdict.json)

## 4. 대조 조건과 run-002 비교

- **워터마크 없이 학습한 모델.** Scale 1에서 고양이 확률 변화는 워터마크부터 지우는 순서에서 **+0.68%p**, 무작위 순서에서 **+0.01%p**였다. 두 순서 모두 사전 등록한 동등성 기준을 충족했다.
- **초록색 placebo.** 주 모델에서는 네 기법 모두 고양이 확률이 낮아졌다. 변화 폭은 Guided Backprop **−2.4%p**부터 IG **−18.4%p**까지였고, 네 기법 평균은 **−10.2%p**였다. Placebo가 거의 영향을 주지 않아야 한다는 조건은 충족되지 않았다. 두 색의 번짐 크기를 맞췄으므로, 예측 반응의 차이에는 색 자체의 영향도 가능한 설명으로 남는다. [조건별 분석 결과](../../out/run-001/analysis/summary.json)

| 비교 항목 | run-001 교차검증 | 팀원 run-002 |
|---|---:|---:|
| Scale 1의 평균 고양이 확률 변화 | +44.8%p | +46.4%p |
| Scale 1 ROAD 점수, Grad-CAM / IG / Saliency | 0.9979 / 0.9947 / 0.9983 | 0.9947 / 0.9970 / 0.9993 |
| 초록색 placebo의 평균 고양이 확률 변화 | −10.2%p | −10.2%p |
| 공식 판정 | 4행 | 4행 |

두 실행에서 **마젠타 번짐에 따른 고양이 확률 증가, 세 기법의 점수가 1 근처로 모이는 현상, 초록색 placebo의 음의 반응**이 반복됐다. 표는 각 실행이 사전 등록한 구간에서 얻은 집계를 나란히 놓은 기술적 비교다. 구간을 맞춘 수치 비교에는 두 실행이 공유하는 k=3~17%를 사용할 수 있다. 이번 결론의 범위는 고양이 클래스, 이 워터마크와 모델 설정이다. [run-002 분석 요약](https://github.com/devkade/khu-xai-AI3008-road-leak/blob/cf88d843d2166ed4949fc70f0abda8fb690159d6/out/run-002/analysis/summary.json) · [run-002 최종 판정](https://github.com/devkade/khu-xai-AI3008-road-leak/blob/cf88d843d2166ed4949fc70f0abda8fb690159d6/out/run-002/analysis/verdict.json)

## 5. 실행 기록

- 잠금 커밋은 `594d5e2a1ed7`이다. Step 6에서 원격 `runs/run-001/delta-lock`을 검증했다. [잠금 커밋](https://github.com/devkade/khu-xai-AI3008-road-leak/commit/594d5e2a1ed78d31fea82e98811096abb2c5bccb)
- Step 7은 Moana의 RTX A2000에서 잠긴 모델 15개를 평가해 점수 파일 **468개**, 결과 **18,252,000행**을 저장했다. Step 8은 요약 구간의 **9,360,000행**을 집계했다. [Step 7 점수 파일 목록](../../out/run-001/scores/actual/manifest.json) · [Step 8 분석 요약](../../out/run-001/analysis/summary.json)
- Step 7의 무작위 100건 검사에서 scale 1 채움과 Quantus 구현의 최대 차이는 **1.44×10⁻¹⁵**였다. 판정에 사용한 허용 오차는 **10⁻⁹**였다. [검사 결과 및 판정](../../out/run-001/analysis/verdict.json)
