# 2색 layer3 CAM 결과 (B3)

**(확인됨)** 공식 판정은 **5행: 앞의 0–4행 어느 조건도 성립하지 않음**이다. 공식 이유는 `no row of the table matched; report which interval blocked it`이다. 이 판정은 효과가 없음을 입증하는 판정이 아니다.

## 조건과 값의 뜻

기존 2색 조건의 main 모델 4개와 음성 대조군(negative control model) 4개가 모두 gate를 통과해 모두 썼다. 새 본 학습은 하지 않았다. CIFAR-10 32×32 사진에 12×12 watermark를 쓰며 α는 섞는 세기 0.3, pc는 watermark와 class의 상관 비율 100%, noise 크기 σ는 0.01이다. 공통 test image pair 1,000개와 noise seed 2·3을 썼다. GC와 Guided GC는 layer3, 블록 random도 layer3 해상도다. IG와 random은 등록한 기준이다.

Counterfactual imputation(CF)은 지운 칸을 원본 사진에서 구한 값으로 채운 입력이다. Actual imputation은 shortcut 사진에서 구한다. 남긴 칸과 저장한 noise는 같다. Response는 actual의 정답 class 평균 확률에서 CF 평균 확률을 뺀 값이다. 아래 %p는 이 확률 차이를 100배해 표시한 단위다. ROAD 점수는 확률이 아니라 정답 여부를 평균하며 낮을수록 충실하다.

원래 신호는 watermark를 넣은 사진과 원본 사진의 RGB 차이다. R은 지운 원래 신호 방향으로 되돌아온 몫(restored share)의 등록 집계점이다. 부분 지움이며 지운 신호 크기가 0이 아닌 사례만 평균한다. CF 평균 확률은 고정 구간과 두 측정 seed의 모든 사례를 평균한다. 두 집계 범위가 다르며 R에는 신뢰구간이 없다. Random은 CF와 actual을 모두 측정한 대조 ranking이며 R이나 고정 예측은 등록되지 않았다.

## 공식 판정과 기록된 response

고정 구간은 k 4–6%의 모든 정수와 23–30%의 모든 정수의 11개 지점이다. 공식 exposure 지점은 방법마다 다르며 방법별 목록은 official summary에 있다. 다음은 native 원문의 response와 95% 구간을 %p로 표시한 값이다. 모델과 사진을 각각 재표집하는 crossed bootstrap 5,000회와 seed 0을 썼다.

| 방법 | 등록 R | 기록된 response (%p) | native 95% CI (%p) |
|---|---:|---:|---:|
| IG | 0.079139 | −6.897 | [−8.497, −5.473] |
| Grad-CAM (layer3) | 0.197479 | −0.350 | [−2.583, +1.718] |
| Guided Grad-CAM | 0.090664 | −2.235 | [−3.779, −0.716] |
| 블록 random (layer3) | 0.172351 | −0.088 | [−0.302, +0.133] |

Holm 보정 뒤 양의 response로 남은 방법은 0/4개다.
불확실한 CF ROAD 쌍은 0개이고, 공식 반전 쌍은 0개이며 순서가 확실한 쌍은 6개다.

Step 8의 원인 귀속 조건 세 가지 중 단조 조건과 negative control 평탄 조건은 실패했고, placebo 평탄 조건은 실패했다.
Placebo 실패는 2개 주 방법에서 나타났다. Placebo response의 90% 구간은 IG [−0.030936, −0.006851], GC layer3 [−0.014394, 0.038173], Guided GC [−0.014046, 0.005712], 블록 random layer3 [−0.000141, 0.007532]이다. 2개 방법이 ±0.03 동등 범위 밖이다. 이 조건 실패를 공식 판정의 다른 조건과 바꾸지 않는다.

## 결과 전에 고정한 예측의 보조 대조

아래 수치는 고정 예측과 관측값의 보조 대조다. 예측 크기의 오차는 response를 CF 평균 확률에서 1까지 남은 폭으로 나눈 값의 예측 오차다. %p가 아니다. 평균 절대 오차는 **0.187445**로 등록 기준 0.10을 넘었다. 확률 순서 Spearman은 **1.000000**이다. 예측한 확률 점순서 반전 쌍과 관측한 쌍은 각각 0개, 0개다. 보조 대조에서 충족한 기준은 확률 순서, 반전 쌍이고, 충족하지 못한 기준은 크기이다. 그럼에도 공식 판정을 바꾸지 않는다. 기울기 1.013, 절편 0.019, 최소 Spearman 0.8을 다시 맞추지 않았다.

| 방법 | 예측 response (%p) | 관측 response (%p) | 예측 actual P | 관측 actual P |
|---|---:|---:|---:|---:|
| IG | +6.998 | −6.897 | 0.364351 | 0.225407 |
| Grad-CAM (layer3) | +18.538 | −0.095 | 0.339085 | 0.152753 |
| Guided Grad-CAM | +10.093 | −1.829 | 0.190354 | 0.071133 |
| 블록 random (layer3) | +2.089 | −0.088 | 0.912971 | 0.891196 |

보조 GC–IG 순서 비교에서 CF 차이는 −0.131898 [−0.177864, −0.089266], actual 차이는 −0.065273 [−0.099081, −0.032624]이다. 보조 순서 유지 판정이다. 확률 순서의 일치를 공식 ROAD 반전 판정으로 바꾸지 않는다.

이 실행은 A1 2색 모델과 사진을 재사용하고 CAM 층을 layer3로 바꿨다. 공통 구간이 k 4–6과 23–30의 11개로 다르므로 A1과 R이나 CF 평균이 같다고 전제하지 않는다. 같은 모델·사진을 공유하는 비교를 독립 외부 검증으로 세지 않는다. 결론 범위는 등록한 α 0.3·pc 100% 조건이다.

## 원문·그림·검증 범위

[공식 Step 8 그림 원본](figures/official-leaked-part-scales.png) · [공통 구간 보조 그림](figures/joint-report.png) · [보조 PDF](figures/joint-report.pdf) · [HTML 결과](results.html)

공식 그림 아래쪽의 긴 method order 표시는 겹친다. 원본 바이트는 보존했고, 판정과 방법별 값은 이 문서의 표 및 원문 JSON을 함께 읽는다. 공식 그림의 noise 기준 leaked part 크기와 R의 투영 비율은 다른 값이다.

[측정 원문](tables/report.json) · [공식 summary](tables/official-summary.json) · [공식 verdict](tables/official-verdict.json) · [등록 설정](tables/registered-settings.json) · [수치 표](tables/metrics.csv) · [예측 대조](tables/predictions.csv) · [보조 ROAD 마진](tables/order.csv) · [출처](tables/source-provenance.json) · [고정 예측 원문](tables/frozen-prediction.json)

Raw actual 192개 파일은 세 채움에서 39개 k를 측정한 **7,488,000행**이다. Step 8의 **2,816,000행**은 CF를 포함한 네 채움에서 고정한 11개 k만 모은 행이다. 두 수는 다른 집계 범위다. 직접 채움 검사는 무작위 100행에서 최대 차이 6.6613381477509392e-16으로 허용 1e-09 안에 들었다. 이를 모든 점수 행의 직접 비교 검사로 읽지 않는다.

원본 최종 커밋은 `c984083917c2a3e57d767bacaa946c43dbcf9e92`, delta-lock은 `a8382a307b2ef7682ee76f4ff756e2881565627f`이다. CF 84개와 actual 192개 manifest, 입력 신원과 본 측정 격자는 기존 guarded producer로 검증했다. 공식 JSON·PNG 사본의 바이트는 source와 같다. 새 모델 호출이나 NLI 계산 없이 저장된 점수의 보조 통계만 계산했다.

## 저장 점수로 재생성

세 등록 태그와 완료 커밋이 있는 등록 저장소, CF 84개와 actual 192개 shard, manifest와 저장 map metadata가 필요하다. 큰 배열은 Git에 없으므로 원래 run의 사본을 별도로 가져온다. Moana에서는 계산 노드 할당에서 실행한다. 아래 명령은 학습·NLI 점수 계산이나 공식 Step 8·9를 다시 실행하지 않는다.

```sh
report_ssh_dir=$(mktemp -d /tmp/checker-cam-ssh.XXXXXX)
GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPersist=600 -o ControlPath=$report_ssh_dir/control" \
uv run python scripts/checker_cam_report.py \
  --run 'B3 K2 layer3' "$(realpath ../cc-k2-b3-layer3-registration)" "$(realpath ../cc-k2-b3-layer3/out/cc-k2-b3-layer3)" \
  --output reports/checker-cam-report/actual/cc-k2-b3-layer3
ssh -o ControlPath="$report_ssh_dir/control" -O exit moana
rmdir "$report_ssh_dir"
```

## 원본과 재현

원래 실행 branch는 `run/cc-k2-b3-layer3`이고 완성 원문 커밋은 `c984083917c2a3e57d767bacaa946c43dbcf9e92`입니다. Slurm job은 229178입니다. Step 7 self-check는 100개 직접 채움 비교이며 최대 차이 6.661338147750939e-16, 허용 오차 1e-09입니다. 이는 전체 raw 행의 직접 비교가 아닙니다.

| 등록 지점 | 태그 | 커밋 |
|---|---|---|
| 첫 등록 | `runs/cc-k2-b3-layer3/prereg-v1` | `430eaeec1f5d97186561cd19f1587364e3cc9ebb` |
| 파일럿 뒤 등록 | `runs/cc-k2-b3-layer3/prereg-v2` | `6137e28901c9d457a5796e934b704740373cc36f` |
| actual 공개 전 잠금 | `runs/cc-k2-b3-layer3/delta-lock` | `a8382a307b2ef7682ee76f4ff756e2881565627f` |

리포지토리 루트에서 replay로 보존 해시, 고정 예측 비교, CSV와 보조 그림을 검사·재생성할 수 있습니다. 모델 추론, NLI, bootstrap, 공식 판정 재계산은 하지 않습니다.

```sh
uv run python reports/cc-k2-b3-layer3/scripts/replay.py --output /tmp/cc-k2-b3-layer3-replay
```

서로 다른 제공자의 독립 검토는 완료되지 않았습니다. 공통 자료의 [고정 예측 입력 검증](tables/forecast-input-verification.json)은 actual 열람 전 기록입니다. 이 실행의 공식 일반화 판정은 0행 제외 규칙을 따르며, 보조 크기·순서 비교는 공식 판정을 바꾸지 않습니다.
