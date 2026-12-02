# ROAD imputation leakage

ROAD 평가가 지운 픽셀의 정보를 정말 없애는지, 그리고 그것이 attribution method의 method order를 바꾸는지를 재는 실험의 용어집입니다. **이 파일이 이름의 원장입니다.** 문서, 이슈, 코드는 여기에 적힌 이름을 씁니다. 새 이름은 여기에 먼저 추가합니다.

## Language

### 이미지와 칸

**image pair**:
한 장의 clean image와 그 shortcut image, 정답 class, id를 묶은 것. 점수 행 하나가 image pair 하나에 대응합니다.
_Avoid_: photo, sample (이 실험에서)

**shortcut**:
모델이 정답 대신 쓰도록 사진에 심는 표시나 변형. 주 조건(pc=100%)은 단색 watermark 하나이고, 다른 shortcut은 확장에서 다룹니다.
_Avoid_: 표시, 패치

**Pixel Lens shortcut**:
class마다 고정된 작은 convolution 필터로 사진의 한 칸을 변형하는 shortcut (Pixel Lens, doi:10.1049/aie2.70003). 단색 watermark와 다른 종류의 shortcut이라 확장(`docs/experiment.md` 3.4절)에서만 씁니다. 구현은 `roadleak.extensions.PixelLensShortcut`입니다.
_Avoid_: pixel lens 패치, 렌즈 무늬

**watermark**:
우리가 사진에 심은 표시. 알파 블렌딩으로 넣고 위치가 고정되어 있습니다. 모델이 정답 대신 쓰도록 학습시키는 shortcut입니다.
_Avoid_: patch, 무늬 영역, 무늬

**clean image**:
shortcut을 넣지 않은 원본 사진.
_Avoid_: 원본 x, 깨끗한 사진

**shortcut image**:
clean image에 shortcut을 넣은 사진. 모델이 실제로 보는 입력입니다. 주 조건에서는 shortcut이 단색 watermark 하나이므로 watermark를 넣은 사진과 같습니다.
_Avoid_: watermarked image (구 이름), 무늬 사진, x′

**erased region**:
ROAD가 지우는 칸의 집합. ranking의 앞쪽 k%이고 method와 k에 따라 달라집니다. watermark와는 다른 개념입니다.
_Avoid_: mask, 지울 자리

**kept region**:
erased region 밖에서 지워지지 않고 남은 칸. 두 채움 모두 이 칸은 shortcut image 그대로입니다.
_Avoid_: 남긴 칸, 남은 픽셀

**attribution map**:
모델과 attribution method가 칸마다 준 중요도 배열. ranking의 원천입니다.
_Avoid_: 히트맵, saliency map

**ranking**:
attribution map을 중요한 칸부터 나열한 순서. method들 사이의 순서가 아닙니다(그것은 method order).
_Avoid_: 칸 순서

### 채움

**NLI**:
noisy linear imputation. 지운 칸을 8개 이웃의 가중 평균으로 채우고 noise를 더하는 ROAD의 채움 방식입니다.
_Avoid_: 선형 채움

**actual imputation**:
shortcut image의 kept region을 읽어서 erased region을 채운 채움. leaked part가 scale만큼 들어 있고, scale 1이 기존 ROAD가 하는 채움입니다. scale 0.5도 이 계열입니다.
_Avoid_: baseline imputation, 보통 채움, z′

**stored noise**:
NLI가 더하는 noise 중 seed로 뽑아 저장한 값. counterfactual imputation과 actual imputation이 같은 값을 씁니다.
_Avoid_: ε (코드 이름으로)

**counterfactual imputation**:
shortcut이 없었다면의 채움. clean image의 kept region을 읽어서 erased region을 채우고, kept region은 shortcut image 그대로 둡니다.
_Avoid_: leak-free imputation, 깨끗한 채움, z

**leaked part**:
actual imputation과 counterfactual imputation의 차이. 남은 watermark가 erased region으로 번진 양입니다.
_Avoid_: L(δ), 누출량

**leaked part scale**:
leaked part를 counterfactual imputation에 더할 때 곱하는 배수. 0이면 counterfactual imputation이고 1이면 actual imputation입니다. 줄여서 **scale**이라고 부릅니다.
_Avoid_: λ, 배율

**placebo leaked part**:
다른 색 watermark에서 같은 erased region과 같은 NLI로 만든, leaked part와 같은 모양의 성분. 크기는 leaked part와 맞춥니다. 모델이 학습한 shortcut 정보만 없습니다.
_Avoid_: 위약, 가짜 leaked part

**placebo kind**:
placebo leaked part를 만드는 패치의 종류. 확장 run에서 orth(단색 패치, 곧 초록이나 체커보드에서는 파랑의 leaked part에서 실제 leaked part 방향을 빼서 픽셀 공간에서 직교시킨 것), gray(shortcut 색의 밝기만 남긴 회색), mean(사진의 평균 색), green(초록)을 둡니다. delta-lock이 목록을 잠그고 첫째가 판정용입니다([docs/extension-runs.md](docs/extension-runs.md)).
_Avoid_: placebo 색

**되돌아온 몫 (restored share)**:
지운 watermark 칸에서 leaked part가 원래 watermark 신호를 얼마나 되돌려 놓는지의 비율. leaked part를 그 칸들의 watermark 신호(δ) 방향으로 투영한 길이를 δ의 길이로 나눈 값입니다. 1이면 지운 watermark가 전부 돌아온 것입니다. (main의 정의와 같음, #79)
_Avoid_: 복원율

**여유 (room)**:
counterfactual imputation에서 고양이 확률이 올라갈 수 있는 여지. 1에서 counterfactual P(cat)을 뺀 값입니다([docs/generalization-prereg.md](docs/generalization-prereg.md)).

**여유 대비 response (response over room)**:
response를 여유로 나눈 값. 여유가 작아서 response가 작게 나오는 효과를 뺍니다(#79 5절, docs/generalization-prereg.md).

**proj**:
지운 shortcut 칸에서 leaked part가 원래 shortcut 성분과 같은 방향으로 되살아난 비율. 1이면 원래 값이 그대로 돌아온 것이고 0이면 같은 방향 성분이 없습니다. NLI가 선형이라 α와 무관합니다.
_Avoid_: 복원율(정의 없이)

### 누출의 두 종류

**shape leakage**:
erased region의 모양 자체가 class를 알려 주는 것. 픽셀 값을 못 봐도 모양만으로 맞힐 수 있습니다. ROAD 논문이 다룬 누출입니다.
_Avoid_: mask leakage, 모양 누출

**residual information via imputation**:
지워졌어야 할 정보가 채움을 통해 값으로 남는 것. 우리가 재려는 현상입니다. 줄여서 **residual**이라고 부릅니다.
_Avoid_: imputation leakage, 채움 누출, 누출 (단독)

### 측정

**coverage**:
erased region이 watermark를 덮은 비율. 모델 없이 ranking과 watermark 위치만으로 계산합니다.
_Avoid_: 덮임률

**watermark shape**:
watermark 칸만 지우는 ranking(#69). watermark의 모든 칸을 다른 칸보다 먼저 지우므로, 지운 개수가 watermark 칸 수(144) 이하인 k(1~14%)에서는 watermark 밖을 지우지 않고, 같은 k에서 모든 watermark shape이 같은 수의 칸을 지웁니다. 다른 것은 watermark 안에서 지우는 순서뿐입니다. 이름은 `wm_`으로 시작합니다. 위 줄부터(`wm_rows`), 테두리부터(`wm_border_first`), 안쪽부터(`wm_interior_first`), 격자(`wm_lattice`), 무작위(`wm_random`), 그리고 method의 attribution map이 매긴 watermark 칸 순서를 그대로 쓰는 `wm_<method>` 네 개입니다.
_Avoid_: 모양 ranking, 지우는 패턴

**테두리 (watermark border)**:
watermark 칸 중 watermark가 아닌 사진 칸과 상하좌우로 맞닿은 칸. 오른쪽 아래 12×12 watermark에서는 맨 윗줄과 맨 왼쪽 열, 23칸입니다. 나머지 121칸이 안쪽입니다.
_Avoid_: 가장자리, edge

**watermark 안 ROAD 점수**:
watermark shape의 ROAD 점수. summary range 대신 watermark shape을 채점하는 k(1~14%) 전체에서 정답 여부를 평균합니다. 주 실험의 ROAD 점수와 k 범위가 달라 서로 비교하지 않습니다.
_Avoid_: 안쪽 점수

**되돌아온 몫 (restored share)**:
지운 watermark 칸에서 leaked part가 원래 watermark 신호를 얼마나 되돌려 놓는지의 비율. leaked part를 그 칸들의 watermark 신호(δ) 방향으로 투영한 길이를 δ의 길이로 나눈 값입니다. 1이면 지운 watermark가 전부 돌아온 것입니다.
_Avoid_: 복원율

**exposure**:
leaked part가 noise보다 큰 k의 상태. 그런 k를 "exposure인 k"라고 부릅니다. leaked part는 watermark가 하나라도 남아 있고 erased region이 그 값을 받는 칸에 닿아야 0이 아닙니다. watermark를 전부 지우면 0이고, watermark를 하나도 안 지우고 바로 옆 칸만 지워도 0이 아닙니다. 그래서 "watermark가 일부 지워졌다"는 조건은 두지 않고 leaked part의 크기로만 정의합니다.
_Avoid_: 노출

**response**:
leaked part가 입력에 들어갔을 때 모델의 정답 class 확률이 달라지는 것. 정답 여부(정답률)의 변화는 이 확률 변화에서 따라 나오는 값입니다.
_Avoid_: 반응, 정답률 변화

**differential**:
response의 크기가 method마다 다른 것. 필수 판정에는 쓰지 않고 보조 분석으로만 냅니다.
_Avoid_: 차등, 차이 효과

**ROAD 점수**:
attribution method의 충실도 점수. erased region을 k마다 채워 모델이 정답을 맞히는 비율을 재고 summary range에서 평균한 값입니다. 낮을수록 충실합니다.
_Avoid_: ROAD score (한국어 문장 안에서)

**road row**:
image pair 한 장, k 하나, 채움 하나에 대해 저장하는 정답 class 확률과 정답 여부. 채움 배열은 저장하지 않습니다.
_Avoid_: 점수 행, score row

**method order**:
점수로 정한 attribution method들의 순서. ROAD 점수로 정한 것과 coverage로 정한 것(reference order)이 있습니다.
_Avoid_: 순위 (method에 대해), method ranking

**reference order**:
모델 바깥에서 얻은 method order. watermark를 일찍 짚은 method일수록 앞이고, coverage 곡선의 평균으로 계산합니다.
_Avoid_: 정답 순서, ground truth ranking

**order margin**:
같은 method 쌍에서 actual imputation의 점수 차이에 counterfactual imputation의 순서 방향 부호를 맞춘 값. 0보다 작으면 두 method의 순서가 뒤집힌 것입니다. counterfactual imputation에서 점수 차이의 95% 구간이 0을 포함하는 쌍은 순서가 불확실하다고 보고 반전 판정에서 뺍니다.
_Avoid_: 순위 여유

**order-certain pair**:
counterfactual imputation에서 점수 차이의 95% 구간이 0을 포함하지 않는 method 쌍. 반전 판정의 대상이고 `pairs.json`에 목록이 있습니다.
_Avoid_: 확실한 쌍, certain pair

**summary range**:
ROAD 점수를 평균할 k의 범위. exposure인 k 중 counterfactual imputation의 정답 class 확률이 0.1과 0.9 사이인 k가 절반 이상의 method에서 나오는 k이고, Step 3의 파일럿에서 정해 `prereg-v2`에서 잠급니다.
_Avoid_: 요약 구간, W*

**gate**:
모델이 watermark를 정답의 단서로 쓰는지 재는 비율. 주 조건 모델은 대상 class 사진에서 watermark를 제거(shortcut image → clean image)했을 때 예측이 바뀌는 비율이고, negative control model은 대상 class가 아닌 사진에서 watermark 때문에 예측이 대상 class로 바뀌는 비율입니다(experiment.md 5절).
_Avoid_: 무늬 의존 검사

**equivalence bound (Δ)**:
학습 seed를 바꿔도 점수가 흔들리는 정도. "같다"의 기준입니다.
_Avoid_: 허용 폭

**noise floor**:
noise seed만 바꿔도 method order가 흔들리는 정도.
_Avoid_: 난수 바닥

### 실험 절차

**눈가림**:
actual imputation의 점수를 `delta-lock` 전에는 만들지도 보지도 않는 규칙. 결과를 본 뒤에 설정을 맞추지 못하게 합니다.
_Avoid_: 블라인드, blinding

**delta-lock**:
판정에 쓰는 값(summary range, equivalence bound 등)을 actual imputation 점수를 보기 전에 잠그는 시점. 그때 붙이는 git 태그의 이름이기도 합니다.
_Avoid_: 잠금 태그

**delta-lock clearance**:
`delta-lock` 태그, blob, 작업 트리 검사를 통과했다는 증표. actual imputation을 만들거나 actual 점수 폴더를 여는 데 필요합니다.
_Avoid_: 통행증, 통과 토큰

**run**:
한 번의 실행 결과를 모은 폴더 `out/run-NNN/`. 커밋된 run은 고치지 않고 새 run으로 다시 냅니다.
_Avoid_: 실행 폴더

**pilot model**:
watermark 크기, α, summary range를 정하려고 본 학습 전에 학습하는 모델. 본 분석에서 뺍니다. 문서에서는 "파일럿"이라고 줄여 씁니다.
_Avoid_: 연습 모델, 버림 모델

**주 조건**:
결론이 한정되는 조건. watermark와 정답의 상관이 100%(pc=100%)이고 gate를 통과한 모델로 하는 실험입니다.
_Avoid_: 기본 조건, main condition

**verdict**:
4절 판정표로 내는 판정 0~5. 판정 불가도 하나의 verdict입니다.
_Avoid_: 결론

### 대조

**negative control model**:
watermark를 학습 사진에 넣지 않고(pc=0%) 주 조건 모델과 같은 구조, 학습법, 증강으로 학습한 모델. 평가에서는 주 조건 모델과 같은 shortcut image와 같은 지운 칸을 씁니다. watermark와 무관하게 효과가 나오는지 확인합니다.
_Avoid_: 음성 대조군, 대조 모델

**random ranking**:
모든 칸에 무작위 중요도를 준 ranking. method가 아니라 대조군이고, coverage가 대략 k%입니다.
_Avoid_: 랜덤 지도, random method

**shortcut-first ranking**:
shortcut이 있는 칸을 가장 먼저 지우는 ranking. 주 조건에서는 watermark 칸입니다. attribution method가 아니라 모델과 무관한 평가용 ranking입니다.
_Avoid_: watermark 우선 ranking

**shortcut-neighbor-first ranking**:
shortcut 바로 바깥 칸을 가장 먼저 지우는 ranking. watermark를 지우지 않고 옆만 지운 경우의 exposure를 재는 데 씁니다.

**shortcut descriptor**:
shortcut image를 만든 설정. 크기, 섞는 세기(alpha), 색, 위치입니다. 출처 검사와 점수 셀 키가 이 값을 기록합니다.
_Avoid_: 마커 스펙, watermark 설정값

**dataset record**:
데이터셋이 준 clean image 한 장과 그 label. 로더의 입력 한 줄입니다.
_Avoid_: 원본 샘플

**dataset manifest**:
id마다 clean image의 sha256을 적은 파일. shortcut image가 clean image인 척하지 못하게 하는 기준이고, `prereg-v1` 태그가 이 파일의 sha256을 함께 기록합니다.
_Avoid_: 데이터 목록, 해시 표

**cell**:
(모델, noise seed, ranking, imputation) 하나. 점수를 저장하고 이어 하기를 판단하는 단위입니다.
_Avoid_: 점수 칸

**cell key**:
cell의 입력 전부를 덮는 sha256. 같은 키의 shard가 있으면 건너뛰고, 다르면 새 run을 요구합니다.
_Avoid_: 다이제스트

**shard**:
cell 하나의 점수 행을 담은 parquet 파일. git이 무시하는 큰 산출물입니다.
_Avoid_: 결과 조각

**shard manifest**:
shard마다 sha256을 적은 파일. git이 보지 못하는 산출물의 무결성 기준입니다.
_Avoid_: 체크섬 파일

**locked path**:
`lock.json`이 git 해시를 적는 코드 경로. 잠금 뒤에 바뀌면 검사가 실패합니다.
_Avoid_: 잠금 대상 파일

**leaked imputation**:
leaked part scale이 0이 아닌 imputation 전부. actual imputation과 placebo imputation의 상위 개념입니다.
_Avoid_: 누출 채움

**code salt**:
점수 루프나 풀이의 뜻이 바뀔 때 사람이 올리는 문자열. cell key에 코드가 들어가지 않는다는 사실을 드러냅니다.
_Avoid_: 버전 문자열
