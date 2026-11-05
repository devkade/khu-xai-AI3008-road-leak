# Requirements trace: docs/experiment.md

Source: docs/experiment.md (all sections), GLOSSARY.md and AGENTS.md "실험 불변식" for cross-check. 용어집 정의는 experiment.md와 같은 규칙을 반복하므로 별도 행은 만들지 않았고, 불일치는 아래 Ambiguous에 적는다.

| ID | Section/Step | Requirement | Kind | Enforceable by code? |
|---|---|---|---|---|
| R001 | 머리말 | prereg-v1 태그가 붙기 전에는 Step 3(파일럿 학습)과 Step 4(본 학습)를 시작하지 않는다 | INVARIANT | YES |
| R002 | 머리말 | 5절의 값은 출처/제안/미정 중 하나로 상태를 표시한다 | PROCESS | HUMAN |
| R003 | 머리말 | 3.3절 설명 표의 근거는 (확인됨)/(해석)/(제안)으로 표시한다 | PROCESS | HUMAN |
| R004 | 머리말 | 실행 기준은 docs/experiment.md이고 이름의 기준은 GLOSSARY.md다 | PROCESS | HUMAN |
| R005 | 1절 | leaked part는 L_M(δ)이며 z_act = z_cf + L_M(δ)가 성립해야 한다 (분해 항등식) | COMPUTE | TEST |
| R006 | 1절 | z_cf: erased region은 L_M(x)+σε, kept region은 x′(watermarked image)로 만든다 | COMPUTE | YES |
| R007 | 1절 | z_act: erased region은 L_M(x′)+σε, kept region은 x′로 만든다 | COMPUTE | YES |
| R008 | 1절 | actual imputation은 Quantus NLI를 x′에 같은 noise로 적용한 것과 같아야 한다 (tests/test_env.py가 확인) | COMPUTE | TEST |
| R009 | 1절 | leaked part scale s는 z_cf + s·L_M(δ)로 적용한다. s=0은 counterfactual, s=1은 actual | COMPUTE | YES |
| R010 | 1절 | L_M은 noise 없는 NLI 풀이(선형)다 | COMPUTE | YES |
| R011 | 1절 | 기호(x, x′, α, p, δ, M, L_M, ε, σ)는 1절과 2절에서만 쓴다 | PROCESS | HUMAN |
| R012 | 2절 | NLI 함수는 Quantus 0.6.0의 noisy_linear_imputation을 쓴다 | INVARIANT | YES |
| R013 | 2절 | noisy_linear_imputation은 noise=0으로 호출해 풀이만 얻는다 | INVARIANT | YES |
| R014 | 2절 | ε는 우리 seed로 뽑아 저장한다 (Quantus의 전역 np.random을 쓰지 않는다) | INVARIANT | YES |
| R015 | 2절 | 우리 ε 방식은 Quantus에 같은 seed를 준 결과와 1e-12 안에서 같아야 한다 | GATE | TEST |
| R016 | 2절 | 채움은 float64로 계산하고 저장한다 | INVARIANT | YES |
| R017 | 2절 | 모델에 넣을 때만 float32로 바꾼다 | INVARIANT | YES |
| R018 | 2절 | 항등식 기준 1e-9는 float64에서만 쓴다 | COMPUTE | TEST |
| R019 | 2절 | quantus.ROAD 클래스는 쓰지 않는다 (RGB IndexError, 첫 배치만 평균) | INVARIANT | YES |
| R020 | 2절 | "Quantus ROAD로 낸 숫자"를 인용하지 않는다 | INVARIANT | HUMAN |
| R021 | 2절 | ROAD 루프는 직접 구현한다 (perturb_func에 counterfactual imputation을 끼울 수 없음) | INVARIANT | YES |
| R022 | 2절 | 지운 개수는 int(1024·k/100)(내림)이다 | COMPUTE | YES |
| R023 | 2절 | 같은 순위 동점은 사진마다 고정 seed로 처리한다 (argsort(-a) 그대로 쓰지 않는다) | COMPUTE | YES |
| R024 | 2절 | Quantus 동작 고정 테스트(tests/test_env.py)를 유지한다 | PROCESS | TEST |
| R025 | 2절 | test_quantus_defect_*가 실패하면 2절과 해당 테스트를 함께 고친다 | PROCESS | HUMAN |
| R026 | 2절 | 설명 method는 직접 구현하지 않고 Captum을 쓴다 (quantus[captum]) | INVARIANT | YES |
| R027 | 2절 | attribution map shape은 torchvision resnet18로 tests/test_env.py가 확인한다 | GATE | TEST |
| R028 | 2절 | IG는 Captum IntegratedGradients를 쓰고 baselines와 step 수는 5절 값을 따른다 | COMPUTE | YES |
| R029 | 2절 | Guided Backprop은 재사용 ReLU 모듈 모델에서 hook 정확성 테스트를 통과해야 한다 | GATE | TEST |
| R030 | 2절 | Saliency의 절댓값 처리는 Captum 인자와 채널 합 규칙 중 한 곳에서만 한다 | COMPUTE | YES |
| R031 | 2절 | Grad-CAM은 LayerGradCam + LayerAttribution.interpolate를 쓴다 | COMPUTE | YES |
| R032 | 2절 | Grad-CAM layer는 layer4다 (CIFAR 변형이면 4×4 map) | COMPUTE | TEST |
| R033 | 2절 | random ranking은 seed 고정 균등 난수로 직접 만든다 (대조군) | COMPUTE | YES |
| R034 | 2절 | attribution map 정확성(올바른 값인지)은 아직 미확인이며 확인해야 한다 | GATE | UNCLEAR: 어떤 기준으로 정확하다고 볼지 문서에 없음(6절 Guided Backprop 정확성 테스트 언급만) |
| R035 | 3절 도입 | 모델 입력은 단계마다 허용된 것만 쓴다 | INVARIANT | YES |
| R036 | 3절 도입 | 어느 단계에서 멈춰도 보고할 결과가 있어야 한다 | PROCESS | UNCLEAR: '보고할 결과'의 최소 형태가 정의되지 않음 |
| R037 | 3절 도입 | WP는 한 사람이 끝까지 책임지고 배정은 팀이 확인한다 | PROCESS | HUMAN |
| R038 | 3절 도입 | 출력은 모두 out/run-001/에 쓴다 (재실행은 run-002) | ARTIFACT | YES |
| R039 | 3절 도입 | 파일 이름은 단계 번호가 아니라 내용으로 붙인다 | ARTIFACT | TEST |
| R040 | 3절 도입 | 숫자는 5절(configs/prereg.yaml)에서 읽는다 | INVARIANT | YES |
| R041 | Step 0 | 학습 전에 정할 수 있는 값을 configs/prereg.yaml에 기록한다 | ARTIFACT | TEST |
| R042 | Step 0 | 코드 커밋 해시를 prereg.yaml에 적는다 | ARTIFACT | TEST |
| R043 | Step 0 | α처럼 파일럿이 정하는 값은 5절의 '정하는 곳'(Step 3)으로 적고 빈 칸으로 둔다 | ARTIFACT | TEST |
| R044 | Step 0 | Step 2와 Step 3의 재시도 규칙을 Step 0에서 적는다 | DECISION | HUMAN |
| R045 | Step 0 | 태그 prereg-v1을 붙인다 | PROCESS | HUMAN |
| R046 | Step 0 | 통과: 5절의 모든 칸에 값이 있거나 값을 정하는 규칙과 정하는 Step이 적혀 있다 | GATE | TEST |
| R047 | Step 0 | 실패 시: 빈 칸을 정하는 규칙을 먼저 쓴다 | PROCESS | HUMAN |
| R048 | Step 1 | 측정기 점검: 두 채움의 분해 항등식을 float64로 검사한다 | COMPUTE | YES |
| R049 | Step 1 | 측정기 점검: 지운 개수를 검사한다 | COMPUTE | YES |
| R050 | Step 1 | 측정기 점검: leaked part가 0일 때 두 채움이 비트 단위로 같은지 검사한다 | COMPUTE | YES |
| R051 | Step 1 | 측정기 점검: Quantus와 공식 구현(tleemann/road_evaluation)을 비교한다 | COMPUTE | YES |
| R052 | Step 1 | 산출: checks/identity.json, checks/impl-compare.json | ARTIFACT | YES |
| R053 | Step 1 | 통과: 항등식 오차 < 1e-9 (float64) | GATE | YES |
| R054 | Step 1 | 통과: 구현 차이 < 1e-6 | GATE | YES |
| R055 | Step 1 | 통과: 지운 개수 일치 | GATE | YES |
| R056 | Step 1 | 통과: leaked part 0에서 두 채움 완전 일치 | GATE | YES |
| R057 | Step 1 | 실패 시 Step 3 이후를 시작하지 않는다 | INVARIANT | YES |
| R058 | Step 1 | 실패 시 원인(seed, 채널, 인덱스, dtype)을 하나씩 분리한다 | PROCESS | HUMAN |
| R059 | Step 2 | 사전 확인 1은 모델 없이 한다 | INVARIANT | YES |
| R060 | Step 2 | 검증 사진 200장을 쓴다 | COMPUTE | YES |
| R061 | Step 2 | watermark 크기 후보 {8,12,16}에 대해 계산한다 | COMPUTE | YES |
| R062 | Step 2 | watermark가 일부만 지워지는 k의 수를 센다 | COMPUTE | YES |
| R063 | Step 2 | exposure인 k의 수를 센다 (leaked part가 noise보다 큰 k, watermark 바로 옆만 지운 경우도 포함) | COMPUTE | YES |
| R064 | Step 2 | leaked part의 크기를 계산한다 | COMPUTE | YES |
| R065 | Step 2 | 크기 규칙으로 watermark 크기를 정한다 | DECISION | UNCLEAR: '크기 규칙'은 5절에서 미정이며 exposure 기준(6절)도 미정 |
| R066 | Step 2 | watermark 칸을 가장 먼저 지우는 ranking, watermark 바로 옆 칸을 가장 먼저 지우는 ranking, random ranking을 비교한다 | COMPUTE | YES |
| R067 | Step 2 | 입력은 Step 0, 산출은 checks/exposure.json | ARTIFACT | YES |
| R068 | Step 2 | 통과: 선택한 크기에서 watermark 칸 먼저 지우는 ranking의 exposure인 k가 1% 눈금에서 10개 이상 | GATE | YES |
| R069 | Step 2 | 실패 시 보고 문구: '이 조건에서 leaked part는 noise보다 작다' | PROCESS | HUMAN |
| R070 | Step 2 | 실패 시 이 결과만으로 '측정할 수 없다'고 쓰지 않는다 | PROCESS | HUMAN |
| R071 | Step 2 | 실패 시 Step 3에서 번진 양을 먼저 확인한다 | PROCESS | HUMAN |
| R072 | Step 2 | 부족하면 16×16과 α 0.5로 1회 재시도한다 | PROCESS | UNCLEAR: 재시도 1회 제한을 코드가 셀지 사람이 셀지 정해져 있지 않음 |
| R073 | Step 2 | 그래도 실패하면 질문을 '측정 가능한 조건의 상한'으로 바꿀지 팀이 결정한다 | DECISION | HUMAN |
| R074 | Step 2 | Step 2가 쓰는 α가 무엇인지 문서에 없다 (6절 구멍) | DECISION | UNCLEAR: Step 2가 모델 없이 쓰는 α 값이 정의되지 않음 |
| R075 | Step 3 | 파일럿 3개(α 0.3, α 0.5, negative control model 1개)를 학습한다 | COMPUTE | YES |
| R076 | Step 3 | 검증 사진에서 5절의 α 규칙으로 α를 고른다 | DECISION | YES |
| R077 | Step 3 | 고른 파일럿으로 attribution map 4종과 random ranking을 만든다 | COMPUTE | YES |
| R078 | Step 3 | coverage를 잰다 | COMPUTE | YES |
| R079 | Step 3 | counterfactual imputation의 정답 class 확률을 noise seed 1로 k마다 잰다 | COMPUTE | YES |
| R080 | Step 3 | 확률 조건의 임계값(0.1과 0.9)을 확정한다 | DECISION | HUMAN |
| R081 | Step 3 | summary range의 k 목록을 정해 prereg-v2에 고정한다 | DECISION | YES |
| R082 | Step 3 | 본 모델 결과로 summary range를 다시 고르지 않는다 | INVARIANT | YES |
| R083 | Step 3 | IG 검사를 한다 | COMPUTE | YES |
| R084 | Step 3 | actual imputation은 모델에 넣지 않는다 | INVARIANT | YES |
| R085 | Step 3 | 산출: pilot/, configs/prereg.yaml 갱신, 태그 prereg-v2 | ARTIFACT | YES |
| R086 | Step 3 | 통과: α 규칙 충족 | GATE | YES |
| R087 | Step 3 | 통과: 고정한 summary range가 k 8개 이상 | GATE | YES |
| R088 | Step 3 | 통과: 순서가 확실한 쌍의 최소 개수 N 확정 | GATE | YES |
| R089 | Step 3 | 통과: attribution map 재생성 해시 일치 | GATE | YES |
| R090 | Step 3 | 통과: random ranking보다 점수가 낮은 method가 1개 이상 | GATE | YES |
| R091 | Step 3 | 실패 시 문구: 'summary range가 k 8개 미만이라 ROAD 요약에서 residual이 response로 이어질 길이 닫혀 있다' | PROCESS | HUMAN |
| R092 | Step 3 | 실패 시 크기를 16×16으로 바꿔 1회 재시도한다 | PROCESS | UNCLEAR: 재시도 1회 제한의 강제 주체 불명 |
| R093 | Step 3 | 순서가 확실한 쌍이 적으면 판정 2 이상은 나오기 어렵다고 적는다 | PROCESS | HUMAN |
| R094 | Step 3 | attribution map이나 ROAD 루프가 의심되면 코드를 점검한다 | PROCESS | HUMAN |
| R095 | Step 3 | 파일럿은 본 분석에서 빼고 허용 목록에 pilot_*로 이름을 올린다 | INVARIANT | YES |
| R096 | Step 4 | 주 조건 모델 12개와 negative control model 4개를 학습한다 | COMPUTE | YES |
| R097 | Step 4 | gate를 잰다 | COMPUTE | YES |
| R098 | Step 4 | 한 번에 한 프로세스로 학습한다 | COMPUTE | TEST |
| R099 | Step 4 | epoch마다 체크포인트를 저장한다 | ARTIFACT | TEST |
| R100 | Step 4 | 산출: models/, models/gate.json | ARTIFACT | YES |
| R101 | Step 4 | 통과: 주 조건 gate ≥ 0.8 통과 ≥ 8개 | GATE | YES |
| R102 | Step 4 | 통과: negative control model gate ≤ 0.1 통과 ≥ 3개 | GATE | YES |
| R103 | Step 4 | gate를 통과한 모델은 전부 쓴다 | INVARIANT | YES |
| R104 | Step 4 | 부족하면 설정을 바꿔 전체 재학습 1회(30 epoch)를 한다 | INVARIANT | YES |
| R105 | Step 4 | 일부 모델만 고르지 않는다 | INVARIANT | YES |
| R106 | Step 4 | 그래도 부족하면 '이 설정으로는 watermark에 의존하는 모델을 안정적으로 만들 수 없다'를 보고한다 | PROCESS | HUMAN |
| R107 | Step 5 | 통과한 모델마다 attribution map 4종과 random ranking을 만든다 | COMPUTE | YES |
| R108 | Step 5 | coverage를 계산한다 | COMPUTE | YES |
| R109 | Step 5 | exposure인 k를 계산한다 | COMPUTE | YES |
| R110 | Step 5 | reference order를 계산한다 | COMPUTE | YES |
| R111 | Step 5 | counterfactual imputation만 모델에 넣어 정답 class 확률과 정답 여부를 저장한다 | INVARIANT | YES |
| R112 | Step 5 | 채움은 저장하지 않고 필요할 때 다시 계산한다 (ε는 seed로 저장) | INVARIANT | YES |
| R113 | Step 5 | noise seed 1은 본 모델 보조 summary range 선정용, 2와 3은 response 측정용으로 쓴다 | COMPUTE | YES |
| R114 | Step 5 | 판정에 쓰는 summary range는 Step 3에서 고정한 것이다 | INVARIANT | YES |
| R115 | Step 5 | 본 모델 seed 1의 확률로, 고정 k 중 0.1~0.9 밖인 칸의 비율을 보고용으로 기록한다 | COMPUTE | YES |
| R116 | Step 5 | method 쌍마다 counterfactual imputation의 ROAD 점수 차이를 계산한다 | COMPUTE | YES |
| R117 | Step 5 | method 쌍마다 95% 구간(모델과 사진 bootstrap)을 낸다 | STAT | YES |
| R118 | Step 5 | 구간이 0을 포함하지 않는 쌍(순서가 확실한 쌍)의 목록을 만든다 | STAT | YES |
| R119 | Step 5 | 산출: maps/, scores/counterfactual/, pairs.json | ARTIFACT | YES |
| R120 | Step 5 | 통과: attribution map 재생성 해시 일치 | GATE | YES |
| R121 | Step 5 | 통과: 행 수 = 모델 × noise seed × ranking × k × 사진 | GATE | YES |
| R122 | Step 5 | 통과: 쌍 목록이 scores/counterfactual/에서 다시 계산됨 (재현) | GATE | YES |
| R123 | Step 5 | 실패 시 빠진 단위를 다시 계산한다 | PROCESS | HUMAN |
| R124 | Step 5 | 결측을 평균에서 빼지 않는다 | INVARIANT | YES |
| R125 | Step 5 | 고정한 summary range를 본 모델에 맞춰 바꾸지 않는다 | INVARIANT | YES |
| R126 | Step 5 | Step 5의 보조 summary range(seed 1로 본 모델에서 재선정)는 판정 없이 보조 분석으로 낸다 | COMPUTE | YES |
| R127 | Step 5 | Step 5의 대상은 대상 class의 test 1000장 전부다 | COMPUTE | YES |
| R128 | Step 6 | summary range는 prereg-v2 값의 해시만 lock.json에 적는다 | ARTIFACT | YES |
| R129 | Step 6 | equivalence bound를 lock.json에 잠근다 | ARTIFACT | YES |
| R130 | Step 6 | 통과 모델 목록을 lock.json에 잠근다 | ARTIFACT | YES |
| R131 | Step 6 | 순서가 확실한 쌍 목록(pairs.json의 해시)을 잠근다 | ARTIFACT | YES |
| R132 | Step 6 | leaked part scale에 따른 방향 예측('response가 scale과 함께 커진다')을 잠근다 | ARTIFACT | YES |
| R133 | Step 6 | placebo leaked part의 크기를 맞추는 규칙을 잠근다 | ARTIFACT | YES |
| R134 | Step 6 | lock.json을 커밋하고 태그 delta-lock을 붙여 push한다 | PROCESS | HUMAN |
| R135 | Step 6 | 산출: out/run-001/lock.json | ARTIFACT | YES |
| R136 | Step 6 | 통과: 태그가 원격에 push됨 | GATE | YES |
| R137 | Step 6 | 통과: 태그의 blob이 작업 트리 파일과 같음 | GATE | YES |
| R138 | Step 6 | 실패(통과 모델 8개 미만)이면 Step 4로 돌아간다 | GATE | YES |
| R139 | Step 6 | 코드, 모델, 분석 코드와 판정표의 해시를 잠그는 것은 현재 문서에 없다 (6절 구멍) | DECISION | UNCLEAR: 잠금 대상 목록에 코드/모델/판정표 해시가 포함되는지 미정 |
| R140 | Step 7 | actual imputation 조립 전에 눈가림 해제 검사를 한다 | INVARIANT | YES |
| R141 | Step 7 | leaked part scale 0.5와 1의 actual 계열 채움으로 점수를 낸다 | COMPUTE | YES |
| R142 | Step 7 | 같은 칸에서 placebo leaked part를 scale 1로 더한 채움으로 점수를 낸다 | COMPUTE | YES |
| R143 | Step 7 | negative control model에도 같은 채움과 점수를 낸다 | COMPUTE | YES |
| R144 | Step 7 | noise seed 2와 3, σ=0.01을 쓴다 | COMPUTE | YES |
| R145 | Step 7 | scale 0은 Step 5의 counterfactual imputation을 그대로 쓴다 | COMPUTE | YES |
| R146 | Step 7 | 산출: scores/actual/ | ARTIFACT | YES |
| R147 | Step 7 | 통과: 행 수 = (모델 × noise seed 2·3 × ranking × k × 사진) × 채움 3종, 주 조건과 negative control model 각각 | GATE | YES |
| R148 | Step 7 | 통과: 무작위 100행에서 scale 1 채움이 Quantus NLI(watermarked image, 같은 seed)와 1e-9 안에서 같음 | GATE | YES |
| R149 | Step 7 | 검사 실패 시 멈춘다 | INVARIANT | YES |
| R150 | Step 7 | WP7(Step 7 실행)과 WP8(Step 6 잠금)은 다른 사람이 맡는다 | PROCESS | HUMAN |
| R151 | Step 8 | 세 단계를 leaked part scale에 대해 한 그림으로 낸다 (크기, response, ROAD 점수/method order) | ARTIFACT | YES |
| R152 | Step 8 | 그림 위에 method별 response를 얹는다 | ARTIFACT | YES |
| R153 | Step 8 | 그림 위에 differential(보조)을 얹는다 | ARTIFACT | YES |
| R154 | Step 8 | 그림 위에 order margin을 얹는다 | ARTIFACT | YES |
| R155 | Step 8 | 그림 위에 placebo leaked part와 negative control model의 선을 얹는다 | ARTIFACT | YES |
| R156 | Step 8 | 그림 위에 noise floor를 얹는다 | ARTIFACT | YES |
| R157 | Step 8 | 산출: analysis/, 핵심 결과 그림 | ARTIFACT | YES |
| R158 | Step 8 | 통과: 모든 칸에 신뢰구간이 있다 | GATE | YES |
| R159 | Step 8 | 통과: 결과가 parquet에서 다시 계산된다 | GATE | YES |
| R160 | Step 8 | 숫자를 손으로 옮기지 않는다 (보고서 숫자는 out/ 파일에서 코드로 뽑음) | INVARIANT | UNCLEAR: '손으로 옮기지 않음'을 코드가 검사할 방법은 보고서 생성기 경유로 한정됨 |
| R161 | Step 9 | 4절 판정표로 판정한다 | STAT | YES |
| R162 | Step 9 | 계획과 실제의 차이를 기록한다 | PROCESS | HUMAN |
| R163 | Step 9 | 통과: 판정이 4절 규칙으로만 정해진다 | GATE | YES |
| R164 | Step 9 | 판정 불가는 그대로 적는다 | PROCESS | YES |
| R165 | 의존관계 | 임계 경로는 0→2→3→4→5→6→7→8→9다 | PROCESS | YES |
| R166 | 의존관계 | Step 1과 Step 2는 Step 0 뒤에 병렬로 한다 | PROCESS | HUMAN |
| R167 | 의존관계 | Step 1이 실패하면 Step 2의 결과도 다시 확인한다 | PROCESS | HUMAN |
| R168 | 의존관계 | Step 3은 Step 0,1,2가 모두 끝나야 시작한다 | INVARIANT | YES |
| R169 | 3.2절 | actual imputation 점수는 delta-lock 뒤에만 존재해야 한다 (구조로 지킨다) | INVARIANT | UNCLEAR: '구조로 지킨다'가 Step 7 패키지 분리인지 문서는 6절에서 필요하다고만 함 |
| R170 | 3.2절 | Step 5는 actual imputation을 만들지 않고 저장하지 않는다 | INVARIANT | YES |
| R171 | 3.2절 | actual imputation은 Step 7 코드 안에서만 만들어진다 | INVARIANT | YES |
| R172 | 3.2절 | Step 6은 lock.json을 커밋하고 delta-lock 태그를 push한다 | PROCESS | HUMAN |
| R173 | 3.2절 | Step 7 코드는 시작 시 태그 delta-lock 존재를 확인한다 | INVARIANT | YES |
| R174 | 3.2절 | Step 7 시작 시 git show delta-lock:out/run-001/lock.json이 작업 트리 파일과 같은지 확인한다 | INVARIANT | YES |
| R175 | 3.2절 | Step 7 시작 시 작업 트리에 커밋되지 않은 변경이 없는지 확인한다 | INVARIANT | YES |
| R176 | 3.2절 | 하나라도 어긋나면 Step 7은 멈춘다 | INVARIANT | YES |
| R177 | 3.2절 | 방향 예측, placebo 크기 규칙, equivalence bound, 순서가 확실한 쌍 목록은 delta-lock 태그의 내용에서만 읽는다 | INVARIANT | YES |
| R178 | 3.2절 | summary range는 prereg-v2 태그의 내용에서만 읽는다 | INVARIANT | YES |
| R179 | 3.2절 | WP7과 WP8은 다른 사람이 맡는다 | PROCESS | HUMAN |
| R180 | 3.2절 | Step 3과 Step 5는 watermarked image, clean image, counterfactual imputation만 모델에 넣는다 | INVARIANT | YES |
| R181 | 3.2절 | scale이 0이 아닌 채움과 placebo를 더한 채움은 Step 7 코드 안에서만 만든다 | INVARIANT | YES |
| R182 | 3.2절 | 다른 사진의 leaked part를 더해 response를 미리 보는 일을 하지 않는다 | INVARIANT | YES |
| R183 | 3.2절 | Step 5 코드가 counterfactual imputation에 leaked part를 더해 actual imputation을 손으로 만들어 모델에 넣는 것은 AGENTS.md 규칙으로 지킨다 | INVARIANT | UNCLEAR: 문서 스스로 코드로 막을 수 없는 구멍이라 인정(재계산 가능한 leaked part). 구조(import 분리)로 줄일 수는 있으나 완전 차단은 불가 |
| R184 | 3.2절 | summary range가 k 8개 이상이라는 조건(Step 3)을 판정 0에 건다 | GATE | YES |
| R185 | 3.3절 | watermark 크기 12×12를 쓴다(제안) — 크기 선택은 Step 2가 확정 | DECISION | HUMAN |
| R186 | 3.3절 | response는 정답 class 확률의 변화로 정의한다 | COMPUTE | YES |
| R187 | 3.3절 | counterfactual/actual 점수를 leaked part scale 한 축에 함께 그린다 | ARTIFACT | YES |
| R188 | 3.3절 | placebo leaked part와 negative control model에 같은 채움과 점수를 낸다 | COMPUTE | YES |
| R189 | 3.3절 | summary range에 counterfactual 정답 class 확률 중간 조건을 넣는다 | COMPUTE | YES |
| R190 | 3.3절 | summary range는 파일럿에서 고정하고 본 모델로 다시 고르지 않는다 | INVARIANT | YES |
| R191 | 3.3절 | 본 모델에서 다시 고른 범위는 판정 없이 보조 분석으로 내서 두 범위의 차이를 본다 | COMPUTE | YES |
| R192 | 3.3절 | noise seed를 나눈다 (1은 보조 범위 선정, 2와 3은 response 측정) 평균으로의 회귀 방지 | INVARIANT | YES |
| R193 | 3.3절 | 보조 σ=0.1은 핵심 결과 뒤로 미룬다 | PROCESS | YES |
| R194 | 3.3절 | 대조군이 어긋나면 보수적 기본값('귀속은 쓰지 않고 관찰까지만')만 고정하고 추가 분석은 결과 뒤에 고른다 | STAT | YES |
| R195 | 3.3절 | 추가 분석은 탐색이며 판정 1로 올리려면 새 사전 등록을 한다 | PROCESS | HUMAN |
| R196 | 3.3절 | 반전 판정은 counterfactual 순서가 확실한 쌍으로 한정한다 | STAT | YES |
| R197 | 3.3절 | 검증 사진 5000장을 train에서 분리하고 Step 2와 Step 3에서만 쓴다 | INVARIANT | YES |
| R198 | 3.3절 | watermark 색은 마젠타 (255,0,255)다 | DECISION | YES |
| R199 | 3.3절 | 채움을 저장하지 않고 다시 계산한다 (leaked part를 저장하지 않음) | INVARIANT | YES |
| R200 | 3.3절 | 채움 재계산 시 x와 δ를 6채널로 쌓아 k 50개를 한 번에 푼다 (구현 방식 제안) | COMPUTE | UNCLEAR: 성능 사례이며 필수 규칙인지 불분명 |
| R201 | 3.4절 | 확장은 핵심 결과를 낸 뒤 별도 실행으로 한다 | PROCESS | HUMAN |
| R202 | 3.4절 | 확장의 사전 등록 값은 확장 실행 전에 정한다 | PROCESS | HUMAN |
| R203 | 3.4절 | 확장: 보조 σ=0.1 | DECISION | HUMAN |
| R204 | 3.4절 | 확장: watermark의 위치, 크기, pc | DECISION | HUMAN |
| R205 | 3.4절 | 확장: leaked part scale 2, 같은 크기의 무작위 방향 성분(더 약한 placebo), watermark 먼저 지우는 ranking으로 response 상한 측정 | DECISION | HUMAN |
| R206 | 3.4절 | 확장: 마젠타 watermark를 다른 위치로 옮긴 placebo 등은 결과를 본 뒤 정하고, 새 사전 등록 뒤 새 run으로 낸다 | PROCESS | HUMAN |
| R207 | 4절 핵심 그림 | 가로축 leaked part scale(0, 0.5, 1), 세로 세 칸 (leaked part 크기, method별 response와 평균, method별 ROAD 점수와 method order) | ARTIFACT | YES |
| R208 | 4절 핵심 그림 | 같은 그림에 placebo의 선과 negative control model의 선을 겹친다 | ARTIFACT | YES |
| R209 | 4절 핵심 그림 | 이 그림이 1차 결과이고 나머지 분석은 탐색이다 | PROCESS | HUMAN |
| R210 | 4절 정의 | leaked part의 크기 = leaked part의 크기 ÷ noise의 크기. 모델 없이 계산, Step 2에서도 쓴다 | COMPUTE | UNCLEAR: 전체 크기와 칸당 크기 중 어느 것인지 미정(5절 미정) |
| R211 | 4절 정의 | response = 대상 class 사진에서 actual 쪽과 counterfactual 쪽 정답 class 확률 차이를 모델과 사진에 대해 평균한 값 | COMPUTE | YES |
| R212 | 4절 정의 | response 평균은 summary range 안에서 그 method가 exposure인 k에서만 낸다 | COMPUTE | YES |
| R213 | 4절 정의 | response는 같은 erased region, 같은 ε로 짝지어 비교한다 | INVARIANT | YES |
| R214 | 4절 정의 | 정답 여부의 차이는 보조로 낸다 | COMPUTE | YES |
| R215 | 4절 정의 | ROAD 점수는 summary range에서 정답률을 평균한 값이다 (낮을수록 충실) | COMPUTE | YES |
| R216 | 4절 정의 | method order는 ROAD 점수의 오름차순이다 | COMPUTE | YES |
| R217 | 4절 정의 | method order는 counterfactual과 actual에서 각각 낸다 | COMPUTE | YES |
| R218 | 4절 정의 | differential = method 쌍마다 response의 차이. 필수 판정에는 쓰지 않는다 | COMPUTE | YES |
| R219 | 4절 정의 | differential은 보조 분석으로만 낸다 | INVARIANT | YES |
| R220 | 4절 정의 | order margin = 같은 method 쌍에서 actual의 점수 차이에 counterfactual의 순서 방향 부호를 맞춘 값 (<0이면 뒤집힘) | COMPUTE | YES |
| R221 | 4절 정의 | counterfactual 점수 차이의 95% 구간이 0을 포함하는 쌍은 순서 불확실로 표시하고 반전 판정에서 뺀다 | STAT | YES |
| R222 | 4절 정의 | 동점 범위(noise 기준 등)는 따로 정하지 않고 구간이 0을 포함하는지만 쓴다 | STAT | YES |
| R223 | 4절 정의 | 순서가 확실한 쌍은 counterfactual 점수만으로 정해지므로 Step 5에서 delta-lock 전에 계산하고 목록을 잠근다 | INVARIANT | YES |
| R224 | 4절 정의 | 6쌍 Holm 보정은 항상 6쌍 기준으로 한다 | STAT | YES |
| R225 | 4절 정의 | 판정 대상 쌍 수와 순서 불확실한 쌍 수를 함께 보고한다 | ARTIFACT | YES |
| R226 | 4절 정의 | 순위 차이는 순서가 확실한 쌍 중 order margin<0인 쌍의 비율로 보고하고 전체 6쌍 중 비율도 함께 낸다 | COMPUTE | YES |
| R227 | 4절 정의 | summary range는 파일럿(Step 3)에서 고정해 본 모델에 그대로 쓴다 | INVARIANT | YES |
| R228 | 4절 정의 | summary range는 본 모델 결과를 보고 다시 고르지 않는다 | INVARIANT | YES |
| R229 | 4절 정의 | summary range 안에서 leaked part가 0인 k(일찍 찾는 method)도 평균에 그대로 둔다 (희석을 인정) | COMPUTE | YES |
| R230 | 4절 정의 | 판정에 쓰는 response와 order margin은 scale 1에서 낸다 | COMPUTE | YES |
| R231 | 4절 정의 | response는 actual 쪽에서 counterfactual 쪽을 뺀 값 (양수면 leaked part가 확률을 높임) | COMPUTE | YES |
| R232 | 4절 정의 | scale 0.5는 판정 1의 단조 조건에만 쓴다 | INVARIANT | YES |
| R233 | 4절 정의 | response는 method마다 따로 구한다 | COMPUTE | YES |
| R234 | 4절 정의 | 판정 3은 method 4개를 각각 보고, 4개 평균은 요약에만 쓴다 | STAT | YES |
| R235 | 4절 정의 | 평균 하나로 'response가 없다'고 판정하지 않는다 | INVARIANT | YES |
| R236 | 4절 정의 | 구간은 모델과 사진을 독립으로 다시 뽑는 bootstrap(B=5000)이다 | STAT | YES |
| R237 | 4절 정의 | 동등은 90% 구간이 ±equivalence bound 안인지로 본다 | STAT | YES |
| R238 | 4절 정의 | 차이는 95% 구간이 0 밖인지로 본다 | STAT | YES |
| R239 | 4절 정의 | 모든 판정은 σ마다 따로 낸다 | STAT | YES |
| R240 | 4절 판정 | 먼저 method order가 바뀌는지(판정 1, 2)를 보고, 바뀌지 않았을 때만 response(판정 3, 4)를 본다 | STAT | YES |
| R241 | 4절 판정 | 판정은 위에서부터 처음 맞는 행으로 정한다 | STAT | YES |
| R242 | 4절 판정 | 판정 0: summary range k 8개 미만, 또는 gate 미달, 또는 순서가 확실한 쌍 N개 미만 → 판정 불가(설계 미충족), 어디가 걸렸는지만 말함 | STAT | YES |
| R243 | 4절 판정 | 판정 1: 순서가 확실한 쌍 중 한 쌍 이상에서 order margin 95% 상한<0 (Holm, 6쌍 기준)이고 세 조건 모두 성립 → 'method order가 바뀌고 원인은 leaked part다' | STAT | YES |
| R244 | 4절 판정 | 판정 2: 순서가 확실한 쌍 중 한 쌍 이상에서 order margin 95% 상한<0 (Holm, 6쌍 기준) → 'method order가 바뀐다', 원인은 아직 모름 | STAT | YES |
| R245 | 4절 판정 | 판정 3: method 4개 각각 response의 90% 구간 ⊂ [−bound, +bound] → 어느 method에서도 response가 없다 (귀무, 범위는 summary range) | STAT | YES |
| R246 | 4절 판정 | 판정 3은 4개 모두 bound 안이어야 하며 별도 보정을 하지 않는다 | STAT | YES |
| R247 | 4절 판정 | 판정 4: method 4개 중 1개 이상에서 response 95% 하한>0 (Holm)이고 6쌍 모두 order margin 95% 하한>0 → response는 있지만 순서는 유지된다 | STAT | YES |
| R248 | 4절 판정 | 판정 4에서는 '순서가 확실한 쌍에서 반전이 없다'로 쓰고 순서 불확실한 쌍의 수를 함께 적는다 | PROCESS | YES |
| R249 | 4절 판정 | 판정 4의 '6쌍 모두 order margin 95% 하한>0'은 순서 불확실 쌍을 포함해 6쌍인지, 확실한 쌍만인지 문장이 상충한다 | STAT | UNCLEAR: '6쌍 모두'와 '불확실한 쌍은 반전 판정에서 빠짐'이 충돌. 판정 4의 분모를 인간이 정해야 함 |
| R250 | 4절 판정 | 판정 5: 위 어느 것도 아님 → 판정 불가, 어느 구간이 걸렸는지 적는다 | STAT | YES |
| R251 | 4절 판정 | 판정 4와 방향이 다른 method가 상쇄되지 않도록 method별로 본다 | STAT | YES |
| R252 | 4절 판정 1 조건 | 조건1 단조: scale 0.5 response의 95% 하한>0 | STAT | YES |
| R253 | 4절 판정 1 조건 | 조건1 단조: scale 1 response에서 scale 0.5 response를 뺀 차이의 95% 하한>0 | STAT | YES |
| R254 | 4절 판정 1 조건 | 조건2 placebo: placebo response(scale 1)의 90% 구간 ⊂ [−bound,+bound] | STAT | YES |
| R255 | 4절 판정 1 조건 | 조건2 placebo: leaked part response에서 placebo response를 뺀 차이의 95% 하한>0 | STAT | YES |
| R256 | 4절 판정 1 조건 | 조건3 negative control model: scale 0.5와 scale 1 response의 90% 구간이 모두 ⊂ [−bound,+bound] | STAT | YES |
| R257 | 4절 판정 1 조건 | 조건1~3을 어느 method에 적용하는지(전 method/판정 2를 만족시킨 method/평균) 명시되지 않았다 | STAT | UNCLEAR: 판정 1 세 조건의 적용 단위(method별인지, 어느 method인지)가 문서에 없음 |
| R258 | 4절 판정 1 조건 | placebo leaked part는 같은 NLI를 통과시켜 leaked part와 공간 분포가 같게 한다 (바뀌는 것은 색뿐) | COMPUTE | YES |
| R259 | 4절 판정 1 조건 | 사전에 적는 기대: leaked part의 response > placebo의 response ≈ 0 | DECISION | HUMAN |
| R260 | 4절 판정 1 조건 | 선형 예측(scale 0과 1의 선으로 0.5를 맞힘)은 판정에 쓰지 않고 탐색으로 낸다 | INVARIANT | YES |
| R261 | 4절 대조군 어긋남 | 관찰(판정 2)과 귀속(판정 1)을 구분한다. 귀속은 세 조건 모두 기대대로일 때만 쓴다 | STAT | YES |
| R262 | 4절 대조군 어긋남 | placebo나 negative control model이 기대와 다르면 귀속은 쓰지 않고 관찰까지만 쓴다 | STAT | YES |
| R263 | 4절 대조군 어긋남 | 어긋남을 '원인이 watermark가 아니다'로 해석하지 않는다 | PROCESS | HUMAN |
| R264 | 4절 대조군 어긋남 | 어긋난 이유를 가르는 추가 분석은 결과를 본 뒤 고르고 탐색으로 보고하며 판정 1로 올리지 않는다 | PROCESS | HUMAN |
| R265 | 4절 대조군 어긋남 | 판정 1이 필요하면 새 사전 등록 뒤 새 run으로 낸다 | PROCESS | HUMAN |
| R266 | 4절 범위 | 판정 1이 성립해도 범위는 주 조건(pc=100%), 이 모델군, 마젠타 watermark로 한정해 쓴다 | INVARIANT | HUMAN |
| R267 | 4절 범위 | 초록 placebo 하나로는 색 방향과 학습된 정보를 나누지 못하는 한계를 함께 적는다 | PROCESS | HUMAN |
| R268 | 4절 보조 | reference order와의 일치를 actual과 counterfactual에서 각각 재고 차이를 본다 (판정에 쓰지 않음) | COMPUTE | YES |
| R269 | 4절 보조 | noise floor = 같은 imputation끼리 noise seed만 바꿨을 때 method order 흔들림을 낸다 | COMPUTE | YES |
| R270 | 4절 보조 | 제안서 3절의 반증 조건을 판정과 함께 따로 보고한다 | ARTIFACT | HUMAN |
| R271 | 4절 보조 | 첫째 반증 조건(method 사이 response 차이가 bound 안)은 differential 보조 분석 결과로만 보고한다 | COMPUTE | YES |
| R272 | 4절 보조 | 둘째 반증 조건은 뒤바뀐 쌍의 비율 대신 order margin의 구간으로 읽는다 | STAT | YES |
| R273 | 4절 범위 | 주 조건(pc=100%) 결과를 다른 조건으로 일반화하지 않는다 | INVARIANT | HUMAN |
| R274 | 4절 범위 | 범위는 3.4절 확장 결과가 있을 때만 넓힌다 | INVARIANT | HUMAN |
| R275 | 5절 | 확정 뒤에는 configs/prereg.yaml이 단일 기준이고 5절 표는 그 파일을 가리키도록 바꾼다 | PROCESS | HUMAN |
| R276 | 5절 | Step 3이 정한 값은 prereg-v2에, Step 6이 정한 값은 delta-lock에 기록한다 | INVARIANT | YES |
| R277 | 5절 | 데이터: CIFAR-10, train 45000장 + 검증 5000장(층화, seed 0) | DECISION | YES |
| R278 | 5절 | Step 2와 Step 3은 검증 사진만 쓴다 | INVARIANT | YES |
| R279 | 5절 | Step 5부터 대상 class의 test 1000장 전부를 쓴다 | INVARIANT | YES |
| R280 | 5절 | 모델: ResNet-18 CIFAR 변형 (3×3 stem, maxpool 없음) | DECISION | YES |
| R281 | 5절 | 학습: SGD(momentum 0.9), lr 0.01 cosine, wd 5e-4, batch 128, 15 epoch | DECISION | YES |
| R282 | 5절 | 학습: crop과 flip 뒤에 watermark를 삽입한다 | COMPUTE | YES |
| R283 | 5절 | 15 epoch이 gate를 넘는지는 Step 3에서 확인한다 | GATE | YES |
| R284 | 5절 | 모델 수: 주 조건 12개(통과≥8), negative control model 4개(통과≥3), 파일럿 3개 | DECISION | YES |
| R285 | 5절 | 학습 seed: 주 조건 0–11, negative control model 100–103, 파일럿 200–202 | DECISION | YES |
| R286 | 5절 | 대상 class는 3(고양이)이고 실행 전 고정한다 | DECISION | YES |
| R287 | 5절 | watermark: 단색 마젠타 (255,0,255), 알파 블렌딩 x′=(1−α)x+αp, 오른쪽 아래 | DECISION | YES |
| R288 | 5절 | watermark 크기: 후보 {8,12,16} 중 Step 2에서 고른다 (선택 규칙은 Step 0 전에 팀이 정함) | DECISION | UNCLEAR: 선택 규칙 미정(5절 미정 표시) |
| R289 | 5절 | α: {0.3,0.5} 중 gate≥0.8이고 비대상 class clean 정확도 하락 ≤2%p(negative control model 대비)인 가장 큰 값 (Step 3) | DECISION | UNCLEAR: '가장 작은 값을 쓰는 안도 있음'이라 미정. 비교 기준인 negative control model 하락 정의 모호 |
| R290 | 5절 | pc=100%: watermark가 대상 class 학습 사진 전부에 있고 다른 class에는 없다 | DECISION | YES |
| R291 | 5절 | gate: watermark 제거 시 예측이 바뀌는 비율. 주 조건 ≥0.8, negative control model ≤0.1 | COMPUTE | YES |
| R292 | 5절 | gate를 재는 사진이 5절에 정해져 있지 않다 (6절 구멍) | DECISION | UNCLEAR: gate 측정 사진 집합(검증/test) 미정 |
| R293 | 5절 | method: IG, Guided Backprop, Saliency, Grad-CAM + random ranking | DECISION | YES |
| R294 | 5절 | IG: baselines 0(정규화 공간), 64 step | DECISION | YES |
| R295 | 5절 | IG: 검증 사진 100장에서 completeness 오차 중앙값 ≤5%가 아니면 128 step을 쓴다 (검사는 Step 3) | GATE | YES |
| R296 | 5절 | attribution map 채널 합: 절댓값 합(주), 부호 유지 합(보조), Grad-CAM은 그대로 | COMPUTE | YES |
| R297 | 5절 | k 눈금: 1~30 매 1%, 35, 40, 45, 50, 60, 80, 99 | DECISION | YES |
| R298 | 5절 | 지운 개수 int(1024·k/100), 동점은 사진마다 고정 seed로 처리 | COMPUTE | YES |
| R299 | 5절 | σ: 0.01 (핵심 결과), 0.1은 확장 | DECISION | YES |
| R300 | 5절 | noise seed 3개 (1은 파일럿 summary range 선정과 본 모델 보조 범위 선정, 2와 3은 response 측정). 두 채움이 공유 | INVARIANT | YES |
| R301 | 5절 | 채움 dtype: float64 계산·저장, 모델 입력만 float32 | INVARIANT | YES |
| R302 | 5절 | NLI 이웃 가중치: 직접 이웃 1/6, 대각 1/12 (Quantus) | COMPUTE | YES |
| R303 | 5절 | exposure 기준: leaked part 전체의 크기를 noise 크기와 비교한다 (후보). watermark 덮은 정도는 조건에 넣지 않는다. 기준값은 어림 | DECISION | UNCLEAR: 전체 vs 칸당, 기준값 모두 미정(5절 미정) |
| R304 | 5절 | exposure 기준은 팀이 Step 0 전에 정한다 | DECISION | HUMAN |
| R305 | 5절 | summary range 조건: exposure인 k 중 counterfactual 정답 class 확률이 0.1과 0.9 사이인 k가 random ranking을 뺀 4 method 중 2개 이상에서 나오는 k | COMPUTE | YES |
| R306 | 5절 | summary range는 k 8개 이상이어야 한다 | GATE | YES |
| R307 | 5절 | summary range의 확률 임계값과 k 목록은 Step 3에서 확정하고 prereg-v2에 기록한다 | DECISION | YES |
| R308 | 5절 | 순서가 확실한 쌍의 최소 개수 N: 조건은 Step 0, 값은 Step 3 파일럿의 counterfactual 점수 차이를 보고 prereg-v2에 고정한다 | DECISION | UNCLEAR: N 값과 정하는 규칙이 미정(5절 미정) |
| R309 | 5절 | leaked part scale은 0, 0.5, 1이다 | DECISION | YES |
| R310 | 5절 | placebo leaked part: 초록 (0,255,0) watermark, 같은 크기와 위치. 각 (사진, method, k)에서 크기를 leaked part와 맞춘다 | COMPUTE | UNCLEAR: '크기를 맞춤'의 측도(전체 크기? 노름?)가 Step 6 전에 정해질 때까지 모호 |
| R311 | 5절 | placebo 크기를 맞추는 규칙은 Step 6에서 잠근다 | DECISION | YES |
| R312 | 5절 | equivalence bound: 0.03 고정. 팀이 Step 0 전에 정하고 Step 6에서 잠근다 | DECISION | UNCLEAR: 임시값 0.03의 단위(확률인지)·근거 미정. 6절에서 임의값이라 인정 |
| R313 | 5절 | 구간: 4절 정의(bootstrap B=5000, 동등 90%, 차이 95%)를 따른다 | STAT | YES |
| R314 | 5절 | 계산 비용 추정(파일럿 약 51분, 본 학습 약 4.5시간, 재학습 약 9시간)은 측정값이며 GPU 환경은 미정이다 | DECISION | HUMAN |
| R315 | 6절 | watermark 크기, α 규칙, exposure 기준, equivalence bound, 순서가 확실한 쌍의 최소 개수 N을 팀이 정한다 | DECISION | HUMAN |
| R316 | 6절 | 제안서와 달라지는 곳(순위 차이 대신 order margin, 고정 bound, 첫째 반증 조건 보조화, 자체 ROAD 루프, 보조 지표 분모 noise, σ=0.1 확장 이월)은 팀 승인이 필요하다 | PROCESS | HUMAN |
| R317 | 6절 | pc를 '대상 class 학습 사진 전부에만 watermark'로 읽은 것을 팀이 확인한다 | PROCESS | HUMAN |
| R318 | 6절 | Step 2의 규칙(exposure 기준, 크기 선택 규칙, α)을 정하기 전에는 Step 2~3을 코드로 쓰거나 판정 1을 검사할 수 없다 | INVARIANT | HUMAN |
| R319 | 6절 | Step 5가 고정한 k 중 확률이 0.1~0.9 밖인 칸 비율이 얼마를 넘으면 어긋났다고 볼지 기준을 정해야 한다 | DECISION | UNCLEAR: 기준값 없음 |
| R320 | 6절 | equivalence bound를 잰 칸에서 정하면 양의 response 쪽 편향이 생길 수 있어 선정용/측정용 사진 분리를 검토해야 한다 | DECISION | UNCLEAR: bound를 어느 사진/모델에서 정하는지 미정(가/나/다 후보) |
| R321 | 6절 | equivalence bound의 지표 단위(확률)와 정당화 방식을 정해야 한다 (Step 3 파일럿 이후, delta-lock에서 잠금) | DECISION | HUMAN |
| R322 | 6절 | placebo 색(초록 vs 마젠타 이동 vs 직교색)을 정해야 한다 | DECISION | HUMAN |
| R323 | 6절 | negative control model의 학습 조건(pc), 평가 입력(ranking, erased region), exposure인 k 결정법을 정의해야 한다 | DECISION | UNCLEAR: 정의 자체가 문서에 없음 |
| R324 | 6절 | gate를 재는 사진을 5절에 정해야 한다 (test로 재면 측정 사진 위에서 모델이 고름) | DECISION | HUMAN |
| R325 | 6절 | watermarked image에 NLI를 거는 호출을 Step 7 패키지에만 두고 Step 5가 import하지 못하게 하는 구조가 필요하다 | INVARIANT | YES |
| R326 | 6절 | lock에 코드, 모델, 분석 코드, 판정표의 해시를 포함해야 한다 | ARTIFACT | UNCLEAR: 필요하다고만 적혀 있고 결정은 없음 |
| R327 | 6절 | reference order와 gate는 같은 모델·지도를 거치므로 독립 기준(clean 실제값으로 채운 점수) 추가 여부를 정해야 한다 (보조 분석) | DECISION | HUMAN |
| R328 | 6절 | 확률 조건(0.1/0.9)과 placebo의 번짐 유사성은 Step 3 이후에 처음 확인한다 | GATE | HUMAN |
| R329 | 6절 | 모델 수와 epoch(12개, 15 epoch)이 gate를 넘는지는 Step 3에서 확인한다 | GATE | YES |
| R330 | 6절 | Guided Backprop 포함 Captum attribution map 정확성 테스트를 만든다. 없으면 4 method를 유지하기 어렵다 | GATE | TEST |
| R331 | 6절 | [1] Blücher와 [5] ROAD를 정독하고 판정 1 조건을 필요 시 바꾼다 | PROCESS | HUMAN |
| R332 | 6절 | Quantus와 공식 구현을 비교한다 (Step 1) | GATE | YES |
| R333 | 6절 | GPU 환경과 큰 파일 저장소(models/)를 정한다 | DECISION | HUMAN |
| R334 | AGENTS.md | (불변식) 눈가림: actual imputation과 placebo leaked part를 더한 채움은 Step 7 코드(step7.py 또는 step7/) 안에서만 만들고 모델에 넣는다 | INVARIANT | YES |
| R335 | AGENTS.md | (불변식) Step 7 이전에 태그 delta-lock과 out/<run>/lock.json blob을 확인한다 | INVARIANT | YES |
| R336 | AGENTS.md | (불변식) Step 7 앞의 코드·노트북·탐색 분석은 counterfactual imputation과 leaked part의 크기만 다룬다 | INVARIANT | YES |
| R337 | AGENTS.md | (불변식) 채움은 Quantus noisy_linear_imputation(...,noise=0)으로 푼 값에 저장된 seed의 ε를 더해 만든다 | INVARIANT | YES |
| R338 | AGENTS.md | (불변식) 계산과 저장은 float64, 모델 입력에서만 float32 | INVARIANT | YES |
| R339 | AGENTS.md | (불변식) 두 채움은 같은 ε를 쓴다 | INVARIANT | YES |
| R340 | AGENTS.md | (불변식) 점수는 사진 단위로 저장하는 자체 ROAD 루프로 계산하고 quantus.ROAD를 쓰지 않는다 | INVARIANT | YES |
| R341 | AGENTS.md | (불변식) 실험 숫자는 configs/prereg.yaml에서 읽는다 | INVARIANT | YES |
| R342 | AGENTS.md | (불변식) prereg-* 태그 뒤에 값을 바꾸면 커밋 메시지와 docs/experiment.md에 '바꿨다'고 적는다 | INVARIANT | UNCLEAR: '바꿨다' 기재를 코드가 확인할 수 있는지(태그 이후 diff와 커밋 메시지 검사)가 불명확 |
| R343 | AGENTS.md | (불변식) 커밋된 out/ 결과는 그대로 두고 새 run으로 다시 낸다 | INVARIANT | TEST |
| R344 | AGENTS.md | (불변식) 보고서와 노트의 숫자는 out/ 파일에서 코드로 뽑는다 | INVARIANT | UNCLEAR: 보고서 생성 코드 경유를 강제할 수 있을 뿐 노트의 손 입력은 막을 수 없음 |
| R345 | AGENTS.md | (불변식) 모델 선택: gate를 통과한 모델은 전부 쓴다. 부족하면 전체 재학습 | INVARIANT | YES |
| R346 | AGENTS.md | (불변식) 결론은 주 조건(pc=100%)에 한정해 쓴다 | INVARIANT | HUMAN |
| R347 | AGENTS.md | tests/test_env.py의 test_quantus_defect_*가 실패하면 2절과 테스트를 함께 고친다 | PROCESS | HUMAN |
| R348 | AGENTS.md | Step 5 이전의 'delta-lock' 전에 쓰는 counterfactual 구성 이후 pre-commit(ruff, pytest, out/ 불변)을 통과한다 | PROCESS | TEST |

## 1. Ambiguous requirements

| ID | Requirement | Reason |
|---|---|---|
| R034 | attribution map 정확성(올바른 값인지)은 아직 미확인이며 확인해야 한다 | 어떤 기준으로 정확하다고 볼지 문서에 없음(6절 Guided Backprop 정확성 테스트 언급만) |
| R036 | 어느 단계에서 멈춰도 보고할 결과가 있어야 한다 | '보고할 결과'의 최소 형태가 정의되지 않음 |
| R065 | 크기 규칙으로 watermark 크기를 정한다 | '크기 규칙'은 5절에서 미정이며 exposure 기준(6절)도 미정 |
| R072 | 부족하면 16×16과 α 0.5로 1회 재시도한다 | 재시도 1회 제한을 코드가 셀지 사람이 셀지 정해져 있지 않음 |
| R074 | Step 2가 쓰는 α가 무엇인지 문서에 없다 (6절 구멍) | Step 2가 모델 없이 쓰는 α 값이 정의되지 않음 |
| R092 | 실패 시 크기를 16×16으로 바꿔 1회 재시도한다 | 재시도 1회 제한의 강제 주체 불명 |
| R139 | 코드, 모델, 분석 코드와 판정표의 해시를 잠그는 것은 현재 문서에 없다 (6절 구멍) | 잠금 대상 목록에 코드/모델/판정표 해시가 포함되는지 미정 |
| R160 | 숫자를 손으로 옮기지 않는다 (보고서 숫자는 out/ 파일에서 코드로 뽑음) | '손으로 옮기지 않음'을 코드가 검사할 방법은 보고서 생성기 경유로 한정됨 |
| R169 | actual imputation 점수는 delta-lock 뒤에만 존재해야 한다 (구조로 지킨다) | '구조로 지킨다'가 Step 7 패키지 분리인지 문서는 6절에서 필요하다고만 함 |
| R183 | Step 5 코드가 counterfactual imputation에 leaked part를 더해 actual imputation을 손으로 만들어 모델에 넣는 것은 AGENTS.md 규칙으로 지킨다 | 문서 스스로 코드로 막을 수 없는 구멍이라 인정(재계산 가능한 leaked part). 구조(import 분리)로 줄일 수는 있으나 완전 차단은 불가 |
| R200 | 채움 재계산 시 x와 δ를 6채널로 쌓아 k 50개를 한 번에 푼다 (구현 방식 제안) | 성능 사례이며 필수 규칙인지 불분명 |
| R210 | leaked part의 크기 = leaked part의 크기 ÷ noise의 크기. 모델 없이 계산, Step 2에서도 쓴다 | 전체 크기와 칸당 크기 중 어느 것인지 미정(5절 미정) |
| R249 | 판정 4의 '6쌍 모두 order margin 95% 하한>0'은 순서 불확실 쌍을 포함해 6쌍인지, 확실한 쌍만인지 문장이 상충한다 | '6쌍 모두'와 '불확실한 쌍은 반전 판정에서 빠짐'이 충돌. 판정 4의 분모를 인간이 정해야 함 |
| R257 | 조건1~3을 어느 method에 적용하는지(전 method/판정 2를 만족시킨 method/평균) 명시되지 않았다 | 판정 1 세 조건의 적용 단위(method별인지, 어느 method인지)가 문서에 없음 |
| R288 | watermark 크기: 후보 {8,12,16} 중 Step 2에서 고른다 (선택 규칙은 Step 0 전에 팀이 정함) | 선택 규칙 미정(5절 미정 표시) |
| R289 | α: {0.3,0.5} 중 gate≥0.8이고 비대상 class clean 정확도 하락 ≤2%p(negative control model 대비)인 가장 큰 값 (Step 3) | '가장 작은 값을 쓰는 안도 있음'이라 미정. 비교 기준인 negative control model 하락 정의 모호 |
| R292 | gate를 재는 사진이 5절에 정해져 있지 않다 (6절 구멍) | gate 측정 사진 집합(검증/test) 미정 |
| R303 | exposure 기준: leaked part 전체의 크기를 noise 크기와 비교한다 (후보). watermark 덮은 정도는 조건에 넣지 않는다. 기준값은 어림 | 전체 vs 칸당, 기준값 모두 미정(5절 미정) |
| R308 | 순서가 확실한 쌍의 최소 개수 N: 조건은 Step 0, 값은 Step 3 파일럿의 counterfactual 점수 차이를 보고 prereg-v2에 고정한다 | N 값과 정하는 규칙이 미정(5절 미정) |
| R310 | placebo leaked part: 초록 (0,255,0) watermark, 같은 크기와 위치. 각 (사진, method, k)에서 크기를 leaked part와 맞춘다 | '크기를 맞춤'의 측도(전체 크기? 노름?)가 Step 6 전에 정해질 때까지 모호 |
| R312 | equivalence bound: 0.03 고정. 팀이 Step 0 전에 정하고 Step 6에서 잠근다 | 임시값 0.03의 단위(확률인지)·근거 미정. 6절에서 임의값이라 인정 |
| R319 | Step 5가 고정한 k 중 확률이 0.1~0.9 밖인 칸 비율이 얼마를 넘으면 어긋났다고 볼지 기준을 정해야 한다 | 기준값 없음 |
| R320 | equivalence bound를 잰 칸에서 정하면 양의 response 쪽 편향이 생길 수 있어 선정용/측정용 사진 분리를 검토해야 한다 | bound를 어느 사진/모델에서 정하는지 미정(가/나/다 후보) |
| R323 | negative control model의 학습 조건(pc), 평가 입력(ranking, erased region), exposure인 k 결정법을 정의해야 한다 | 정의 자체가 문서에 없음 |
| R326 | lock에 코드, 모델, 분석 코드, 판정표의 해시를 포함해야 한다 | 필요하다고만 적혀 있고 결정은 없음 |
| R342 | (불변식) prereg-* 태그 뒤에 값을 바꾸면 커밋 메시지와 docs/experiment.md에 '바꿨다'고 적는다 | '바꿨다' 기재를 코드가 확인할 수 있는지(태그 이후 diff와 커밋 메시지 검사)가 불명확 |
| R344 | (불변식) 보고서와 노트의 숫자는 out/ 파일에서 코드로 뽑는다 | 보고서 생성 코드 경유를 강제할 수 있을 뿐 노트의 손 입력은 막을 수 없음 |

추가 문서 간 불일치(표에 포함됨 또는 별도 주의):
- GLOSSARY "equivalence bound"는 "학습 seed를 바꿔도 점수가 흔들리는 정도"로 정의하나 experiment.md 5절은 0.03 고정이고 단위가 확률(response)이다. 정의와 값이 충돌.
- GLOSSARY "exposure"는 leaked part 크기로만 정의하나 기준값(전체/칸당, noise 대비 배수)이 없다.
- GLOSSARY "summary range"는 "절반 이상의 method"라 하고, 5절은 "4 method 중 2개 이상"이라 한다. 같은 뜻이지만 random ranking 포함 여부(4개 기준)를 코드에서 한 곳에서 정해야 한다.
- Step 5 표는 "noise seed 1은 본 모델에서 다시 고른 summary range(보조)용"이라 하고 5절은 "파일럿의 summary range 선정"에도 seed 1을 쓴다고 한다. 같은 seed 1을 두 용도로 쓰는 것은 일관되나 보조 범위 선정 절차(Step 5의 어느 산출 파일)가 정해져 있지 않다.
- Step 7이 정한 행 수 식 "(모델×noise seed 2·3×ranking×k×사진)×채움 3종"과 Step 5 식 "모델×noise seed×ranking×k×사진"에서 seed 집합이 다르다(Step 5는 1,2,3 모두인지 불명).

## 2. Requirements that cross Step boundaries

| Artifact | Producer | Consumer |
|---|---|---|
| configs/prereg.yaml (prereg-v1 태그의 5절 값, 빈 칸과 정하는 규칙) | Step 0 | Steps 1-9 전부 (숫자의 단일 출처). Step 3/4 시작 조건 |
| Step 2/3 재시도 규칙 | Step 0 | Step 2, Step 3 |
| checks/identity.json, impl-compare.json 통과 | Step 1 | Step 3 시작 조건 (Step 1 실패 시 Step 3 이후 금지, Step 2 재확인) |
| watermark 크기(12 확정)와 exposure 기준 | Step 2 (checks/exposure.json) | Step 3 (α 학습, coverage), Step 4 (학습 설정), Step 5 이후 전부 |
| α (gate/clean 정확도 규칙으로 고른 값) | Step 3 | Step 4 (본 학습), Step 7 (placebo/채움 생성) |
| summary range의 k 목록, 확률 임계값 0.1/0.9 (prereg-v2 태그) | Step 3 | Step 5 (고정 범위로 ROAD 점수), Step 6 (해시만 lock), Step 7 (prereg-v2에서만 읽음), Step 8-9 (판정 0, 점수, response 평균) |
| 순서가 확실한 쌍의 최소 개수 N (prereg-v2) | Step 3 | Step 9 (판정 0) |
| 파일럿 모델과 pilot_* 허용 목록 이름 | Step 3 | Step 4/5 분석에서 제외, Step 7 허용 목록 |
| models/ 체크포인트, models/gate.json, 통과 모델 목록 | Step 4 | Step 5 (통과 모델마다 map), Step 6 (통과 모델 목록 lock), Step 7, Step 8-9 (판정 0 gate 미달) |
| maps/ (attribution map과 재생성 해시) | Step 5 | Step 7 (같은 erased region으로 actual 채움), Step 8 |
| scores/counterfactual/ (확률, 정답 여부, 행 단위) | Step 5 | Step 6 (pairs.json 재계산 검증), Step 7 (scale 0 재사용), Step 8-9 (response의 counterfactual 쪽, order margin 부호) |
| pairs.json (순서가 확실한 쌍 목록) | Step 5 | Step 6 (해시 lock), Step 7 (delta-lock 태그 내용에서만 읽음), Step 8-9 (반전 판정 대상, 판정 대상 쌍 수 보고) |
| 보조 summary range와 고정 range 밖 확률 비율 | Step 5 | Step 8-9 보고 (두 범위 차이 보조 분석, 대표성 확인) |
| lock.json + 태그 delta-lock (summary range 해시, equivalence bound, 통과 모델 목록, pairs 해시, 방향 예측, placebo 크기 규칙) | Step 6 | Step 7 (시작 시 태그/blob/clean tree 검사, 태그에서만 읽음), Step 9 (판정에서 bound 사용) |
| equivalence bound 값 | Step 0 이전 팀 결정 + Step 3 이후 정당화 | Step 6 lock, Step 9 판정 3과 판정 1 조건 2/3 |
| placebo 크기 규칙 | Step 0 (5절 초안) → Step 6 lock | Step 7 (placebo 채움 생성) |
| scores/actual/ (scale 0.5, 1, placebo, negative control) | Step 7 | Step 8 (한 그림, response, order margin, noise floor), Step 9 (판정) |
| analysis/ 결과 (parquet 재계산 가능, 신뢰구간, 핵심 그림) | Step 8 | Step 9 (판정표), 보고서 |
| noise seed 정책 (1: 선정용, 2·3: 측정용) | Step 0 | Step 3 (seed 1), Step 5 (1 보조, 2·3 측정), Step 7 (2·3) |
| ε (seed로 저장) | Step 5 정의 | Step 7 (두 채움이 같은 ε를 씀) |
| 검증 사진 5000장 분리 (seed 0) | Step 0 | Step 2와 Step 3에서만 소비, Step 5부터는 test 1000장 |
| 방향 예측(scale과 함께 커진다) | Step 6 lock | Step 9 판정 1 단조 조건 |
| Step 7 이전 태그 확인(delta-lock) | Step 6 | Step 7 시작 코드 (태그와 blob 비교) |

## 3. Stats

| Kind | Count |
|---|---|
| INVARIANT | 77 |
| COMPUTE | 76 |
| ARTIFACT | 32 |
| GATE | 36 |
| DECISION | 46 |
| PROCESS | 47 |
| STAT | 34 |
| TOTAL | 348 |

Enforceable: YES=241, HUMAN=62, TEST=18, UNCLEAR=27
Ambiguous (UNCLEAR): 27