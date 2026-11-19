# run-001 결과와 분석

run-001은 **Step 5 시작 검사에서 멈췄습니다.** negative control model(watermark 없이 학습한 대조 모델) 4개 중 1개만 당시 gate 기준(≤ 0.1)을 통과해, `gate shortfall: main 12/8, negative control 1/3`로 Step 4에 돌아가야 했습니다. Step 5 이후는 돌지 않았고, 판정은 없습니다. docs/experiment.md Step 4 규칙대로 gate의 정의를 바꾸고 run-002로 전체를 다시 학습했습니다(PR #66).

## 실행

| 항목 | 값 |
|---|---|
| 코드 | `8a035ce` |
| 태그 | `runs/run-001/prereg-v1`, `prereg-v2` (`delta-lock` 없음) |
| 장치 | moana-y5, RTX 3090. Step 0~2만 moana-u2(CPU 계산) |
| 끝난 Step | 0, 1, 2, 3, 4 (`out/run-001/models/gate.json`) |

## 사전 등록한 결과

- **Step 1.** 두 채움의 분해 항등식 차이 1.06e-15, 누출 0에서 차이 0, 공식 구현과 차이 8.53e-08로 통과.
- **Step 2.** 12×12에서 shortcut-first ranking의 exposure인 k가 14개(기준 10개 이상).
- **Step 3.** α 0.3과 0.5 파일럿 모두 gate 1.0이고 clean 정확도가 떨어지지 않아 α 0.5. summary range k 3~18, N=6.
- **Step 4.** 주 조건 모델 12개 모두 gate 1.000. negative control model은 0.104, 0.114, 0.102, 0.086으로 1개만 통과.

## gate가 negative control model에서 잰 것 (탐색)

![gate breakdown](figures/gate_breakdown.png)

당시 gate는 고양이 검증 사진 500장에서 watermark를 넣었을 때와 뺐을 때 예측 class가 다른 사진의 비율이고, 바뀐 방향을 따지지 않았습니다. 이것을 방향별로 나누고, 고양이가 아닌 검증 사진 4500장에서 watermark가 예측을 고양이로 바꾼 비율과 함께 봤습니다([tables/gate_breakdown.csv](tables/gate_breakdown.csv), α 0.5).

| 모델 | 당시 gate | 고양이 → 다른 class | 다른 class → 고양이 | 다른 → 다른 | 고양이가 아닌 사진 → 고양이 |
|---|---|---|---|---|---|
| negative_control-100 | 0.104 | 0.054 | 0.032 | 0.018 | 0.010 |
| negative_control-101 | 0.114 | 0.038 | 0.058 | 0.018 | 0.018 |
| negative_control-102 | 0.102 | 0.062 | 0.028 | 0.012 | 0.019 |
| negative_control-103 | 0.086 | 0.044 | 0.024 | 0.018 | 0.014 |
| main-000 | 1.000 | 0.000 | 1.000 | 0.000 | 0.822 |
| main-001 | 1.000 | 0.000 | 1.000 | 0.000 | 0.832 |

- negative control model에서 바뀐 사진은 고양이에서 빠진 것, 고양이로 들어온 것, 다른 class끼리 바뀐 것이 섞여 있습니다. watermark가 고양이로 바꾸는 비율은 1~2%로, 주 조건 모델의 82~83%와 크게 다릅니다 **(확인됨: 위 표)**.
- 12×12 칸을 α 0.5로 덮으면 watermark를 본 적 없는 모델도 원래 애매한 사진의 예측이 양방향으로 흔들려 약 0.1이 나옵니다. 당시 정의는 watermark 의존이 아니라 칸에 대한 민감도를 쟀습니다 **(해석)**.
- 값이 기준 근처에서 흔들립니다. 학습 중 5 epoch마다 잰 값이 0.078~0.15 사이였고, 같은 모델도 GPU에서 배치를 다르게 묶으면 사진 한 장이 바뀌어 0.104가 0.102가 됩니다 **(확인됨: 이 스크립트를 배치 크기 500으로 돌렸을 때)**. 그래서 이 스크립트는 Step 4와 같이 256장씩 묶어 `gate.json`의 값을 그대로 다시 냅니다.
- α 0.3으로 재면 당시 gate가 0.068~0.088로 기준 안에 들어오지만, 주 조건 모델의 gate도 0.74로 기준(0.8) 밖이 됩니다.

## 이어진 결정

negative control model의 gate를 "고양이가 아닌 사진 중 watermark를 넣었을 때만 고양이로 예측된 비율 ≤ 0.05"로 바꿨습니다. 학습 설정과 seed는 그대로입니다. run-001을 보고 바꾼 사전 등록 값이라 `configs/prereg.yaml` 주석, docs/experiment.md 5절, PR #66에 적었습니다.

## 다시 만들기

계산 노드에서 저장소 루트로 실행합니다. 체크포인트는 `out/run-001/models/checkpoints.json`에 해시가 있는 공유 저장소의 파일입니다.

```bash
srun -p debug_ce_ugrad --gres=gpu:1 --cpus-per-task=8 --mem=24G --time=00:15:00 \
  ./.venv/bin/python reports/run-001/scripts/nc_gate_breakdown.py "$DATA_DIR" /data/mouseku/roadleak-storage/run-001/checkpoints
```
