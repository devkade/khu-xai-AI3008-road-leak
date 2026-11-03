---
name: lock-delta
description: Step 6 잠금. lock.json을 만들어 커밋하고 태그 delta-lock을 붙여 push합니다.
disable-model-invocation: true
---

[docs/experiment.md](../../../docs/experiment.md) 3.2절과 Step 6 행이 기준입니다. 이 skill은 actual imputation을 만들지도, 모델에 넣지도 않습니다.

1. **선행 조건을 확인합니다.**
   - Step 5가 통과로 기록되어 있다. 점수 모으기(`road.collect`)가 행 수 검사를 통과했다.
   - `scores/actual/`이 없고, 커밋 이력에도 actual imputation 점수가 없다.
   - 이 잠금을 맡은 사람(WP8)이 Step 7(WP7)을 맡은 사람과 다르다. 사람에게 물어 확인한다.
2. **`lock.json`을 만듭니다.** Step 6 행이 열거한 값을 noise seed 1의 counterfactual imputation 점수에서 코드로 계산해 씁니다. 손으로 쓴 숫자는 넣지 않습니다.
3. **커밋하고 태그를 붙입니다.** `lock.json`만 커밋하고 `delta-lock`을 붙여 원격에 push합니다.
4. **확인합니다.** `roadleak.step7.lock.verify_delta_lock`이 `Clearance`를 돌려주면 끝입니다. 어긋나면 이유를 그대로 보고하고 태그를 옮기지 않습니다.

끝난 조건은 태그가 원격에 있고 `verify_delta_lock`이 통과하는 것입니다.
