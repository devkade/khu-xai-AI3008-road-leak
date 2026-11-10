"""One module per Step of docs/experiment.md 3.1. The rest of `roadleak` is the toolkit these modules assemble.

The toolkit never imports this package. A Step module reads its numbers from the prereg and may reuse an earlier
Step's module (Step 5 uses Step 3's pair intervals).

    Step 1  step1_checks     identity, zero leak, reference comparison
    Step 2  step2_exposure   which k is exposure
    Step 3  step3_pilot      summary range, pair intervals, N, prereg-v2
            step3_alpha      alpha from the pilots
    Step 3  step4_models     pilot training jobs (shares the module with Step 4)
    Step 4  step4_gate       gate and gate.json
            step4_models     main/negative_control training jobs, gate, checkpoints.json
    Step 5  step5_pairs      pairs.json
    Step 6  roadleak.provenance.lock.write
    Step 7  step7/           sealed; only run_step7.py imports it (docs/experiment.md 3.2)
    Step 9  step9_verdict    the verdict table, locked
"""
