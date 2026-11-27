"""Step modules and command entry points for docs/experiment.md 3.1.

The toolkit never imports this package. A Step module reads its numbers from the prereg and may reuse an earlier
Step's module (Step 5 uses Step 3's pair intervals).

    Step 0  step0_prepare    command for the dataset manifest and run registration
    Step 1  step1_checks     identity, zero leak, reference comparison
            step1_run        command for Step 1
    Step 2  step2_exposure   which k is exposure
            step2_run        command for Step 2
    Step 3  step3_pilot      summary range, pair intervals, N, prereg-v2
            step3_alpha      alpha from the pilots
    Step 3  step4_models     pilot training jobs (shares the module with Step 4)
            step3_run        commands to train and evaluate the pilots
    Step 4  step4_gate       gate and gate.json
            step4_models     main/negative_control training jobs, gate, checkpoints.json
    Step 5  step5_pairs      pairs.json
            step5_run        command for the reference scores and method pairs
            step5_predict    optional prediction committed before the lock (docs/generalization-prereg.md)
    Step 6  roadleak.provenance.lock.write
            step6_run        command to write or verify the lock
    Step 7  step7/           sealed; only run_step7.py imports it (docs/experiment.md 3.2)
            step7_run        command for the locked score runner
    Step 8  step8_analysis   summary statistics from saved scores
            step8_run        command for the analysis and figure
    Step 9  step9_verdict    the verdict table, locked
            step9_run        command to apply the verdict table
"""
