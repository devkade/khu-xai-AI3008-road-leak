"""Feedback runs (docs/feedback-runs.md): other fill methods and ROAR retraining, on runs already past delta-lock.

Inside step7/ because a fill of the shortcut image is an actual imputation (docs/experiment.md 3.2 item 1). Only
`run_feedback.py` imports this package, and it verifies the source run's delta-lock first.
"""
