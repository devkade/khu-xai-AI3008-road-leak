"""Token that proves the delta-lock checks passed (docs/experiment.md 3.2).

Only `roadleak.step7.lock.verify_delta_lock` issues one. `scoring.cells.score_cells` demands it for any imputation other than the
counterfactual imputation, so a notebook cannot score an actual imputation by accident. This stops accidents, not intent.
"""

_TOKEN = object()


class DeltaLockClearance:
    def __init__(self, token: object, tag: str, sha: str):
        if token is not _TOKEN:
            raise TypeError("DeltaLockClearance is issued by roadleak.step7.lock.verify_delta_lock only")
        self.tag = tag
        self.sha = sha


def _issue(tag: str, sha: str) -> DeltaLockClearance:
    return DeltaLockClearance(_TOKEN, tag, sha)
