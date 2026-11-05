"""T1: build an ActualImputation without a clearance. Must not type-check."""

from __future__ import annotations

import sys

sys.path.insert(0, "/tmp/rd/design-D3/scratch-repo/toy/src")

from roadleak_d.step7.imputations import ActualImputation

bad = ActualImputation(None, 1.0)
