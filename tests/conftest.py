import numpy as np
import pytest

from roadleak import watermark
from roadleak.imputation import ImagePair


@pytest.fixture(autouse=True)
def _restore_numpy_global_rng():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def make_pairs(n=3, size=12, alpha=0.5, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        x = rng.random((3, 32, 32)) * 0.6 + 0.2
        out.append(ImagePair(id=i, label=3, clean=x, shortcut=watermark.apply(x, size, alpha)))
    return out


@pytest.fixture
def pairs():
    return make_pairs()


@pytest.fixture
def predict():
    w = np.random.default_rng(1).standard_normal((3, 10))

    def fn(batch):
        logits = batch.astype(np.float64).mean((2, 3)) @ w
        e = np.exp(logits - logits.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True)).astype(np.float32)

    return fn
