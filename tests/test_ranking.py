import numpy as np
import pytest
import torch

from roadleak import ranking


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
        self.act = torch.nn.ReLU()
        self.fc = torch.nn.Linear(4, 10)

    def forward(self, x):
        return self.fc(self.act(self.conv(x)).mean((2, 3)))


@pytest.mark.parametrize("method", ["integrated_gradients", "guided_backprop", "saliency", "grad_cam"])
def test_map_shape_and_determinism(method):
    torch.manual_seed(0)
    net = Net()
    x = torch.rand(2, 3, 32, 32)
    y = torch.tensor([1, 2])
    kw = {"layer": net.conv} if method == "grad_cam" else {}
    a = ranking.attribution_maps(net, x, y, method, **kw)
    assert a.shape == (2, 1024) and np.isfinite(a).all()
    assert np.array_equal(a, ranking.attribution_maps(net, x, y, method, **kw))


def test_random_ranking_is_seeded():
    assert np.array_equal(ranking.random_ranking(2, 1024, 0), ranking.random_ranking(2, 1024, 0))
    assert not np.array_equal(ranking.random_ranking(2, 1024, 0), ranking.random_ranking(2, 1024, 1))
