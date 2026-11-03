import pytest

from roadleak import config


def test_undecided_value_raises_with_its_step(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("sigma: {value: 0.01, status: proposal, step: 0}\nalpha: {value: null, status: undecided, step: 3}\n")
    cfg = config.load(f)
    assert cfg["sigma"] == 0.01 and cfg.status("sigma") == "proposal"
    with pytest.raises(config.Undecided, match="Step 3"):
        cfg["alpha"]
