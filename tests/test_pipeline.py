from pathlib import Path

import numpy as np
import pytest
import torch

from nopde.data.dataset import load_split, pair_batches
from nopde.data.generate import generate_all, make_split
from nopde.evaluate import rollout
from nopde.models.operator import build_model
from nopde.train import train
from nopde.utils.config import load_config

SMOKE = Path(__file__).parents[1] / "configs" / "smoke.yaml"


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    c = load_config(SMOKE, [f"data.dir={out / 'smoke'}"])
    generate_all(c)
    return c


def test_config_rejects_unknown_keys():
    with pytest.raises(KeyError):
        load_config(None, ["train.learning_rate=1"])
    assert load_config(None, ["train.lr=1e-4"])["train"]["lr"] == 1e-4


def test_data_is_deterministic_and_splits_differ(cfg):
    u, _ = load_split(cfg["data"]["dir"], "val")
    np.testing.assert_array_equal(make_split(cfg, "val")["u"], u.numpy())
    test, _ = load_split(cfg["data"]["dir"], "test")
    assert not torch.equal(u, test)


def test_pairs_are_consistent():
    u = torch.arange(6.0).repeat(3, 1)[..., None]  # value == time index
    for u_in, u_out, _, delta in pair_batches(
            u, torch.ones(3), dt_save=0.5, max_lag=3, pairs_per_traj=4,
            batch_size=5, seed=0, epoch=0):
        torch.testing.assert_close((u_out - u_in)[:, 0] * 0.5, delta)


@pytest.mark.parametrize("physics", [0.0, 0.1])
def test_training_learns_and_resumes_exactly(cfg, tmp_path, physics):
    c = {**cfg, "train": {**cfg["train"], "physics_weight": physics}}
    full = train(c, tmp_path / "full")
    train(c, tmp_path / "split", stop_after_epoch=2)
    split = train(c, tmp_path / "split")
    key = "train_data"
    assert full["history"][-1][key] < full["history"][0][key]
    assert split["history"][-1]["val_rel_l2"] == pytest.approx(
        full["history"][-1]["val_rel_l2"], rel=1e-6)
    assert {r["mode"] for r in full["test"]} == {"native", "persistence", "resample"}


def test_stale_data_is_refused(cfg, tmp_path):
    other = {**cfg, "data": {**cfg["data"], "dt_save": 0.2}}
    with pytest.raises(RuntimeError):
        train(other, tmp_path / "stale")


def test_rollout_starts_at_initial_state():
    model = build_model(cfg_small := load_config(SMOKE))
    u0 = torch.randn(2, cfg_small["train"]["resolution"])
    out = rollout(model, u0, torch.full((2,), 0.1), step_delta=0.1, n_steps=3)
    assert out.shape == (2, 4, u0.shape[-1])
    torch.testing.assert_close(out[:, 0], u0)
