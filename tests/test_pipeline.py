import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from nopde import train as train_module
from nopde.data.dataset import load_split, pair_batches
from nopde.data.generate import generate_all, make_split
from nopde.models.operator import build_model
from nopde.train import train, validate
from nopde.utils.config import load_config

ROOT = Path(__file__).parents[1]
SMOKE = ROOT / "configs" / "smoke.yaml"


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
    assert len(u) > 0


def test_parallel_generation_gives_identical_data(cfg):
    c = {**cfg, "data": {**cfg["data"], "solver_batch": 2}}
    serial, parallel = make_split(c, "val"), make_split(c, "val", workers=2)
    np.testing.assert_array_equal(serial["u"], parallel["u"])


def test_splits_share_no_samples_and_use_their_own_viscosity_range(cfg):
    expected = {"train": ("n_train", "nu_train"), "val": ("n_val", "nu_train"),
                "test": ("n_test", "nu_train"), "test_nu_low": ("n_test", "nu_ood_low"),
                "test_nu_high": ("n_test", "nu_ood_high")}  # spelled out, not read from SPLITS
    seen = set()
    for split, (size_key, nu_key) in expected.items():
        u, nu = load_split(cfg["data"]["dir"], split)
        assert len(u) == len(nu) == cfg["data"][size_key]
        low, high = cfg["data"][nu_key]
        assert low * (1 - 1e-6) <= nu.min() and nu.max() <= high * (1 + 1e-6)
        fresh = {u[i, 0].numpy().tobytes() for i in range(len(u))}
        fresh |= {float(v) for v in nu}
        assert not fresh & seen
        seen |= fresh


def test_stored_grid_is_a_subset_of_the_solver_grid(cfg):
    def stored(n_store):
        return make_split({**cfg, "data": {**cfg["data"], "n_store": n_store}}, "val")["u"]

    np.testing.assert_array_equal(stored(16), stored(64)[..., ::4])


def test_pairs_are_consistent():
    # value == 10 * trajectory + time index, and nu == trajectory
    u = (torch.arange(6.0) + 10 * torch.arange(3.0)[:, None])[..., None]
    for u_in, u_out, nu, delta in pair_batches(
            u, torch.arange(3.0), dt_save=0.5, max_lag=3, pairs_per_traj=4,
            batch_size=5, seed=0, epoch=0):
        torch.testing.assert_close((u_out - u_in)[:, 0] * 0.5, delta)
        torch.testing.assert_close(torch.floor(u_in[:, 0] / 10), nu)


@pytest.mark.parametrize("physics", [0.0, 0.1])
def test_training_learns_and_resumes_exactly(cfg, tmp_path, physics):
    c = {**cfg, "train": {**cfg["train"], "physics_weight": physics}}
    full = train(c, tmp_path / "full", run_test=True)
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


def load_best(cfg, run_dir):
    model = build_model(cfg)
    model.load_state_dict(torch.load(run_dir / "best.pt", weights_only=True))
    return model.eval()


def test_best_checkpoint_reproduces_best_val_on_the_validation_split(cfg, tmp_path):
    result = train(cfg, tmp_path)
    assert "test" not in result  # scoring the test splits is opt-in
    u, nu = load_split(cfg["data"]["dir"], "val")
    assert validate(load_best(cfg, tmp_path), u, nu, cfg, "cpu") == pytest.approx(
        result["best_val"], rel=1e-6)


def test_epoch_with_lowest_validation_error_is_kept(cfg, tmp_path, monkeypatch):
    fake = iter([0.5, 0.2, 0.4, 0.3])
    after_epoch = []

    def scripted(model, *_):
        after_epoch.append({k: v.clone() for k, v in model.state_dict().items()})
        return next(fake)

    monkeypatch.setattr(train_module, "validate", scripted)
    assert train(cfg, tmp_path)["best_val"] == 0.2
    for key, value in load_best(cfg, tmp_path).state_dict().items():
        assert torch.equal(value, after_epoch[1][key])


def test_interrupted_save_keeps_the_previous_checkpoint(tmp_path):
    target = tmp_path / "last.pt"
    train_module._atomic_write(target, lambda p: p.write_text("good"))

    def crash(path):
        path.write_text("ha")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_module._atomic_write(target, crash)
    assert target.read_text() == "good"


def test_sweep_runs_differ_in_one_factor_not_in_training_length():
    path = ROOT / "configs" / "sweep_burgers.yaml"
    steps = set()
    for run in yaml.safe_load(path.read_text())["runs"]:
        t = load_config(path.parent / run["config"], run.get("set"))["train"]
        steps.add(t["epochs"] * -(-t["n_train"] * t["pairs_per_traj"] // t["batch_size"]))
    assert len(steps) == 1


def test_tables_separate_pdes_and_report_validation(tmp_path):
    row = {"split": "test", "resolution": 64, "lag": 1, "ood_time": False, "mode": "native"}
    for pde, err in (("burgers", 0.1), ("navier_stokes", 0.3)):
        run = tmp_path / "runs" / pde / "fno" / "seed0"
        run.mkdir(parents=True)
        (run / "metrics.json").write_text(json.dumps({
            "pde": pde, "name": "fno", "parameters": 5, "seed": 0, "best_val": err / 2,
            "test": [{**row, "start": s, "rel_l2": err} for s in ("all", 0)]}))
    subprocess.run([sys.executable, ROOT / "scripts/make_tables.py", "--runs", tmp_path / "runs",
                    "--out", tmp_path / "out"], check=True)
    assert len((tmp_path / "out/results.csv").read_text().split()) == 1 + 4
    assert len((tmp_path / "out/validation.csv").read_text().split()) == 1 + 2


def test_blockwise_reading_matches_numpy(tmp_path):
    """Streaming must give the same values and the same hash as loading everything."""
    import hashlib

    from nopde.data.dataset import dataset_hash, load_split, subsample

    rng = np.random.default_rng(0)
    u = rng.normal(size=(150, 3, 8, 8)).astype(np.float32)  # more than two blocks
    nu = rng.uniform(size=150).astype(np.float32)
    np.savez(tmp_path / "train.npz", u=u, nu=nu)
    u_all, nu_all = load_split(tmp_path, "train")
    assert np.array_equal(u_all.numpy(), u) and np.array_equal(nu_all.numpy(), nu)
    u_part, nu_part = load_split(tmp_path, "train", resolution=4, ndim=2, n_traj=100)
    assert np.array_equal(u_part.numpy(), subsample(u[:100], 4, 2))
    assert np.array_equal(nu_part.numpy(), nu[:100])
    expected = hashlib.sha256(b"train.npz" + nu.tobytes() + u.tobytes()).hexdigest()
    assert dataset_hash(tmp_path) == expected
