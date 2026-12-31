import math
from pathlib import Path

import numpy as np
import pytest
import torch

from nopde.data.shift import SHIFT_STREAMS, condition_jobs, generate_shift, load_shift
from nopde.indicator import (auroc, error_bounds, error_ratio, relative_defect, relative_residual,
                             risk_coverage, roughness, shared_error, spearman,
                             step_doubling)
from nopde.solvers.navier_stokes import velocity


def exact(u, nu, delta):
    """Heat semigroup on [0, 2 pi): exact, so the defect must vanish."""
    k = torch.arange(u.shape[-1] // 2 + 1, dtype=u.dtype)
    decay = torch.exp(-nu[:, None] * k**2 * delta[:, None])
    return torch.fft.irfft(decay * torch.fft.rfft(u), n=u.shape[-1])


def batch(n=6):
    gen = torch.Generator().manual_seed(0)
    u = torch.randn(n, 32, generator=gen, dtype=torch.float64)
    return u, torch.full((n,), 0.1, dtype=u.dtype), torch.full((n,), 0.5, dtype=u.dtype)


def test_exact_semigroup_has_zero_defect():
    assert step_doubling(exact, *batch())[2].max() < 1e-12


def test_defect_of_known_error():
    # G(u, d) = u (1 + d): direct 1 + d, composed (1 + d/2)^2, so D = d^2 / 4 * ||u||.
    u, nu, delta = batch()
    direct, composed, d = step_doubling(lambda u, nu, d: u * (1 + d[:, None]), u, nu, delta)
    torch.testing.assert_close(d, delta**2 / 4 * u.norm(dim=1))
    torch.testing.assert_close(relative_defect(direct, composed), delta**2 / 4 / (1 + delta / 2) ** 2,
                               rtol=1e-6, atol=0)


def test_consistent_but_wrong_model_is_a_blind_spot():
    u, nu, delta = batch()
    wrong = lambda u, nu, d: exact(u, 3 * nu, d)  # a semigroup, with the wrong viscosity
    direct, composed, d = step_doubling(wrong, u, nu, delta)
    target = exact(u, nu, delta)
    assert d.max() < 1e-12 and (direct - target).norm(dim=1).min() > 1e-2
    torch.testing.assert_close(error_ratio(direct, composed, target), torch.ones(6, dtype=u.dtype))


def test_bounds_contain_the_error():
    gen = torch.Generator().manual_seed(1)
    target, a, b = torch.randn(3, 500, 16, generator=gen, dtype=torch.float64)
    direct, composed = target + a, target + 0.4 * b
    e1, r = a.norm(dim=1), error_ratio(direct, composed, target)
    d = (direct - composed).norm(dim=1)
    low, high = error_bounds(d, r)
    assert (low <= e1 * (1 + 1e-12)).all() and (e1 <= high * (1 + 1e-12)).all()
    assert (torch.maximum(e1, r * e1) >= d / 2).all()
    assert math.isinf(error_bounds(d[:1], 1.0)[1].item())


def test_shared_error_bounds_the_direct_error():
    torch.manual_seed(3)
    target = torch.randn(200, 16, dtype=torch.float64)
    common = torch.randn_like(target)
    direct = target + common + 0.3 * torch.randn_like(target)
    composed = target + 0.8 * common + 0.3 * torch.randn_like(target)
    phi = shared_error(direct, composed, target)
    e1, defect = (direct - target).norm(dim=1), (direct - composed).norm(dim=1)
    assert (defect >= (1 - phi).abs() * e1 - 1e-12).all()
    assert (phi <= error_ratio(direct, composed, target) + 1e-12).all()
    torch.testing.assert_close(shared_error(direct, direct, target), torch.ones(200).double())
    torch.testing.assert_close(shared_error(direct, target, target), torch.zeros(200).double())


def test_auroc_and_spearman():
    bad = torch.tensor([0, 0, 1, 1])
    assert auroc(torch.tensor([1.0, 2.0, 3.0, 4.0]), bad) == 1.0
    assert auroc(torch.tensor([4.0, 3.0, 2.0, 1.0]), bad) == 0.0
    assert auroc(torch.ones(4), bad) == 0.5
    assert auroc(torch.tensor([1.0, 3.0, 2.0, 4.0]), bad) == 0.75
    with pytest.raises(ValueError):
        auroc(torch.ones(4), torch.ones(4))
    x = torch.tensor([0.1, 5.0, 2.0, 9.0])
    assert spearman(x, x**3) == pytest.approx(1.0) and spearman(x, -x) == pytest.approx(-1.0)


def test_risk_coverage_is_mean_error_of_kept_samples():
    curve = risk_coverage(torch.tensor([3.0, 1.0, 2.0]), torch.tensor([9.0, 1.0, 2.0]))
    torch.testing.assert_close(curve, torch.tensor([1.0, 1.5, 4.0], dtype=torch.float64))


def test_residual_is_zero_for_an_exact_operator_and_grows_with_the_error():
    # Navier-Stokes Taylor-Green vortex: advection vanishes, w decays like exp(-2 nu t).
    x = torch.arange(32, dtype=torch.float64) * 2 * math.pi / 32
    w = (torch.cos(x)[:, None] * torch.cos(x)[None])[None]
    nu, delta = torch.tensor([0.1], dtype=x.dtype), torch.tensor([0.5], dtype=x.dtype)

    def decay(factor):
        return lambda w, nu, d: w * torch.exp(-2 * factor * nu * d)[:, None, None]

    kwargs = dict(pde="navier_stokes", length=2 * math.pi, n=64)
    res = [relative_residual(decay(f), w, nu, delta, **kwargs).item() for f in (1.0, 1.1, 1.5)]
    assert res[0] < 1e-12 < 0.05 < res[1] < res[2]


def test_roughness_is_the_squared_mode_number():
    x = torch.arange(32) * 2 * math.pi / 32
    torch.testing.assert_close(roughness(torch.sin(3 * x)[None]), torch.tensor([9.0]))
    plane = torch.sin(2 * x[:, None] + 5 * x[None])[None]
    torch.testing.assert_close(roughness(plane), torch.tensor([29.0]))


@pytest.mark.parametrize("name", ["burgers", "ns"])
def test_shift_files_are_valid_and_streams_are_independent(name):
    spec = load_shift(Path(__file__).parents[1] / f"configs/shift_{name}.yaml")
    spec["count"] = 3
    assert all(lag % 2 == 0 for lag in spec["lags"])
    draws = [condition_jobs(spec, split, i)[0][0][1] for split in SHIFT_STREAMS for i in (0, 1)]
    grid = min(d.shape[-1] for d in draws)
    flat = np.stack([d.reshape(3, -1)[0, :grid] for d in draws])
    assert np.unique(flat.round(6), axis=0).shape[0] == 4


def test_navier_stokes_time_step_is_stable_for_every_initial_field():
    # Regression: dt = 0.01 on the 256 grid blew up for nu_5e-4 (max |u| + |v| = 3.85).
    spec = load_shift(Path(__file__).parents[1] / "configs/shift_ns.yaml")
    for i in range(len(spec["conditions"])):
        for cfg, ic, _ in condition_jobs(spec, "dev_shift", i)[0]:
            d = cfg["data"]
            u, v = velocity(ic, d["length"])
            assert d["n_fine"] / 3 * (abs(u) + abs(v)).max() * d["dt"] < 2.8


def test_generate_shift_keeps_the_requested_snapshots(tmp_path):
    spec = load_shift(Path(__file__).parents[1] / "configs/shift_burgers.yaml")
    spec.update(count=2, lags=[2], dir=str(tmp_path), conditions=spec["conditions"][:2])
    spec["cfg"]["data"].update(n_fine=256, n_store=64, dt=0.01)
    with np.load(generate_shift(spec, "dev_shift")) as f:
        u, nu = f["u"], f["nu"]
    assert u.shape == (2, 2, 2, 64) and nu.shape == (2, 2)
    np.testing.assert_allclose(nu[1], 0.035, rtol=1e-6)
    from nopde.solvers.burgers import solve_burgers
    job = condition_jobs(spec, "dev_shift", 1)[0][0]
    again = solve_burgers(job[1], job[2], length=2 * math.pi, dt=0.01, dt_save=0.2, n_snapshots=2)
    np.testing.assert_allclose(u[1], again[..., ::4], atol=1e-6)
    generate_shift(spec, "dev_shift")  # unchanged spec: nothing to do
    spec["count"] = 3
    with pytest.raises(RuntimeError):
        generate_shift(spec, "dev_shift")


def test_verdicts_follow_the_fixed_criteria():
    """The parser must pick the right columns, and one number past a limit must flip its claim."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    from verdicts import verdicts
    texts = [(root / f"results/indicator/dev_shift_{k}.md").read_text(encoding="utf-8")
             for k in ("main", "ratio", "width", "failure")]
    met = {row[0].split()[0]: row[3] for row in verdicts(*texts)}
    assert met == {"H1": True, "H2": False, "H3": False, "H4": True,
                   "F2": True, "F3": True, "F4": True}
    changes = {"H1": (0, "| 0.994 |", "| 0.940 |"), "H4": (0, "| 0.98 [", "| 0.79 ["),
               "F2": (3, "0.359]", "0.500]"), "F3": (3, "-0.036 [", "-0.051 ["),
               "F4": (3, "-0.78 [", "-0.49 [")}
    for claim, (i, old, new) in changes.items():
        assert old in texts[i]
        changed = [t.replace(old, new, 1) if j == i else t for j, t in enumerate(texts)]
        assert not {r[0].split()[0]: r[3] for r in verdicts(*changed)}[claim], claim
