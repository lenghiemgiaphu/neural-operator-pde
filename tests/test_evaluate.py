"""Evaluation checked against toy dynamics with a known answer."""
import torch

from nopde.evaluate import evaluate_lag, predict, rollout

COMMON = dict(dt_save=1.0, resolution=8, batch_size=4, device="cpu")


class Shift(torch.nn.Module):
    """u(t + delta) = u(t) + delta, which is exact for the data below."""

    ndim = 1

    def forward(self, u, nu, delta):
        self.seen = u
        return u + delta[:, None]


def linear_data(n_traj=3, n_snap=6, n=8):
    return torch.arange(1.0, n_snap + 1)[None, :, None].repeat(n_traj, 1, n), torch.ones(n_traj)


def test_exact_model_has_zero_error_at_every_start():
    u, nu = linear_data()
    err = evaluate_lag(Shift(), u, nu, lag=2, **COMMON)
    assert err.shape == (4,)  # 6 snapshots leave 4 starts for lag 2
    torch.testing.assert_close(err, torch.zeros(4))


def test_persistence_error_per_start_time():
    u, nu = linear_data()
    err = evaluate_lag(None, u, nu, lag=2, **COMMON)
    torch.testing.assert_close(err, 2 / (torch.arange(4.0) + 3))


def test_resample_mode_feeds_point_values_like_training():
    model, u = Shift(), torch.randn(2, 32)
    out = predict(model, u, torch.ones(2), torch.zeros(2), train_resolution=16)
    assert torch.equal(model.seen, u[:, ::2])
    assert out.shape == u.shape


def test_rollout_is_autoregressive():
    out = rollout(Shift(), torch.zeros(2, 8), torch.ones(2), step_delta=0.5, n_steps=3)
    torch.testing.assert_close(out[0, :, 0], torch.tensor([0.0, 0.5, 1.0, 1.5]))
