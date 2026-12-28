"""Common wrapper so every backbone gets identical inputs and output form.

    u(t + delta) = G(u(t), nu, delta)

With ``hard_ic`` the output is u(t) + delta * net(...), which satisfies the
initial condition exactly.
"""
import math

import torch
from torch import nn

from .baselines import CNN, UNet
from .fno import FNO


class SolutionOperator(nn.Module):
    def __init__(self, backbone, ndim, use_grid, hard_ic, nu_range):
        super().__init__()
        self.backbone, self.ndim = backbone, ndim
        self.use_grid, self.hard_ic = use_grid, hard_ic
        low, high = math.log(nu_range[0]), math.log(nu_range[1])
        self.nu_center = 0.5 * (low + high)
        self.nu_half_width = max(0.5 * (high - low), 1e-6)

    def forward(self, u, nu, delta):
        """u: (B, *grid), nu: (B,), delta: (B,) -> (B, *grid)."""
        batch, spatial = u.shape[0], u.shape[1:]
        view = (batch,) + (1,) * self.ndim
        nu_scaled = (torch.log(nu) - self.nu_center) / self.nu_half_width
        channels = [u, nu_scaled.view(view).expand_as(u), delta.view(view).expand_as(u)]
        if self.use_grid:
            # sin/cos keeps the coordinate features periodic.
            for axis, n in enumerate(spatial):
                theta = 2 * math.pi * torch.arange(n, device=u.device, dtype=u.dtype) / n
                shape = [1] * (self.ndim + 1)
                shape[axis + 1] = n
                for fn in (torch.sin, torch.cos):
                    channels.append(fn(theta).view(shape).expand_as(u))
        out = self.backbone(torch.stack(channels, dim=1)).squeeze(1)
        return u + delta.view(view) * out if self.hard_ic else out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _build(m: dict, ndim: int, width: int, nu_range) -> SolutionOperator:
    in_channels = 3 + (2 * ndim if m["use_grid"] else 0)
    if m["name"] == "fno":
        net = FNO(ndim, in_channels, width, m["modes"], m["n_layers"])
    elif m["name"] == "cnn":
        net = CNN(ndim, in_channels, width, m["n_layers"], m["kernel_size"],
                  m["dilations"])
    elif m["name"] == "unet":
        net = UNet(ndim, in_channels, width, m["depth"])
    else:
        raise ValueError(f"unknown model: {m['name']}")
    return SolutionOperator(net, ndim, m["use_grid"], m["hard_ic"], nu_range)


def build_model(cfg: dict) -> SolutionOperator:
    m = cfg["model"]
    ndim = {"burgers": 1, "navier_stokes": 2}[cfg["pde"]]
    nu_range = cfg["data"]["nu_train"]
    width = m["width"]
    target = m["match_params"]
    if target > 0:
        with torch.random.fork_rng(), torch.device("meta"):
            best_gap = float("inf")
            for candidate in range(2, 513):
                size = count_parameters(_build(m, ndim, candidate, nu_range))
                if abs(size - target) < best_gap:
                    best_gap, width = abs(size - target), candidate
                if size > target:
                    break
    return _build(m, ndim, width, nu_range)
