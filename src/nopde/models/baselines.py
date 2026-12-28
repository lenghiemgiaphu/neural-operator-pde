"""Convolutional baselines with periodic padding.

No batch normalisation or dropout: the physics loss differentiates each sample
with respect to its own time horizon, which needs samples to be independent.
"""
import torch
from torch import nn
from torch.nn import functional as F


def _conv(ndim, c_in, c_out, kernel, dilation=1):
    cls = {1: nn.Conv1d, 2: nn.Conv2d}[ndim]
    return cls(c_in, c_out, kernel, padding=dilation * (kernel // 2),
               dilation=dilation, padding_mode="circular")


class CNN(nn.Module):
    """Residual CNN. Layer i uses ``dilations[i % len(dilations)]``.

    Reach on each side is (kernel_size // 2) * sum of dilations. It must cover the
    distance information travels in the longest horizon, about max|u| * delta.
    """

    def __init__(self, ndim: int, in_channels: int, width: int, n_layers: int,
                 kernel_size: int, dilations: list[int]):
        super().__init__()
        self.lift = _conv(ndim, in_channels, width, 1)
        self.blocks = nn.ModuleList(
            _conv(ndim, width, width, kernel_size, dilations[i % len(dilations)])
            for i in range(n_layers))
        self.project = _conv(ndim, width, 1, 1)

    def forward(self, x):
        x = self.lift(x)
        for block in self.blocks:
            x = x + F.gelu(block(x))
        return self.project(x)


class UNet(nn.Module):
    def __init__(self, ndim: int, in_channels: int, width: int, depth: int):
        super().__init__()
        self.ndim, self.depth = ndim, depth
        self.pool = F.avg_pool1d if ndim == 1 else F.avg_pool2d

        def block(c_in, c_out):
            return nn.Sequential(_conv(ndim, c_in, c_out, 3), nn.GELU(),
                                 _conv(ndim, c_out, c_out, 3), nn.GELU())

        chans = [width * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList(
            block(in_channels if i == 0 else chans[i - 1], chans[i]) for i in range(depth))
        self.bottom = block(chans[depth - 1], chans[depth])
        self.up = nn.ModuleList(
            block(chans[i + 1] + chans[i], chans[i]) for i in reversed(range(depth)))
        self.project = _conv(ndim, width, 1, 1)

    def forward(self, x):
        if any(n % 2**self.depth for n in x.shape[2:]):
            raise ValueError(f"grid must be divisible by {2**self.depth}")
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = self.pool(x, 2)
        x = self.bottom(x)
        for block, skip in zip(self.up, reversed(skips)):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = block(torch.cat([x, skip], dim=1))
        return self.project(x)
