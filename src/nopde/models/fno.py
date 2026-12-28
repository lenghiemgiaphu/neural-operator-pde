"""Fourier Neural Operator backbone: (B, C_in, *grid) -> (B, 1, *grid)."""
from torch import nn
from torch.nn import functional as F

from .spectral_conv import SpectralConv1d, SpectralConv2d


class FNO(nn.Module):
    def __init__(self, ndim: int, in_channels: int, width: int, modes: int, n_layers: int):
        super().__init__()
        conv = {1: nn.Conv1d, 2: nn.Conv2d}[ndim]
        spectral = {1: SpectralConv1d, 2: SpectralConv2d}[ndim]
        self.lift = conv(in_channels, width, 1)
        self.spectral = nn.ModuleList(spectral(width, width, modes) for _ in range(n_layers))
        self.local = nn.ModuleList(conv(width, width, 1) for _ in range(n_layers))
        self.project = nn.Sequential(conv(width, 2 * width, 1), nn.GELU(), conv(2 * width, 1, 1))

    def forward(self, x):
        x = self.lift(x)
        for i, (spec, local) in enumerate(zip(self.spectral, self.local)):
            x = spec(x) + local(x)
            if i < len(self.spectral) - 1:
                x = F.gelu(x)
        return self.project(x)
