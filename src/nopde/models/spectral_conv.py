"""Spectral convolutions: a learned linear map on the lowest Fourier modes.

Weights are stored as real tensors with a trailing dimension of size 2, so
``numel()`` counts real degrees of freedom (needed for fair parameter matching).
``norm="forward"`` makes coefficients independent of the grid size.
"""
import torch
from torch import nn


def _weights(*shape, scale):
    return nn.Parameter(scale * torch.rand(*shape, 2))


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.out_channels, self.modes = out_channels, modes
        self.weight = _weights(in_channels, out_channels, modes,
                               scale=1 / (in_channels * out_channels))

    def forward(self, x):  # (B, C, N)
        n, m = x.shape[-1], self.modes
        if m > n // 2:
            raise ValueError(f"modes={m} too large for grid size {n}")
        x_hat = torch.fft.rfft(x, norm="forward")
        low = torch.einsum("bix,iox->box", x_hat[..., :m], torch.view_as_complex(self.weight))
        pad = low.new_zeros(x.shape[0], self.out_channels, n // 2 + 1 - m)
        return torch.fft.irfft(torch.cat([low, pad], dim=-1), n=n, norm="forward")


class SpectralConv2d(nn.Module):
    """Keeps kx in [-modes, modes) and ky in [0, modes)."""

    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.out_channels, self.modes = out_channels, modes
        scale = 1 / (in_channels * out_channels)
        self.weight_pos = _weights(in_channels, out_channels, modes, modes, scale=scale)
        self.weight_neg = _weights(in_channels, out_channels, modes, modes, scale=scale)

    def forward(self, x):  # (B, C, N1, N2)
        n1, n2 = x.shape[-2:]
        m = self.modes
        if 2 * m >= n1 or m > n2 // 2:
            raise ValueError(f"modes={m} too large for grid {n1}x{n2}")
        x_hat = torch.fft.rfft2(x, norm="forward")

        def mix(block, weight):
            return torch.einsum("bixy,ioxy->boxy", block, torch.view_as_complex(weight))

        top = mix(x_hat[..., :m, :m], self.weight_pos)
        bottom = mix(x_hat[..., -m:, :m], self.weight_neg)
        middle = top.new_zeros(x.shape[0], self.out_channels, n1 - 2 * m, m)
        low = torch.cat([top, middle, bottom], dim=-2)
        pad = low.new_zeros(x.shape[0], self.out_channels, n1, n2 // 2 + 1 - m)
        return torch.fft.irfft2(torch.cat([low, pad], dim=-1), s=(n1, n2), norm="forward")
