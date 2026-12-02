"""Real Fourier coefficient groups with a DWT-shaped analysis/synthesis API.

The orthonormal rFFT is packed as DC, sqrt(2)*Re/Im pairs in increasing
frequency, then Nyquist. No phase is discarded and the packing preserves
energy. Dyadic splits produce real tensors for the existing fusion modules.
At a group boundary a sine/cosine pair can be split; these are ordered
Fourier coefficient groups, not ideal band-pass filters.
"""

import math

import torch
from torch import nn


class FFT1DForward(nn.Module):
    """Return (lowest group, [finest/highest group, ..., coarsest group])."""

    def __init__(self, J=1):
        super().__init__()
        if not isinstance(J, int) or J < 1:
            raise ValueError("J must be a positive integer")
        self.J = J

    def forward(self, x):
        length = x.shape[-1]
        if length < 2**self.J or length % 2**self.J:
            raise ValueError(f"FFT input length {length} must be divisible by 2**J={2**self.J}")
        # CPU FFT and non-power-of-two CUDA FFT need float32 or float64.
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        spectrum = torch.fft.rfft(work, dim=-1, norm="ortho")
        interior = torch.view_as_real(spectrum[..., 1:-1]).flatten(-2) * math.sqrt(2.0)
        packed = torch.cat((spectrum[..., :1].real, interior, spectrum[..., -1:].real), dim=-1)
        packed = packed.to(dtype=x.dtype)

        low = packed[..., : length // 2**self.J]
        details = [
            packed[..., length // 2**level : length // 2**(level - 1)]
            for level in range(1, self.J + 1)
        ]
        return low, details


class FFT1DInverse(nn.Module):
    """Rebuild a real embedding from ordered real Fourier coefficient groups."""

    def forward(self, coeffs):
        low, details = coeffs
        if not details:
            raise ValueError("FFT inverse requires at least one detail group")
        length = details[0].shape[-1] * 2
        levels = len(details)
        if length % 2**levels or low.shape[-1] != length // 2**levels:
            raise ValueError("Incompatible low/detail lengths for FFT inverse")
        for level, detail in enumerate(details, start=1):
            if detail.shape[:-1] != low.shape[:-1] or detail.shape[-1] != length // 2**level:
                raise ValueError("Incompatible detail shape for FFT inverse")

        packed = torch.cat([low] + list(reversed(details)), dim=-1)
        work = packed.float() if packed.dtype in (torch.float16, torch.bfloat16) else packed
        pairs = work[..., 1:-1].reshape(*work.shape[:-1], -1, 2) / math.sqrt(2.0)
        interior = torch.complex(pairs[..., 0], pairs[..., 1])
        dc = torch.complex(work[..., :1], torch.zeros_like(work[..., :1]))
        nyquist = torch.complex(work[..., -1:], torch.zeros_like(work[..., -1:]))
        spectrum = torch.cat((dc, interior, nyquist), dim=-1)
        return torch.fft.irfft(spectrum, n=length, dim=-1, norm="ortho").to(dtype=low.dtype)
