import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_psk31_signal(
    n_samples: int,
    sr: int = 12000,
    center_hz: float | None = None,
    baud: float = 31.25,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Synthesizes a clean cosine-shaped BPSK31 audio signal (31.25 baud).
    Phase reversals occur at symbol boundaries using a raised-cosine envelope.
    """
    if rng is None:
        rng = np.random.default_rng()
    if center_hz is None:
        center_hz = float(rng.uniform(900.0, 2100.0))

    spb = int(round(sr / baud))  # 384 samples/symbol at 12 kHz
    n_syms = (n_samples // spb) + 3

    # Build bipolar (+1 / -1) symbol stream with phase flips on 0 bits (Varicode style)
    bits = rng.integers(0, 2, size=n_syms)
    symbols = np.empty(n_syms, dtype=np.float32)
    state = 1.0
    for i, b in enumerate(bits):
        if b == 0:
            state = -state
        symbols[i] = state

    # Smooth cosine-shaped transitions between +1 and -1
    env = np.empty(n_syms * spb, dtype=np.float32)
    half = np.cos(np.linspace(0.0, np.pi, spb, dtype=np.float32))
    for i in range(n_syms):
        s_prev = symbols[i - 1] if i > 0 else symbols[i]
        s_curr = symbols[i]
        start = i * spb
        if s_prev == s_curr:
            env[start:start + spb] = s_curr
        else:
            env[start:start + spb] = s_curr * (-half)

    start_off = int(rng.integers(0, spb))
    env = env[start_off:start_off + n_samples]

    t = np.arange(n_samples, dtype=np.float32) / sr
    phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
    carrier = np.sin(2.0 * np.pi * center_hz * t + phi0).astype(np.float32)
    return (0.85 * env * carrier).astype(np.float32)


class WaveConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 9, d: int = 1):
        super().__init__()
        pad = (k - 1) * d // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=pad, dilation=d),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=k, padding=pad, dilation=d),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WaveformDenoiserNet(nn.Module):
    """Residual 1D U-Net predicting clean PSK31 audio waveform directly."""

    def __init__(self, base_ch: int = 48):
        super().__init__()
        self.enc1 = WaveConvBlock(1, base_ch, k=9)
        self.enc2 = WaveConvBlock(base_ch, base_ch * 2, k=7)
        self.enc3 = WaveConvBlock(base_ch * 2, base_ch * 4, k=5)
        self.bot = WaveConvBlock(base_ch * 4, base_ch * 4, k=5, d=2)

        self.dec3 = WaveConvBlock(base_ch * 8, base_ch * 2, k=5)
        self.dec2 = WaveConvBlock(base_ch * 4, base_ch, k=7)
        self.dec1 = WaveConvBlock(base_ch * 2, base_ch, k=9)

        self.out_head = nn.Conv1d(base_ch, 1, kernel_size=1)

    def forward(self, noisy_wav: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(noisy_wav)
        e2 = self.enc2(F.avg_pool1d(e1, 2))
        e3 = self.enc3(F.avg_pool1d(e2, 2))
        b = self.bot(F.avg_pool1d(e3, 2))

        d3 = F.interpolate(b, size=e3.shape[-1], mode="linear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, size=e2.shape[-1], mode="linear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-1], mode="linear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return torch.tanh(self.out_head(d1))
