import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import hilbert


def _tone(sr: int, freq: float, ms: float) -> np.ndarray:
    return np.full(int(round(sr * ms / 1000.0)), freq, dtype=np.float32)


def make_sstv_martin1_segment(
    win_len: int, sr: int, rng: np.random.Generator, vis_prob: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (clean_audio, freq_hz) of length win_len.
    Mixes random Martin M1 scanlines (1200 Hz sync + 1500-2300 Hz video)
    with VIS=44 headers (1100/1200/1300/1900 Hz) so the net trains hard on both.
    """
    parts = []
    if rng.random() < vis_prob:
        parts.extend([
            _tone(sr, 1900.0, 300.0),
            _tone(sr, 1200.0, 10.0),
            _tone(sr, 1900.0, 300.0),
            _tone(sr, 1200.0, 30.0),
        ])
        # VIS = 44 (LSB first)
        for bit in [0, 0, 1, 1, 0, 1, 0]:
            parts.append(_tone(sr, 1100.0 if bit else 1300.0, 30.0))
        parts.append(_tone(sr, 1100.0, 30.0))  # Odd parity
        parts.append(_tone(sr, 1200.0, 30.0))  # Stop

    # Append enough random scanlines to exceed win_len
    ch_n = int(round(sr * 146.432 / 1000.0))
    total = sum(len(p) for p in parts)
    while total < win_len + 1024:
        g_hz = (1500.0 + rng.uniform(0.0, 1.0, size=ch_n) * 800.0).astype(np.float32)
        b_hz = (1500.0 + rng.uniform(0.0, 1.0, size=ch_n) * 800.0).astype(np.float32)
        r_hz = (1500.0 + rng.uniform(0.0, 1.0, size=ch_n) * 800.0).astype(np.float32)
        # Smooth slightly to mimic real image rows instead of pure white noise video
        k = np.ones(int(rng.integers(5, 25)), dtype=np.float32)
        k /= k.sum()
        g_hz = np.convolve(g_hz, k, mode="same")
        b_hz = np.convolve(b_hz, k, mode="same")
        r_hz = np.convolve(r_hz, k, mode="same")

        line = [
            _tone(sr, 1200.0, 4.862), _tone(sr, 1500.0, 0.572),
            g_hz, _tone(sr, 1500.0, 0.572),
            b_hz, _tone(sr, 1500.0, 0.572),
            r_hz, _tone(sr, 1500.0, 0.572),
        ]
        parts.extend(line)
        total += sum(len(p) for p in line)

    freqs = np.concatenate(parts)
    if len(freqs) > win_len:
        start = int(rng.integers(0, len(freqs) - win_len))
        freqs = freqs[start:start + win_len]

    phase = float(rng.uniform(0.0, 2.0 * np.pi)) + 2.0 * np.pi * np.cumsum(freqs) / sr
    clean = (0.9 * np.sin(phase)).astype(np.float32)
    return clean, freqs.astype(np.float32)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 7, d: int = 1):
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


class SSTVPreFilterNet(nn.Module):
    """1D U-Net returning (freq_norm, gate_logit) for SSTV FM resynthesis."""

    def __init__(self, in_ch: int = 3, base_ch: int = 48):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base_ch, k=7)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, k=7)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, k=5)
        self.bot = ConvBlock(base_ch * 4, base_ch * 4, k=5, d=2)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 2, k=5)
        self.dec2 = ConvBlock(base_ch * 4, base_ch, k=7)
        self.dec1 = ConvBlock(base_ch * 2, base_ch, k=7)

        self.freq_head = nn.Conv1d(base_ch, 1, kernel_size=1)
        self.gate_head = nn.Conv1d(base_ch, 1, kernel_size=1)

    def forward(self, iq_amp: torch.Tensor):
        e1 = self.enc1(iq_amp)
        e2 = self.enc2(F.avg_pool1d(e1, 2))
        e3 = self.enc3(F.avg_pool1d(e2, 2))
        b = self.bot(F.avg_pool1d(e3, 2))

        d3 = F.interpolate(b, size=e3.shape[-1], mode="linear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, size=e2.shape[-1], mode="linear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-1], mode="linear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        # Sigmoid clamps normalized frequency to [0, 1] -> [FREQ_MIN, FREQ_MAX]
        return torch.sigmoid(self.freq_head(d1)), self.gate_head(d1)
