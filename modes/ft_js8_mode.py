import numpy as np

# 7-symbol Costas sync arrays used by FT8 / JS8 and 4-symbol arrays for FT4 / FT2
FT8_COSTAS = [3, 1, 4, 0, 6, 5, 2]
FT4_COSTAS = [0, 1, 3, 2]


def _gfsk_modulate(tones: np.ndarray, sr: int, base_hz: float, spacing_hz: float, sym_sec: float) -> np.ndarray:
    """Smooth Gaussian-filtered continuous-phase FSK synthesizer."""
    sps = max(8, int(round(sr * sym_sec)))
    freqs = np.repeat(base_hz + tones.astype(np.float64) * spacing_hz, sps)
    # Gaussian pulse shaping kernel (~0.35 symbol width) for clean GFSK skirts
    k_len = max(5, (sps // 3) | 1)
    x = np.linspace(-2.0, 2.0, k_len)
    kern = np.exp(-0.5 * x * x)
    kern /= kern.sum()
    freqs = np.convolve(freqs, kern, mode="same")
    phase = 2.0 * np.pi * np.cumsum(freqs) / float(sr)
    wav = np.sin(phase).astype(np.float32)
    # Soft key-click ramp
    ramp = min(len(wav) // 10, max(16, int(sr * 0.008)))
    if ramp > 1:
        wav[:ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)
        wav[-ramp:] *= np.linspace(1.0, 0.0, ramp, dtype=np.float32)
    return wav


def make_ft8_js8_signal(
    win_len: int,
    sr: int = 12000,
    variant: str = "FT8",
    base_hz: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize realistic multi-signal FT8 or JS8 (Normal/Fast/Turbo/Slow) 8-GFSK audio."""
    rng = rng or np.random.default_rng()
    v = variant.upper()
    if "FAST" in v:
        spacing_hz, sym_sec = 10.0, 0.100
    elif "TURBO" in v:
        spacing_hz, sym_sec = 15.625, 0.064
    elif "SLOW" in v:
        spacing_hz, sym_sec = 3.125, 0.320
    else:
        spacing_hz, sym_sec = 6.25, 0.160

    n_syms = max(16, int(np.ceil((win_len / float(sr)) / sym_sec)) + 2)
    # Simulate 1 to 3 simultaneous stations in the passband (teaches separator behavior)
    n_sigs = 1 if base_hz is not None else int(rng.integers(1, 4))
    mix = np.zeros(win_len, dtype=np.float32)
    for _ in range(n_sigs):
        f0 = float(base_hz) if base_hz is not None else float(rng.uniform(400.0, 2500.0))
        tones = rng.integers(0, 8, size=n_syms)
        if n_syms >= 7:
            tones[:7] = FT8_COSTAS
        wav = _gfsk_modulate(tones, sr, f0, spacing_hz, sym_sec)[:win_len]
        if len(wav) < win_len:
            wav = np.pad(wav, (0, win_len - len(wav)))
        amp = 1.0 if base_hz is not None else float(rng.uniform(0.35, 1.0))
        mix += wav * amp

    peak = float(np.max(np.abs(mix)) + 1e-6)
    return (mix / peak * 0.8).astype(np.float32)


def make_ft4_ft2_signal(
    win_len: int,
    sr: int = 12000,
    variant: str = "FT4",
    base_hz: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize realistic FT4 (4-GFSK 20.83 Hz) or FT2 (4-GFSK 41.67 Hz / ~167 Hz BW, 3.8s cycle)."""
    rng = rng or np.random.default_rng()
    is_ft2 = "FT2" in variant.upper()
    spacing_hz = 41.67 if is_ft2 else 20.833
    sym_sec = 0.024 if is_ft2 else 0.048

    n_syms = max(24, int(np.ceil((win_len / float(sr)) / sym_sec)) + 2)
    n_sigs = 1 if base_hz is not None else int(rng.integers(1, 3))
    mix = np.zeros(win_len, dtype=np.float32)
    for _ in range(n_sigs):
        f0 = float(base_hz) if base_hz is not None else float(rng.uniform(400.0, 2400.0))
        tones = rng.integers(0, 4, size=n_syms)
        if n_syms >= 4:
            tones[:4] = FT4_COSTAS
        wav = _gfsk_modulate(tones, sr, f0, spacing_hz, sym_sec)[:win_len]
        if len(wav) < win_len:
            wav = np.pad(wav, (0, win_len - len(wav)))
        amp = 1.0 if base_hz is not None else float(rng.uniform(0.4, 1.0))
        mix += wav * amp

    peak = float(np.max(np.abs(mix)) + 1e-6)
    return (mix / peak * 0.8).astype(np.float32)
