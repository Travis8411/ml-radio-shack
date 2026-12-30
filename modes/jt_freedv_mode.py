import numpy as np

# JT65 126-symbol pseudo-random sync vector (lower sync tone @ 1270.5 Hz)
JT65_SYNC = np.array([
    1,0,0,1,1,0,0,0,1,1,1,1,1,1,0,1,0,1,0,0,0,1,0,1,1,0,0,1,0,0,0,1,
    1,1,0,0,1,1,1,1,0,1,1,0,1,1,1,1,0,0,0,1,1,0,1,0,1,0,1,1,0,0,1,1,
    0,1,0,1,0,1,0,0,1,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,1,1,0,1,0,0,1,0,
    1,1,0,1,0,1,0,1,0,0,1,1,0,0,1,0,0,1,0,0,0,0,1,1,1,1,1,1,1,1,
], dtype=np.int32)

# Q65 22-position sync symbol locations across 85-symbol frame
Q65_SYNC_IDX = {0, 8, 12, 13, 15, 22, 23, 27, 30, 36, 40, 46, 47, 52, 54, 57, 63, 66, 70, 74, 78, 84}


def make_jt65_signal(
    win_len: int,
    sr: int = 12000,
    variant: str = "JT65A",
    base_hz: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize realistic JT65A/B/C 65-tone FSK (0.372 s/sym, 2.69/5.38/10.8 Hz spacing)."""
    rng = rng or np.random.default_rng()
    v = variant.upper()
    if "C" in v:
        spacing_hz = 10.766
    elif "B" in v:
        spacing_hz = 5.383
    else:
        spacing_hz = 2.6917
    sym_sec = 0.186 if ("B2" in v or "C2" in v) else 0.372
    sps = max(16, int(round(sr * sym_sec)))
    n_syms = max(4, int(np.ceil(win_len / float(sps))) + 1)

    f0 = float(base_hz) if base_hz is not None else float(rng.uniform(700.0, 2100.0))
    start_s = int(rng.integers(0, max(1, len(JT65_SYNC) - n_syms)))
    tones = np.zeros(n_syms, dtype=np.int32)
    for i in range(n_syms):
        if JT65_SYNC[(start_s + i) % len(JT65_SYNC)] == 1:
            tones[i] = 0
        else:
            tones[i] = int(rng.integers(2, 66))
    freqs = np.repeat(f0 + tones.astype(np.float64) * spacing_hz, sps)[:win_len]
    phase = 2.0 * np.pi * np.cumsum(freqs) / float(sr)
    return (np.sin(phase) * 0.8).astype(np.float32)


def make_q65_signal(
    win_len: int,
    sr: int = 12000,
    variant: str = "Q65-30A",
    base_hz: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize realistic Q65 65-tone FSK (15/30/60/120/300 s, A-E spacing + mild Doppler spread)."""
    rng = rng or np.random.default_rng()
    v = variant.upper()
    base_sp = 3.33
    sym_sec = 0.30
    if "15" in v:
        base_sp, sym_sec = 6.67, 0.15
    elif "60" in v:
        base_sp, sym_sec = 1.67, 0.60
    elif "120" in v:
        base_sp, sym_sec = 0.75, 1.20
    elif "300" in v:
        base_sp, sym_sec = 0.29, 3.00
    mult = 1.0
    for letter, m in (("B", 2.0), ("C", 4.0), ("D", 8.0), ("E", 16.0)):
        if v.endswith(letter) or f"{letter} " in v:
            mult = m
            break
    spacing_hz = base_sp * mult
    sps = max(16, int(round(sr * sym_sec)))
    n_syms = max(4, int(np.ceil(win_len / float(sps))) + 1)

    f0 = float(base_hz) if base_hz is not None else float(rng.uniform(600.0, 1900.0))
    tones = np.array([0 if (i % 85) in Q65_SYNC_IDX else int(rng.integers(1, 65)) for i in range(n_syms)])
    freqs = np.repeat(f0 + tones.astype(np.float64) * spacing_hz, sps)[:win_len]
    # Add light slow Doppler flutter typical of ionoscatter / EME
    if rng.random() < 0.6:
        t = np.arange(win_len, dtype=np.float64) / float(sr)
        freqs += rng.uniform(0.5, 4.0) * np.sin(2.0 * np.pi * rng.uniform(0.2, 1.2) * t)
    phase = 2.0 * np.pi * np.cumsum(freqs) / float(sr)
    return (np.sin(phase) * 0.8).astype(np.float32)


def make_freedv_signal(
    win_len: int,
    sr: int = 12000,
    variant: str = "RADE V2",
    base_hz: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize realistic multi-carrier FreeDV OFDM / FDMDV / RADE training & test waveforms."""
    rng = rng or np.random.default_rng()
    v = variant.upper()
    if "RADE V2" in v:
        center = float(base_hz) if base_hz is not None else 1470.0
        bw, n_car, sym_s = 820.0, 30, 0.020
    elif "RADE" in v:
        center = float(base_hz) if base_hz is not None else 1500.0
        bw, n_car, sym_s = 1500.0, 30, 0.040
    elif "2400" in v:
        # 4-FSK VHF constant-envelope modem
        center = float(base_hz) if base_hz is not None else 1500.0
        sps = max(4, int(round(sr / 1200.0)))
        n_s = max(8, int(np.ceil(win_len / float(sps))))
        tones = rng.choice([-1.5, -0.5, 0.5, 1.5], size=n_s)
        freqs = np.repeat(center + tones * 600.0, sps)[:win_len]
        return (np.sin(2.0 * np.pi * np.cumsum(freqs) / float(sr)) * 0.8).astype(np.float32)
    elif "800XA" in v:
        center = float(base_hz) if base_hz is not None else 1500.0
        sps = max(8, int(round(sr / 400.0)))
        n_s = max(8, int(np.ceil(win_len / float(sps))))
        tones = rng.choice([-1.5, -0.5, 0.5, 1.5], size=n_s)
        freqs = np.repeat(center + tones * 400.0, sps)[:win_len]
        return (np.sin(2.0 * np.pi * np.cumsum(freqs) / float(sr)) * 0.8).astype(np.float32)
    elif "1600" in v:
        center = float(base_hz) if base_hz is not None else 1500.0
        bw, n_car, sym_s = 1125.0, 15, 0.020
    elif "2020" in v:
        center = float(base_hz) if base_hz is not None else 1500.0
        bw, n_car, sym_s = 2050.0, 31, 0.020
    elif "700E" in v:
        center = float(base_hz) if base_hz is not None else 1500.0
        bw, n_car, sym_s = 1500.0, 21, 0.020
    elif "700D" in v:
        center = float(base_hz) if base_hz is not None else 1500.0
        bw, n_car, sym_s = 1000.0, 17, 0.020
    else:  # 700C
        center = float(base_hz) if base_hz is not None else 1500.0
        bw, n_car, sym_s = 1050.0, 14, 0.020

    freqs = np.linspace(center - bw / 2.0, center + bw / 2.0, n_car)
    t = np.arange(win_len, dtype=np.float64) / float(sr)
    wav = np.zeros(win_len, dtype=np.float64)
    sym_n = max(16, int(round(sr * sym_s)))
    for s in range(0, win_len, sym_n):
        e = min(win_len, s + sym_n)
        ph = rng.choice([0.0, np.pi / 2.0, np.pi, 1.5 * np.pi], size=n_car)
        ts = t[s:e, None]
        seg = np.mean(np.cos(2.0 * np.pi * freqs[None, :] * ts + ph[None, :]), axis=1)
        # Double-power center sync/pilot carrier on FDMDV 1600
        if "1600" in v:
            seg += 0.25 * np.cos(2.0 * np.pi * center * t[s:e] + rng.choice([0.0, np.pi]))
        wav[s:e] = seg

    peak = float(np.max(np.abs(wav)) + 1e-6)
    return (wav / peak * 0.8).astype(np.float32)
