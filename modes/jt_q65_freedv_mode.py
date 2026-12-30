import numpy as np

# FreeDV full codec specification registry (Legacy Codec 2 / LPCNet + RADE V1 & V2)
FREEDV_CODECS = {
    "RADE V2 (FreeDV 3.0 — USB 1500Hz)":  {"bw_hz": 1200, "sr": 12000, "sb": "USB", "desc": "Neural Radio Autoencoder v2 (narrowband HF)"},
    "RADE V1 (FreeDV 2.x — 1.5 kHz)":     {"bw_hz": 1500, "sr": 12000, "sb": "USB", "desc": "Neural Radio Autoencoder v1"},
    "700E (1.5 kHz Fast-Fading OFDM)":    {"bw_hz": 1500, "sr": 12000, "sb": "USB", "desc": "Codec2 700C, short-frame fast fading"},
    "700D (1.0 kHz Low-SNR OFDM)":        {"bw_hz": 1000, "sr": 12000, "sb": "USB", "desc": "Codec2 700C + LDPC(112,56)"},
    "700C (Legacy HF OFDM)":              {"bw_hz": 1500, "sr": 12000, "sb": "USB", "desc": "Legacy coherent 700C mode"},
    "1600 (1.1 kHz Original FDMDV)":      {"bw_hz": 1125, "sr": 12000, "sb": "USB", "desc": "15-carrier DQPSK + DBPSK pilot"},
    "800XA (Legacy Constant-Env FSK)":    {"bw_hz": 1600, "sr": 12000, "sb": "USB", "desc": "4-FSK HF/VHF mode"},
    "2020 (Legacy LPCNet Wideband)":      {"bw_hz": 2050, "sr": 12000, "sb": "USB", "desc": "21/29-carrier OFDM + LPCNet 1733"},
    "2020B (Legacy LPCNet Fast-Fading)":  {"bw_hz": 2050, "sr": 12000, "sb": "USB", "desc": "Short-frame LPCNet OFDM"},
    "2020C (Legacy LPCNet High-Pilot)":   {"bw_hz": 2050, "sr": 12000, "sb": "USB", "desc": "High-pilot LPCNet OFDM"},
    "2400A (VHF/UHF 48kHz 4-FSK)":        {"bw_hz": 5000, "sr": 48000, "sb": "FM",  "desc": "Direct VHF/UHF 4-FSK"},
    "2400B (VHF/UHF 48kHz FM-Mic)":       {"bw_hz": 5000, "sr": 48000, "sb": "FM",  "desc": "FM transceiver mic-input 4-FSK"},
}

# Q65 valid submode specs: (cycle_s, tone_spacing_hz, bw_hz, tx_dur_s)
Q65_SUBMODES = {
    "Q65-15A":  (15,  6.67,   433,  12.8),
    "Q65-15B":  (15,  13.33,  867,  12.8),
    "Q65-15C":  (15,  26.67, 1733,  12.8),
    "Q65-30A":  (30,  3.33,   217,  25.5),
    "Q65-30B":  (30,  6.67,   433,  25.5),
    "Q65-30C":  (30,  13.33,  867,  25.5),
    "Q65-30D":  (30,  26.67, 1733,  25.5),
    "Q65-60A":  (60,  1.67,   108,  51.0),
    "Q65-60B":  (60,  3.33,   217,  51.0),
    "Q65-60C":  (60,  6.67,   433,  51.0),
    "Q65-60D":  (60,  13.33,  867,  51.0),
    "Q65-60E":  (60,  26.67, 1733,  51.0),
    "Q65-120A": (120, 0.75,    49, 113.3),
    "Q65-120B": (120, 1.50,    98, 113.3),
    "Q65-120C": (120, 3.00,   195, 113.3),
    "Q65-120D": (120, 6.00,   390, 113.3),
    "Q65-120E": (120, 12.00,  780, 113.3),
    "Q65-300A": (300, 0.29,    19, 293.8),
    "Q65-300B": (300, 0.58,    38, 293.8),
    "Q65-300C": (300, 1.16,    75, 293.8),
    "Q65-300D": (300, 2.31,   150, 293.8),
    "Q65-300E": (300, 4.63,   301, 293.8),
}

# JT65 submode specs: (tone_spacing_hz, bw_hz)
JT65_SUBMODES = {
    "JT65A (HF / 2.69 Hz)":  (2.6917, 178),
    "JT65B (VHF / 5.38 Hz)": (5.3834, 355),
    "JT65C (UHF / 10.76 Hz)": (10.7668, 710),
}


def make_jt65_signal(
    win_len: int,
    sr: int = 12000,
    variant: str = "JT65A",
    base_hz: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize JT65 64-tone FSK + sync tone (0.3715 s/symbol, 2.69/5.38/10.76 Hz spacing)."""
    rng = rng or np.random.default_rng()
    if "C" in variant.upper()[-4:]:
        spacing = 10.7668
    elif "B" in variant.upper()[-4:]:
        spacing = 5.3834
    else:
        spacing = 2.6917
    sym_s = 4096.0 / 11025.0  # 0.3715 s
    sps = max(16, int(round(sr * sym_s)))
    n_syms = max(6, int(np.ceil(win_len / float(sps))) + 1)

    sync_hz = float(base_hz) if base_hz is not None else float(rng.uniform(700.0, 2000.0))
    tone_choices = np.concatenate([[0.0], 2.0 + np.arange(64, dtype=np.float64)])
    probs = np.full(65, 0.5 / 64.0)
    probs[0] = 0.5
    picked = rng.choice(tone_choices, size=n_syms, p=probs)
    freqs = np.repeat(sync_hz + picked * spacing, sps)[:win_len]
    phase = 2.0 * np.pi * np.cumsum(freqs) / float(sr)
    return (np.sin(phase) * 0.8).astype(np.float32)


def make_q65_signal(
    win_len: int,
    sr: int = 12000,
    variant: str = "Q65-30A",
    base_hz: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize Q65 65-FSK weak-signal EME/scatter burst."""
    rng = rng or np.random.default_rng()
    sub = variant.split()[0]
    cycle_s, spacing, _, _ = Q65_SUBMODES.get(sub, Q65_SUBMODES["Q65-30A"])
    sym_s = {15: 0.15, 30: 0.30, 60: 0.60, 120: 1.33, 300: 3.46}.get(cycle_s, 0.30)
    sps = max(16, int(round(sr * sym_s)))
    n_syms = max(6, int(np.ceil(win_len / float(sps))) + 1)

    f0 = float(base_hz) if base_hz is not None else float(rng.uniform(650.0, 1800.0))
    tones = rng.integers(0, 65, size=n_syms)
    tones[::4] = 0  # Periodic sync tone
    freqs = np.repeat(f0 + tones.astype(np.float64) * spacing, sps)[:win_len]
    phase = 2.0 * np.pi * np.cumsum(freqs) / float(sr)
    return (np.sin(phase) * 0.8).astype(np.float32)


def make_freedv_signal(
    win_len: int,
    sr: int = 12000,
    variant: str = "RADE V2",
    center_hz: float = 1500.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize realistic multi-carrier OFDM/FDMDV/RADE digital voice envelope for prefilter training."""
    rng = rng or np.random.default_rng()
    v = variant.upper()
    if "800XA" in v or "2400" in v:
        baud = 400.0 if "800XA" in v else 1200.0
        sps = max(4, int(round(sr / baud)))
        n_syms = max(8, int(np.ceil(win_len / float(sps))))
        freqs = np.repeat(center_hz + rng.choice([-1.5, -0.5, 0.5, 1.5], size=n_syms) * 400.0, sps)[:win_len]
        return (np.sin(2.0 * np.pi * np.cumsum(freqs) / float(sr)) * 0.8).astype(np.float32)

    bw = 1200.0 if "RADE V2" in v else (1000.0 if "700D" in v else (2050.0 if "2020" in v else 1500.0))
    n_carr = 29 if "2020" in v else (15 if "1600" in v else 21)
    sym_n = max(128, int(sr * (0.040 if "RADE" in v else 0.020)))
    freqs = np.linspace(center_hz - bw / 2.0, center_hz + bw / 2.0, n_carr)
    t = np.arange(win_len, dtype=np.float64) / float(sr)
    wav = np.zeros(win_len, dtype=np.float64)
    for s in range(0, win_len, sym_n):
        e = min(win_len, s + sym_n)
        ph = rng.choice([0.0, np.pi / 2.0, np.pi, 1.5 * np.pi], size=n_carr)
        wav[s:e] = np.mean(np.cos(2.0 * np.pi * freqs[None, :] * t[s:e, None] + ph[None, :]), axis=1)
    # Slow speech-like amplitude modulation
    env = 0.65 + 0.35 * np.abs(np.sin(2.0 * np.pi * rng.uniform(1.5, 4.0) * t))
    wav = wav * env
    peak = float(np.max(np.abs(wav)) + 1e-6)
    return (wav / peak * 0.8).astype(np.float32)
