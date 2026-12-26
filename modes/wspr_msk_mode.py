import numpy as np

# Standard 162-symbol WSPR pseudo-random sync vector
WSPR_SYNC = np.array([
    1,1,0,0,0,0,0,0,1,0,0,0,1,1,1,0,0,0,1,0,0,1,0,1,1,1,1,0,0,0,0,0,
    0,0,1,0,0,1,0,1,0,0,0,0,0,0,1,0,1,1,0,0,1,1,0,1,0,0,0,1,1,0,1,0,
    0,0,0,1,1,0,1,0,1,0,1,0,1,0,0,1,0,0,1,0,1,1,0,0,0,1,1,0,1,0,1,0,
    0,0,1,0,0,0,0,0,1,0,0,1,0,0,1,1,1,0,1,1,0,0,1,1,0,1,0,0,0,1,1,1,
    0,0,0,0,0,1,0,1,0,0,1,1,0,0,0,0,0,0,0,1,1,0,1,0,1,1,0,0,0,1,1,0,
    0,0,
], dtype=np.int32)


def make_wspr_signal(
    win_len: int,
    sr: int = 12000,
    base_hz: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize realistic multi-station WSPR 4-FSK (1.4648 Hz tone spacing, 0.6827 s/sym)."""
    rng = rng or np.random.default_rng()
    spacing_hz = sr / 8192.0  # Exact 1.46484375 Hz at 12 kHz
    sps = int(round(sr * (8192.0 / 12000.0)))
    n_syms = max(4, int(np.ceil(win_len / float(sps))) + 1)
    n_sigs = 1 if base_hz is not None else int(rng.integers(1, 4))

    mix = np.zeros(win_len, dtype=np.float32)
    for _ in range(n_sigs):
        # WSPR audio subband sits in 1400..1600 Hz
        f0 = float(base_hz) if base_hz is not None else float(rng.uniform(1400.0, 1590.0))
        start_sym = int(rng.integers(0, max(1, len(WSPR_SYNC) - n_syms)))
        data_bits = rng.integers(0, 2, size=n_syms)
        tones = WSPR_SYNC[start_sym:start_sym + n_syms] + 2 * data_bits
        freqs = np.repeat(f0 + tones.astype(np.float64) * spacing_hz, sps)[:win_len]
        phase = 2.0 * np.pi * np.cumsum(freqs) / float(sr)
        amp = 1.0 if base_hz is not None else float(rng.uniform(0.35, 1.0))
        mix += (np.sin(phase) * amp).astype(np.float32)

    peak = float(np.max(np.abs(mix)) + 1e-6)
    return (mix / peak * 0.8).astype(np.float32)


def make_msk144_signal(
    win_len: int,
    sr: int = 12000,
    base_hz: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize realistic 2000-baud MSK144 meteor-scatter bursts (1000/2000 Hz tones centered @ 1500 Hz)."""
    rng = rng or np.random.default_rng()
    center_hz = float(base_hz) if base_hz is not None else float(rng.uniform(1350.0, 1650.0))
    baud = 2000.0
    sps = max(2, int(round(sr / baud)))
    n_syms = max(144, int(np.ceil(win_len / float(sps))) + 2)

    bits = rng.choice([-1.0, 1.0], size=n_syms)
    # MSK frequency deviation = +/- baud / 4 = +/- 500 Hz around center_hz
    freqs = np.repeat(center_hz + bits * (baud / 4.0), sps)[:win_len]
    phase = 2.0 * np.pi * np.cumsum(freqs) / float(sr)
    carrier = np.sin(phase).astype(np.float32)

    # Apply realistic meteor-scatter ionized-trail ping envelope(s) (fast rise, exponential decay)
    env = np.zeros(win_len, dtype=np.float32)
    n_pings = 1 if base_hz is not None else int(rng.integers(1, 3))
    for _ in range(n_pings):
        p_start = int(rng.integers(0, max(1, win_len // 2)))
        dur = int(sr * float(rng.uniform(0.08, 0.45)))
        t_p = np.arange(min(dur, win_len - p_start), dtype=np.float32) / float(sr)
        if len(t_p) < 8:
            continue
        rise = np.clip(t_p / 0.012, 0.0, 1.0)
        decay = np.exp(-t_p / float(rng.uniform(0.07, 0.25)))
        env[p_start:p_start + len(t_p)] = np.maximum(env[p_start:p_start + len(t_p)], rise * decay)

    wav = carrier * env
    peak = float(np.max(np.abs(wav)) + 1e-6)
    return (wav / peak * 0.85).astype(np.float32)
