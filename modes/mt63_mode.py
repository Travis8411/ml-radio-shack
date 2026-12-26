import numpy as np


def make_mt63_signal(
    win_len: int,
    sr: int = 12000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Synthetic MT63-500/1000/2000 waveform (64 synchronous DBPSK carriers).
    Returns normalized float32 audio in [-1, 1].
    """
    if rng is None:
        rng = np.random.default_rng()

    variant = rng.choice(["500", "1000", "2000"], p=[0.25, 0.50, 0.25])
    if variant == "500":
        bw, baud = 500.0, 5.0
        f_low = float(rng.uniform(400.0, 1800.0))
    elif variant == "1000":
        bw, baud = 1000.0, 10.0
        f_low = float(rng.uniform(350.0, 1500.0))
    else:
        bw, baud = 2000.0, 20.0
        f_low = float(rng.uniform(300.0, 800.0))

    n_carriers = 64
    spacing = bw / n_carriers
    freqs = f_low + np.arange(n_carriers, dtype=np.float64) * spacing

    sym_len = int(round(sr / baud))
    n_syms = int(np.ceil((win_len + sym_len) / sym_len))
    t_sym = np.arange(sym_len, dtype=np.float64) / sr

    # Raised-cosine symbol window (MT63 uses smooth overlapping symbol shaping)
    rc_win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(sym_len) / sym_len))

    # Differential BPSK phase states per carrier (+1 / -1)
    bits = rng.choice([-1.0, 1.0], size=(n_syms, n_carriers))
    phases = np.cumprod(bits, axis=0)
    carrier_phase0 = rng.uniform(0.0, 2.0 * np.pi, size=n_carriers)

    total_len = n_syms * sym_len
    out = np.zeros(total_len, dtype=np.float64)

    for s in range(n_syms):
        start = s * sym_len
        end = start + sym_len
        # Vectorized sum over 64 carriers for this symbol
        arg = 2.0 * np.pi * freqs[:, None] * (start / sr + t_sym[None, :]) + carrier_phase0[:, None]
        sym_wav = np.sum(phases[s, :, None] * np.cos(arg), axis=0) * rc_win
        out[start:end] += sym_wav

    offset = int(rng.integers(0, max(1, total_len - win_len)))
    sig = out[offset:offset + win_len]
    peak = float(np.max(np.abs(sig))) + 1e-6
    return (sig / peak * 0.85).astype(np.float32)
