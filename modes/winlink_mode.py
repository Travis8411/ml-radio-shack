import numpy as np


def make_winlink_signal(
    win_len: int,
    sr: int = 12000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Synthetic VARA HF / ARDOP-style OFDM burst (QPSK / 16-QAM subcarriers with cyclic prefix).
    Returns normalized float32 audio in [-1, 1].
    """
    if rng is None:
        rng = np.random.default_rng()

    bw = float(rng.choice([500.0, 2300.0, 2750.0], p=[0.30, 0.50, 0.20]))
    if bw == 500.0:
        n_carriers = 12
        f_center = float(rng.uniform(1000.0, 2000.0))
    elif bw == 2300.0:
        n_carriers = 36
        f_center = 1500.0 + float(rng.uniform(-40.0, 40.0))
    else:
        n_carriers = 44
        f_center = 1500.0 + float(rng.uniform(-30.0, 30.0))

    f_low = max(250.0, f_center - bw / 2.0)
    freqs = np.linspace(f_low, f_low + bw, n_carriers, dtype=np.float64)

    # OFDM symbol duration ~20-40 ms with ~12% cyclic prefix
    sym_dur = float(rng.uniform(0.020, 0.040))
    sym_len = int(round(sr * sym_dur))
    cp_len = max(16, int(round(sym_len * 0.12)))
    tot_sym = sym_len + cp_len
    n_syms = int(np.ceil((win_len + tot_sym) / tot_sym))

    # Randomly pick QPSK or 16-QAM constellation
    use_16qam = rng.random() < 0.45
    if use_16qam:
        levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)
        re = rng.choice(levels, size=(n_syms, n_carriers))
        im = rng.choice(levels, size=(n_syms, n_carriers))
        syms = (re + 1j * im) / np.sqrt(10.0)
    else:
        re = rng.choice([-1.0, 1.0], size=(n_syms, n_carriers))
        im = rng.choice([-1.0, 1.0], size=(n_syms, n_carriers))
        syms = (re + 1j * im) / np.sqrt(2.0)

    t_body = np.arange(sym_len, dtype=np.float64) / sr
    out = np.zeros(n_syms * tot_sym, dtype=np.float64)

    for s in range(n_syms):
        arg = 2.0 * np.pi * freqs[:, None] * t_body[None, :]
        body = np.sum(
            syms[s, :, None].real * np.cos(arg) - syms[s, :, None].imag * np.sin(arg),
            axis=0,
        )
        cp = body[-cp_len:]
        start = s * tot_sym
        out[start:start + tot_sym] = np.concatenate([cp, body])

    offset = int(rng.integers(0, max(1, len(out) - win_len)))
    sig = out[offset:offset + win_len]
    peak = float(np.max(np.abs(sig))) + 1e-6
    return (sig / peak * 0.85).astype(np.float32)
