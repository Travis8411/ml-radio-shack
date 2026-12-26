import numpy as np
from scipy.signal import firwin, lfilter


def _g3ruh_scramble(bits: np.ndarray) -> np.ndarray:
    """G3RUH 1 + x^12 + x^17 self-synchronizing LFSR scrambler."""
    out = np.empty_like(bits)
    reg = np.zeros(17, dtype=np.uint8)
    for i in range(len(bits)):
        scrambled = bits[i] ^ reg[11] ^ reg[16]
        out[i] = scrambled
        reg[1:] = reg[:-1]
        reg[0] = scrambled
    return out


def make_packet9600_segment(
    win_len: int,
    sr: int = 48000,
    baud: float = 9600.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    9600-baud G3RUH baseband FSK segment at 48 kHz (5 samples/bit).
    Returns:
      - clean: pulse-shaped baseband audio float32 in [-1, 1]
      - mark_mask: scrambled NRZI bit target (0.0 or 1.0) per sample
    """
    if rng is None:
        rng = np.random.default_rng()

    spb = int(round(sr / baud))  # 5 samples/bit at 48 kHz
    n_bits = int(np.ceil(win_len / spb)) + 32

    raw_bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    # NRZI encode before scrambling
    nrzi = np.empty_like(raw_bits)
    state = np.uint8(rng.integers(0, 2))
    for i, b in enumerate(raw_bits):
        if b == 0:
            state ^= 1
        nrzi[i] = state

    scrambled = _g3ruh_scramble(nrzi)
    mark_full = np.repeat(scrambled.astype(np.float32), spb)

    # Bipolar baseband (+/-1) shaped with a ~5.2 kHz low-pass FIR (G3RUH transmit shaping)
    bipolar = mark_full * 2.0 - 1.0
    taps = firwin(33, cutoff=5200.0, fs=sr, window="hamming")
    shaped = lfilter(taps, [1.0], bipolar).astype(np.float32)

    offset = 16 * spb  # skip LFSR startup transient
    clean = shaped[offset:offset + win_len]
    mask = mark_full[offset:offset + win_len]
    peak = float(np.max(np.abs(clean))) + 1e-6
    return (clean / peak * 0.85).astype(np.float32), mask
