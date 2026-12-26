import numpy as np


def make_rtty_mark_mask(
    n_samples: int,
    sr: int,
    baud: float = 45.45,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Returns per-sample mark target (1.0 = 2125 Hz Mark, 0.0 = 2295 Hz Space)
    using 5-bit ITA2/Baudot framing: 1 start bit (0), 5 data bits, 1.5 stop bits (1).
    """
    if rng is None:
        rng = np.random.default_rng()

    spb = sr / baud  # ~264 samples/bit at 12 kHz
    stop_len = int(round(1.5 * spb))
    bit_len = int(round(spb))

    chunks = []
    # Optional short idle mark (diddle/preamble)
    if rng.random() < 0.35:
        chunks.append(np.ones(int(rng.integers(1, 5)) * bit_len, dtype=np.float32))

    total = sum(len(c) for c in chunks)
    while total < n_samples + bit_len:
        # Start bit = 0 (Space)
        chunks.append(np.zeros(bit_len, dtype=np.float32))
        # 5 random Baudot data bits
        data_bits = rng.integers(0, 2, size=5)
        for b in data_bits:
            chunks.append(np.full(bit_len, float(b), dtype=np.float32))
        # 1.5 stop bits = 1 (Mark)
        chunks.append(np.ones(stop_len, dtype=np.float32))
        total += bit_len * 6 + stop_len

    return np.concatenate(chunks)[:n_samples].astype(np.float32)


def synth_rtty(
    mark_mask: np.ndarray,
    sr: int = 12000,
    mark_hz: float = 2125.0,
    space_hz: float = 2295.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    freqs = np.where(mark_mask > 0.5, mark_hz, space_hz).astype(np.float32)
    phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
    phase = phi0 + 2.0 * np.pi * np.cumsum(freqs) / sr
    return (0.9 * np.sin(phase)).astype(np.float32)
