import numpy as np


def make_wefax_segment(
    win_len: int,
    sr: int = 12000,
    rng: np.random.Generator | None = None,
    phasing_prob: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (clean_audio, freq_hz) of length win_len.
    Models 120 LPM (0.5 s/line) WEFAX charts: 1500 Hz black to 2300 Hz white,
    with optional phasing lines (black line interrupted by a white pulse).
    """
    if rng is None:
        rng = np.random.default_rng()

    line_n = int(round(sr * 0.5))  # 120 lines per minute = 2 lines/sec
    parts = []
    total = 0

    while total < win_len + line_n:
        if rng.random() < phasing_prob:
            # Phasing line: 95% black (1500 Hz) + 5% white sync pulse (2300 Hz)
            pulse_n = max(1, int(round(line_n * 0.05)))
            line = np.full(line_n, 1500.0, dtype=np.float32)
            line[:pulse_n] = 2300.0
        else:
            # Smooth grayscale rows + occasional crisp black/white isobar contours
            raw = rng.uniform(0.0, 1.0, size=line_n).astype(np.float32)
            k = np.ones(int(rng.integers(9, 41)), dtype=np.float32)
            k /= k.sum()
            smooth = np.convolve(raw, k, mode="same")
            if rng.random() < 0.55:
                smooth = (smooth > rng.uniform(0.35, 0.65)).astype(np.float32)
            line = 1500.0 + smooth * 800.0

        parts.append(line.astype(np.float32))
        total += line_n

    freqs = np.concatenate(parts)
    if len(freqs) > win_len:
        start = int(rng.integers(0, len(freqs) - win_len))
        freqs = freqs[start:start + win_len]

    phase = float(rng.uniform(0.0, 2.0 * np.pi)) + 2.0 * np.pi * np.cumsum(freqs) / sr
    clean = (0.9 * np.sin(phase)).astype(np.float32)
    return clean, freqs.astype(np.float32)
