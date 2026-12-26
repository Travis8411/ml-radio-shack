import numpy as np

# Standard Morse timing ratios (relative to 1 dit = 1.2 / WPM seconds)
_MORSE_PATTERNS = [
    [1], [3], [1, 3], [3, 1], [1, 1, 1], [3, 1, 1], [1, 3, 1],
    [1, 1, 3], [3, 3], [3, 1, 3], [1, 3, 3, 1], [3, 1, 3, 1],
    [1, 1, 1, 1], [3, 3, 3], [1, 3, 3, 3], [3, 1, 1, 3],
]


def make_cw_key_mask(
    n_samples: int,
    sr: int = 12000,
    wpm_range: tuple[float, float] = (10.0, 35.0),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Returns per-sample key-down mask (1.0 = tone on, 0.0 = silence)."""
    if rng is None:
        rng = np.random.default_rng()

    wpm = float(rng.uniform(*wpm_range))
    dit = max(1, int(round(sr * (1.2 / wpm))))
    chunks = []
    total = 0

    if rng.random() < 0.35:
        pad = np.zeros(int(rng.integers(1, 5)) * dit, dtype=np.float32)
        chunks.append(pad)
        total += len(pad)

    while total < n_samples + dit * 4:
        pat = _MORSE_PATTERNS[int(rng.integers(0, len(_MORSE_PATTERNS)))]
        for idx, units in enumerate(pat):
            on = np.ones(units * dit, dtype=np.float32)
            chunks.append(on)
            total += len(on)
            if idx < len(pat) - 1:
                gap = np.zeros(dit, dtype=np.float32)
                chunks.append(gap)
                total += len(gap)

        # Inter-character (3 dits) or inter-word (7 dits) gap
        gap_units = 7 if rng.random() < 0.22 else 3
        gap = np.zeros(gap_units * dit, dtype=np.float32)
        chunks.append(gap)
        total += len(gap)

    return np.concatenate(chunks)[:n_samples].astype(np.float32)


def synth_cw(
    key_mask: np.ndarray,
    sr: int = 12000,
    pitch_hz: float | None = None,
    rise_ms: float = 4.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Applies raised-cosine edge shaping (~4 ms) to mimic real transceiver keying."""
    if rng is None:
        rng = np.random.default_rng()
    if pitch_hz is None:
        pitch_hz = float(rng.uniform(450.0, 900.0))

    rise_n = max(4, int(round(sr * rise_ms / 1000.0)))
    kernel = np.hanning(2 * rise_n).astype(np.float32)
    kernel /= kernel.sum()
    env = np.convolve(key_mask, kernel, mode="same").astype(np.float32)

    t = np.arange(len(key_mask), dtype=np.float32) / sr
    phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
    return (0.9 * env * np.sin(2.0 * np.pi * pitch_hz * t + phi0)).astype(np.float32)
