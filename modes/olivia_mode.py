import numpy as np

OLIVIA_PRESETS = {
    "8/250": (8, 250.0),
    "8/500": (8, 500.0),
    "16/500": (16, 500.0),
    "16/1000": (16, 1000.0),
    "32/1000": (32, 1000.0),
}


def _olivia_window(length: int) -> np.ndarray:
    """Standard Olivia tone-shaping window over [-pi, pi]."""
    x = np.linspace(-np.pi, np.pi, length, dtype=np.float32)
    w = (
        1.0
        + 1.1913785723 * np.cos(x)
        - 0.0793018558 * np.cos(2.0 * x)
        - 0.2171442026 * np.cos(3.0 * x)
        - 0.0014526076 * np.cos(4.0 * x)
    )
    return (w / (np.max(np.abs(w)) + 1e-8)).astype(np.float32)


def make_olivia_signal(
    win_len: int,
    sr: int = 12000,
    preset: str | None = None,
    center_hz: float = 1500.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesizes an overlap-shaped Olivia MFSK audio waveform of length win_len."""
    if rng is None:
        rng = np.random.default_rng()
    if preset is None:
        preset = str(rng.choice(["8/250", "16/500", "32/1000"]))

    n_tones, bw_hz = OLIVIA_PRESETS[preset]
    spacing_hz = bw_hz / n_tones
    hop = max(16, int(round(sr / spacing_hz)))       # Symbol spacing in samples
    shape_len = 2 * hop                              # 2x overlap window
    window = _olivia_window(shape_len)

    f0 = center_hz - 0.5 * bw_hz + 0.5 * spacing_hz
    freqs = f0 + np.arange(n_tones, dtype=np.float32) * spacing_hz

    total = win_len + shape_len
    out = np.zeros(total, dtype=np.float32)
    t_sym = np.arange(shape_len, dtype=np.float32) / sr

    pos = 0
    while pos + shape_len <= total:
        tone_idx = int(rng.integers(0, n_tones))
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        tone = np.sin(2.0 * np.pi * freqs[tone_idx] * t_sym + phi).astype(np.float32)
        out[pos:pos + shape_len] += tone * window
        pos += hop

    start = int(rng.integers(0, shape_len))
    seg = out[start:start + win_len]
    seg /= (np.max(np.abs(seg)) + 1e-6)
    return (0.85 * seg).astype(np.float32)
