import numpy as np


def _synth_cpfsk(tone_indices: np.ndarray, spb: int, f_base: float, spacing: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Phase-continuous MFSK/IFK synthesis."""
    freqs = np.repeat(f_base + tone_indices * spacing, spb)
    dphi = 2.0 * np.pi * freqs / float(sr)
    phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
    phase = phase0 + np.cumsum(dphi, dtype=np.float64)
    return (0.85 * np.sin(phase)).astype(np.float32)


def make_dominoex_signal(win_len: int, sr: int = 12000, rng: np.random.Generator | None = None) -> np.ndarray:
    """DominoEX-4/5/8/11/16/22: 18-tone IFK (tone always advances by >= 2 mod 18)."""
    if rng is None:
        rng = np.random.default_rng()

    baud_choices = [3.90625, 5.3833, 7.8125, 10.766, 15.625, 21.533]
    baud = float(rng.choice(baud_choices, p=[0.10, 0.10, 0.15, 0.30, 0.20, 0.15]))
    spacing = baud * (2.0 if baud < 6.0 else 1.0)
    spb = max(1, int(round(sr / baud)))
    n_syms = int(np.ceil(win_len / spb)) + 2

    # IFK rule: next_tone = (prev_tone + 2 + nibble) % 18
    tones = np.empty(n_syms, dtype=np.int32)
    tones[0] = int(rng.integers(0, 18))
    for i in range(1, n_syms):
        nibble = int(rng.integers(0, 16))
        tones[i] = (tones[i - 1] + 2 + nibble) % 18

    bw = 18 * spacing
    f_base = float(rng.uniform(500.0, max(550.0, 2400.0 - bw)))
    wav = _synth_cpfsk(tones, spb, f_base, spacing, sr, rng)
    offset = int(rng.integers(0, max(1, len(wav) - win_len)))
    return wav[offset:offset + win_len]


def make_thor_signal(win_len: int, sr: int = 12000, rng: np.random.Generator | None = None) -> np.ndarray:
    """THOR-4/5/8/11/16/22: 18-tone IFK with slight envelope shaping (FEC-coded MFSK16 varicode)."""
    if rng is None:
        rng = np.random.default_rng()

    baud_choices = [3.90625, 5.3833, 7.8125, 10.766, 15.625, 21.533]
    baud = float(rng.choice(baud_choices, p=[0.10, 0.10, 0.15, 0.30, 0.20, 0.15]))
    spacing = baud * (2.0 if baud < 6.0 else 1.0)
    spb = max(1, int(round(sr / baud)))
    n_syms = int(np.ceil(win_len / spb)) + 2

    tones = np.empty(n_syms, dtype=np.int32)
    tones[0] = int(rng.integers(0, 18))
    for i in range(1, n_syms):
        nibble = int(rng.integers(0, 16))
        tones[i] = (tones[i - 1] + 2 + nibble) % 18

    bw = 18 * spacing
    f_base = float(rng.uniform(500.0, max(550.0, 2400.0 - bw)))
    wav = _synth_cpfsk(tones, spb, f_base, spacing, sr, rng)
    offset = int(rng.integers(0, max(1, len(wav) - win_len)))
    return wav[offset:offset + win_len]


def make_mfsk16_signal(win_len: int, sr: int = 12000, rng: np.random.Generator | None = None) -> np.ndarray:
    """MFSK16: 16 continuous-phase tones, 15.625 Hz spacing, 15.625 baud."""
    if rng is None:
        rng = np.random.default_rng()

    baud = 15.625
    spacing = 15.625
    spb = int(round(sr / baud))
    n_syms = int(np.ceil(win_len / spb)) + 2
    tones = rng.integers(0, 16, size=n_syms, dtype=np.int32)

    f_base = float(rng.uniform(600.0, 2100.0))
    wav = _synth_cpfsk(tones, spb, f_base, spacing, sr, rng)
    offset = int(rng.integers(0, max(1, len(wav) - win_len)))
    return wav[offset:offset + win_len]
