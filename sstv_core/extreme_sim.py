import numpy as np
from scipy.signal import butter, sosfilt


def add_watterson_fading(x: np.ndarray, sr: int = 12000, max_delay_ms: float = 3.5, doppler_hz: float = 1.5) -> np.ndarray:
    """2-path HF skywave fading with independent low-pass Doppler spread."""
    n = len(x)
    delay_s = np.random.uniform(0.5, max_delay_ms) / 1000.0
    d_samp = max(1, int(round(delay_s * sr)))
    x_delayed = np.pad(x[:-d_samp], (d_samp, 0)) if d_samp < n else np.zeros_like(x)

    sos = butter(2, max(0.2, doppler_hz), btype="lowpass", fs=sr, output="sos")
    g1 = sosfilt(sos, np.random.randn(n).astype(np.float32))
    g2 = sosfilt(sos, np.random.randn(n).astype(np.float32))
    g1 /= (np.std(g1) + 1e-6)
    g2 /= (np.std(g2) + 1e-6)

    env1 = np.abs(g1)
    env2 = np.abs(g2) * np.random.uniform(0.4, 1.0)
    out = env1 * x + env2 * x_delayed
    return (out / (np.std(out) + 1e-6) * (np.std(x) + 1e-6)).astype(np.float32)


def add_qrn_impulses(x: np.ndarray, sr: int = 12000, rate_hz: float = 6.0, strength: float = 6.0) -> np.ndarray:
    """Clustered lightning/QRN static crashes with fast decay."""
    n = len(x)
    n_bursts = np.random.poisson(max(0.5, rate_hz * (n / sr)))
    qrn = np.zeros(n, dtype=np.float32)
    sig_std = float(np.std(x) + 1e-6)
    for _ in range(n_bursts):
        pos = np.random.randint(0, n)
        width = np.random.randint(int(0.0005 * sr), int(0.008 * sr))
        end = min(n, pos + width)
        amp = sig_std * np.random.uniform(1.5, strength)
        decay = np.exp(-np.linspace(0, 4.0, end - pos, dtype=np.float32))
        qrn[pos:end] += amp * np.random.randn(end - pos).astype(np.float32) * decay
    return (x + qrn).astype(np.float32)


def add_sweeping_het(x: np.ndarray, sr: int = 12000) -> np.ndarray:
    """Slowly sweeping tune-up carrier / heterodyne across the SSTV band."""
    n = len(x)
    f0 = np.random.uniform(400.0, 2600.0)
    f1 = np.random.uniform(400.0, 2600.0)
    freqs = np.linspace(f0, f1, n, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(freqs) / sr + np.random.uniform(0, 6.28)
    amp = float(np.std(x) + 1e-6) * np.random.uniform(0.25, 1.4)
    return (x + amp * np.sin(phase).astype(np.float32)).astype(np.float32)


def add_extreme_impairments(x: np.ndarray, sr: int = 12000) -> np.ndarray:
    y = x.copy().astype(np.float32)
    if np.random.rand() < 0.70:
        y = add_watterson_fading(y, sr=sr, max_delay_ms=np.random.uniform(1.0, 4.0), doppler_hz=np.random.uniform(0.5, 2.5))
    if np.random.rand() < 0.65:
        y = add_qrn_impulses(y, sr=sr, rate_hz=np.random.uniform(2.0, 12.0), strength=np.random.uniform(2.5, 8.0))
    if np.random.rand() < 0.45:
        y = add_sweeping_het(y, sr=sr)
    return y
