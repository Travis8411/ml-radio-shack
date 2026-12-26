import numpy as np
from scipy.signal import butter, sosfilt, hilbert, lfilter

_SOS_CACHE = {}


def _get_bandpass(sr: int, low_hz: float, high_hz: float, order: int = 6):
    key = (sr, round(low_hz, 1), round(high_hz, 1), order)
    if key not in _SOS_CACHE:
        low = max(0.5, low_hz)
        high = min(sr * 0.49, high_hz)
        _SOS_CACHE[key] = butter(order, [low, high], btype="bandpass", fs=sr, output="sos")
    return _SOS_CACHE[key]


def _pink_noise(length: int) -> np.ndarray:
    """1/f-like colored noise approximating HF atmospheric hiss."""
    white = np.random.normal(0.0, 1.0, size=length).astype(np.float32)
    # Simple Paul Kellet / IIR approximation
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1.0, -2.494956002, 2.017265875, -0.522189400]
    pink = lfilter(b, a, white).astype(np.float32)
    return pink / (np.std(pink) + 1e-8)


def _add_qrn_crashes(x: np.ndarray, sr: int, sig_rms: float) -> np.ndarray:
    """Clustered heavy-tailed lightning impulses (will ring naturally through the IF filter)."""
    n_clusters = np.random.randint(0, 4)
    for _ in range(n_clusters):
        center = np.random.randint(0, len(x))
        # 1 to 6 rapid cracks in a single lightning burst
        for _ in range(np.random.randint(1, 7)):
            pos = center + np.random.randint(-int(0.04 * sr), int(0.04 * sr))
            if 0 <= pos < len(x):
                width = np.random.randint(1, 8)
                end = min(len(x), pos + width)
                amp = np.random.uniform(3.0, 14.0) * sig_rms * np.random.choice([-1.0, 1.0])
                x[pos:end] += amp
    return x


def _add_cw_qrm(x: np.ndarray, sr: int, sig_rms: float) -> np.ndarray:
    """Keyed Morse-like carrier tone with smooth raised-cosine edges and optional slow drift."""
    t = np.arange(len(x), dtype=np.float32) / sr
    f0 = np.random.uniform(600.0, 2500.0)
    drift = np.random.uniform(-10.0, 10.0)
    phase = 2.0 * np.pi * (f0 * t + 0.5 * drift * t * t)
    carrier = np.sin(phase).astype(np.float32)

    # Random dit/dah keying envelope
    env = np.zeros(len(x), dtype=np.float32)
    pos = np.random.randint(0, max(1, len(x) // 4))
    dit = int(sr * np.random.uniform(0.05, 0.09))
    while pos < len(x):
        dur = dit * np.random.choice([1, 3])
        end = min(len(x), pos + dur)
        env[pos:end] = 1.0
        pos = end + dit * np.random.choice([1, 3, 5])

    # Smooth edges (~5 ms) so it sounds like real shaped CW instead of hard clicks
    smooth_len = max(3, int(0.005 * sr))
    kernel = np.hanning(smooth_len).astype(np.float32)
    kernel /= kernel.sum()
    env = np.convolve(env, kernel, mode="same")

    amp = sig_rms * np.random.uniform(0.2, 1.5)
    return x + amp * env * carrier


def _add_ssb_qrm(x: np.ndarray, sr: int, sig_rms: float) -> np.ndarray:
    """Synthetic adjacent-channel SSB chatter (bursty, speech-shaped band-limited energy)."""
    n = len(x)
    # Slow syllable-rate amplitude modulation (~3-6 Hz bursts)
    mod_noise = np.random.normal(0.0, 1.0, size=n).astype(np.float32)
    mod = np.abs(sosfilt(_get_bandpass(sr, 1.5, 6.0, order=2), mod_noise))
    mod = np.clip((mod - np.percentile(mod, 35)) * 2.5, 0.0, 2.0).astype(np.float32)

    # Random overlapping edge of the passband (low edge or high edge)
    if np.random.rand() < 0.5:
        low_f, high_f = np.random.uniform(300, 900), np.random.uniform(1100, 1800)
    else:
        low_f, high_f = np.random.uniform(1600, 2100), np.random.uniform(2300, 2800)

    voice = sosfilt(_get_bandpass(sr, low_f, high_f, order=4), np.random.normal(0, 1, size=n).astype(np.float32))
    voice = voice / (np.std(voice) + 1e-8)

    amp = sig_rms * np.random.uniform(0.25, 1.2)
    return x + amp * mod * voice


def _add_powerline_buzz(x: np.ndarray, sr: int, sig_rms: float) -> np.ndarray:
    """Subtle 60 Hz / 120 Hz / 180 Hz local power-line harmonics."""
    t = np.arange(len(x), dtype=np.float32) / sr
    buzz = np.zeros_like(x)
    for h in (1, 2, 3):
        buzz += (1.0 / h) * np.sin(2.0 * np.pi * (60.0 * h) * t + np.random.uniform(0, 2 * np.pi))
    # Only a small portion survives the SSB filter, but enough to simulate hum
    return x + sig_rms * np.random.uniform(0.05, 0.25) * buzz.astype(np.float32)


def simulate_hf_ssb(
    audio: np.ndarray,
    sr: int = 12000,
    snr_db: float = 6.0,
    freq_offset_hz: float = 0.0,
    multipath: bool = True,
    add_if_filter: bool = True,
    add_agc: bool = True,
    add_qrm: bool = True,
) -> np.ndarray:
    x = audio.astype(np.float32, copy=True)

    # 1. Frequency offset via Hilbert SSB shift
    if abs(freq_offset_hz) > 0.1:
        analytic = hilbert(x)
        t = np.arange(len(x), dtype=np.float32) / sr
        x = np.real(analytic * np.exp(1j * 2.0 * np.pi * freq_offset_hz * t)).astype(np.float32)

    # 2. Multi-path Watterson HF Fading (2 or 3 paths for deep selective notches)
    if multipath:
        n_paths = np.random.choice([2, 3])
        t = np.arange(len(x), dtype=np.float32) / sr
        out = x.copy()
        for _ in range(n_paths - 1):
            delay_s = np.random.uniform(0.0005, 0.004)
            delay_samp = int(delay_s * sr)
            if delay_samp < len(x):
                doppler_hz = np.random.uniform(0.05, 2.0)
                fade = np.random.uniform(0.25, 0.65) + 0.25 * np.sin(
                    2.0 * np.pi * doppler_hz * t + np.random.uniform(0, 2.0 * np.pi)
                )
                delayed = np.zeros_like(x)
                delayed[delay_samp:] = x[:-delay_samp] * fade[:-delay_samp]
                out += delayed
        x = out

    sig_rms = float(np.sqrt(np.mean(x ** 2))) + 1e-6

    # 3. Mix of AWGN + Pink (1/f) Atmospheric Noise
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    pink_mix = np.random.uniform(0.3, 0.8)
    white = np.random.normal(0.0, 1.0, size=x.shape).astype(np.float32)
    pink = _pink_noise(len(x))
    noise = (1.0 - pink_mix) * white + pink_mix * pink
    noise = noise / (np.std(noise) + 1e-8)
    x = x + noise * noise_rms

    # 4. Clustered Lightning Static Crashes (QRN)
    x = _add_qrn_crashes(x, sr, sig_rms)

    # 5. Adjacent-Channel QRM (CW carriers, SSB chatter, powerline hum)
    if add_qrm:
        if np.random.rand() < 0.40:
            x = _add_cw_qrm(x, sr, sig_rms)
        if np.random.rand() < 0.35:
            x = _add_ssb_qrm(x, sr, sig_rms)
        if np.random.rand() < 0.20:
            x = _add_powerline_buzz(x, sr, sig_rms)

    # 6. Realistic Receiver SSB IF Filter (varying width: 2.1 kHz to 2.8 kHz)
    if add_if_filter:
        low_edge = np.random.uniform(200.0, 400.0)
        high_edge = np.random.uniform(2450.0, 2850.0)
        x = sosfilt(_get_bandpass(sr, low_edge, high_edge, order=6), x).astype(np.float32)

    # 7. Fast-attack, slow-decay AGC
    if add_agc:
        alpha = np.random.uniform(0.004, 0.02)
        env = lfilter([alpha], [1.0, -(1.0 - alpha)], np.abs(x)).astype(np.float32)
        env = np.maximum(env, 0.02)
        x = (x / env) * 0.25

    return x


def make_bandlimited_noise(length: int, sr: int = 12000) -> np.ndarray:
    """Realistic empty HF band noise (pink hiss + occasional QRN/CW/SSB)."""
    n = _pink_noise(length) * 0.15
    n = _add_qrn_crashes(n, sr, sig_rms=0.12)
    if np.random.rand() < 0.35:
        n = _add_cw_qrm(n, sr, sig_rms=0.12)
    if np.random.rand() < 0.25:
        n = _add_ssb_qrm(n, sr, sig_rms=0.12)
    return sosfilt(_get_bandpass(sr, 250.0, 2750.0, order=6), n).astype(np.float32)
