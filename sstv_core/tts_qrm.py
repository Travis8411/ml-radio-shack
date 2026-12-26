import os
import subprocess
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, resample_poly, hilbert

PHRASES = [
    "CQ CQ CQ this is whiskey four alpha bravo charlie calling CQ twenty meters.",
    "Thanks for the five nine report, the rig here is a hundred watts into a dipole.",
    "Standing by, looking for anyone else on frequency, over.",
    "You are a little bit low on the band, try shifting up about two hundred hertz.",
    "QSL on the name and the weather down there in Florida, back to you.",
    "Testing one two three four five, audio check, nothing heard.",
]


def _build_tts_pool(cache_dir: str = "tts_cache", sr: int = 12000, model: str = "en_US-lessac-medium"):
    os.makedirs(cache_dir, exist_ok=True)
    clips = []
    for idx, text in enumerate(PHRASES):
        wav_path = os.path.join(cache_dir, f"qrm_{idx}.wav")
        if not os.path.exists(wav_path):
            subprocess.run(
                ["python3", "-m", "piper", "-m", model, "-f", wav_path, "--", text],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        src_sr, data = wavfile.read(wav_path)
        audio = data.astype(np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio /= (np.max(np.abs(audio)) + 1e-6)
        if src_sr != sr:
            audio = resample_poly(audio, sr, src_sr).astype(np.float32)
        clips.append(audio)
    return clips


_POOL = None


def get_tts_pool(sr: int = 12000):
    global _POOL
    if _POOL is None:
        _POOL = _build_tts_pool(sr=sr)
    return _POOL


def distort_ssb_voice(voice: np.ndarray, sr: int = 12000, severity: float = 0.5) -> np.ndarray:
    """
    severity in [0.0, 1.0]:
      0.0 -> clean adjacent SSB voice
      0.5 -> typical over-compressed, slightly mistuned ham QSO
      1.0 -> heavily clipped, splattering, off-frequency SSB QRM
    """
    x = voice.copy().astype(np.float32)

    # 1. Frequency shift (SSB mistuning)
    shift_hz = np.random.uniform(-450.0, 450.0) * (0.3 + 0.7 * severity)
    t = np.arange(len(x), dtype=np.float32) / sr
    analytic = hilbert(x)
    x = np.real(analytic * np.exp(1j * 2.0 * np.pi * shift_hz * t)).astype(np.float32)

    # 2. Bandpass filter (300–2700 Hz, tighter at higher severity)
    low = np.random.uniform(250.0, 700.0)
    high = np.random.uniform(1800.0, 2900.0)
    sos = butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
    x = sosfilt(sos, x).astype(np.float32)

    # 3. Overdrive / ALC clipping distortion
    drive = 1.0 + severity * np.random.uniform(2.0, 10.0)
    x = np.tanh(drive * x) / np.tanh(drive)

    # 4. Random speech-envelope fading
    if np.random.rand() < 0.7:
        f_fade = np.random.uniform(0.3, 2.5)
        depth = 0.3 + 0.6 * severity
        env = 1.0 - depth * 0.5 * (1.0 + np.sin(2.0 * np.pi * f_fade * t + np.random.uniform(0, 6.28)))
        x *= env.astype(np.float32)

    x /= (np.max(np.abs(x)) + 1e-6)
    return x


def add_tts_qrm(
    signal: np.ndarray,
    sr: int = 12000,
    sir_db_range=(-2.0, 12.0),
    severity_range=(0.2, 1.0),
) -> np.ndarray:
    """Mixes a distorted TTS voice burst into `signal` at a random offset."""
    pool = get_tts_pool(sr)
    clip = pool[np.random.randint(0, len(pool))]
    severity = float(np.random.uniform(*severity_range))
    qrm = distort_ssb_voice(clip, sr=sr, severity=severity)

    # Tile or slice to match signal length
    n = len(signal)
    if len(qrm) < n:
        pad_start = np.random.randint(0, n - len(qrm) + 1)
        buf = np.zeros(n, dtype=np.float32)
        buf[pad_start:pad_start + len(qrm)] = qrm
        qrm = buf
    else:
        start = np.random.randint(0, len(qrm) - n + 1)
        qrm = qrm[start:start + n]

    sig_rms = float(np.sqrt(np.mean(signal ** 2)) + 1e-8)
    qrm_rms = float(np.sqrt(np.mean(qrm ** 2)) + 1e-8)
    sir_db = float(np.random.uniform(*sir_db_range))
    target_qrm_rms = sig_rms / (10.0 ** (sir_db / 20.0))
    return (signal + qrm * (target_qrm_rms / qrm_rms)).astype(np.float32)
