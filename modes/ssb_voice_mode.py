import glob
import os
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, resample_poly

_VOICE_CACHE: list[np.ndarray] | None = None


def _load_voice_pool(cache_dir: str = "tts_cache", target_sr: int = 12000) -> list[np.ndarray]:
    global _VOICE_CACHE
    if _VOICE_CACHE is not None:
        return _VOICE_CACHE

    wavs = sorted(glob.glob(os.path.join(cache_dir, "*.wav")))
    pool = []
    b, a = butter(3, [300.0 / (target_sr / 2.0), 2700.0 / (target_sr / 2.0)], btype="band")

    for path in wavs:
        sr, data = wavfile.read(path)
        x = data.astype(np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        x /= (np.max(np.abs(x)) + 1e-6)
        if sr != target_sr:
            x = resample_poly(x, target_sr, sr).astype(np.float32)
        x = filtfilt(b, a, x).astype(np.float32)
        x /= (np.max(np.abs(x)) + 1e-6)
        pool.append(x)

    _VOICE_CACHE = pool
    return pool


def make_ssb_voice_segment(
    win_len: int,
    sr: int = 12000,
    cache_dir: str = "tts_cache",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Returns a clean 300–2700 Hz bandlimited speech segment of length win_len."""
    if rng is None:
        rng = np.random.default_rng()

    pool = _load_voice_pool(cache_dir=cache_dir, target_sr=sr)
    if not pool:
        raise RuntimeError(f"No WAV files found in '{cache_dir}' for SSB Voice training.")

    clip = pool[int(rng.integers(0, len(pool)))]
    if len(clip) < win_len:
        reps = (win_len // len(clip)) + 1
        clip = np.tile(clip, reps)

    start = int(rng.integers(0, max(1, len(clip) - win_len + 1)))
    return (0.85 * clip[start:start + win_len]).astype(np.float32)
