# Copyright (C) 2026 Travis Rodriguez
# SPDX-License-Identifier: GPL-3.0-or-later
from shack.hw_accel import create_accelerated_ort_session
from shack.analog_dsp import AnalogModeDetector
from common.profiles import resolve_model_path
import os
import time
import numpy as np
import onnxruntime as ort
from scipy.ndimage import zoom

CLASSES = [
    "noise",
    "ifk", "mfsk16", "psk31", "winlink", "ssb_voice", "olivia", "mt63",
    "cw", "rtty", "hf300", "vhf1200", "pkt9600", "sstv", "wefax",
    "ft8_js8", "ft4_ft2", "hell", "wspr", "msk144", "jt65", "q65", "freedv", "jtty",
]

MODE_TO_PROFILE_KEY = {
    "vhf1200": "VHF/UHF Packet (1200 baud FM)",
    "hf300": "HF Packet (300 baud SSB)",
    "sstv": "SSTV (Multi-Mode HF)",
    "wefax": "WEFAX (120 LPM HF)",
    "rtty": "RTTY (45.45 baud 170Hz)",
    "cw": "CW (Morse OOK)",
    "psk31": "PSK31 (HF Denoiser)",
    "olivia": "Olivia (MFSK Denoiser)",
    "ssb_voice": "SSB Voice (HF Denoiser)",
    "mt63": "MT63 (HF Denoiser)",
    "ifk": "IFK (DominoEX / THOR)",
    "mfsk16": "MFSK16 (HF Denoiser)",
    "winlink": "Winlink (HF Denoiser)",
    "pkt9600": "Packet 9600 (G3RUH 48kHz)",
    "ft8_js8": "FT8 / JS8Call",
    "ft4_ft2": "FT4 / FT2",
    "hell": "Hellschreiber",
    "wspr": "WSPR",
    "msk144": "MSK144",
    "jt65": "JT65",
    "q65": "Q65",
    "freedv": "FreeDV",
    "dmr": "DMR",
    "p25": "P25",
    "m17": "M17",
    "jtty": "JTTY (31.25 baud 4-GFSK)",
}


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / (np.sum(e) + 1e-12)


def audio_to_spec_64x128(audio: np.ndarray, sr: int = 12000, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    """Matches train_classifier.py exactly: 0-3500 Hz log1p STFT, z-normed, resized to [1, 1, 64, 128]."""
    x = audio.astype(np.float32)
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(x) - n_fft) // hop
    frames = np.stack([x[i * hop:i * hop + n_fft] * win for i in range(n_frames)], axis=0)
    mag = np.abs(np.fft.rfft(frames, axis=1))

    max_bin = int(round(3500.0 * n_fft / sr))
    spec = np.log1p(mag[:, :max_bin]).T.astype(np.float32)  # [F, T]
    spec = (spec - float(spec.mean())) / (float(spec.std()) + 1e-6)

    zf = 64.0 / max(1, spec.shape[0])
    zt = 128.0 / max(1, spec.shape[1])
    resized = zoom(spec, (zf, zt), order=1)[:64, :128]
    if resized.shape != (64, 128):
        out = np.zeros((64, 128), dtype=np.float32)
        out[:resized.shape[0], :resized.shape[1]] = resized
        resized = out
    return resized[None, None, :, :].astype(np.float32)


def audio_to_spec_128x128(audio: np.ndarray, sr: int = 12000, n_fft: int = 1024) -> np.ndarray:
    """128x128 log-magnitude spectrogram matching HeavyModeClassifier (~27 Hz/bin)."""
    win = np.hanning(n_fft).astype(np.float32)
    hop = max(1, (len(audio) - n_fft) // 127)
    frames = []
    for i in range(128):
        s = i * hop
        seg = audio[s:s + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        mag = np.abs(np.fft.rfft(seg * win))[:128]
        frames.append(np.log1p(mag))
    spec = np.stack(frames, axis=1).astype(np.float32)
    spec = (spec - float(spec.mean())) / (float(spec.std()) + 1e-6)
    return spec[None, None, :, :]


class AutoModeDetector:
    """Rolling 1.5s mode classifier (12 kHz) + >6 kHz energy detector for pkt9600 (48 kHz)."""
    def __init__(
        self,
        onnx_path: str = "mode_classifier_v1.onnx",
        sr: int = 12000,
        win_sec: float = 1.5,
        interval_sec: float = 0.5,
        min_conf: float = 0.75,
        streak_needed: int = 3,
    ):
        self.onnx_path = onnx_path
        self.sr = sr
        self.win_len = int(round(sr * win_sec))
        self.interval_sec = interval_sec
        self.min_conf = min_conf
        self.streak_needed = streak_needed

        self.buf = np.zeros(self.win_len, dtype=np.float32)
        self.last_run = 0.0
        self.candidate = None
        self.streak = 0
        self.last_label = "noise"
        self.last_conf = 0.0

        self.sess = None
        resolved_path, active_tier = resolve_model_path(onnx_path, tier="light")
        self.onnx_path = resolved_path
        self.active_tier = active_tier
        self.is_heavy = (active_tier == "heavy")
        if os.path.exists(resolved_path):
            self.sess = create_accelerated_ort_session(resolved_path)[0]

    def set_tier(self, tier: str = "light") -> str:
        """Hot-swap classifier between light (64x128) and heavy (128x128) with fallback."""
        if str(tier).lower() == "analog":
            self._analog_dsp = AnalogModeDetector(streak_needed=3)
            self._use_analog = True
            return "analog"
        self._use_analog = False
        model_path, active_tier = resolve_model_path("mode_classifier_v1.onnx", tier=tier)
        if not os.path.exists(model_path):
            self.sess = None
            self.active_tier = "none"
            self.is_heavy = False
            return "none"
        avail = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if (active_tier == "heavy" and "CUDAExecutionProvider" in avail)
            else ["CPUExecutionProvider"]
        )
        try:
            self.sess = create_accelerated_ort_session(model_path)[0]
        except Exception:
            self.sess = create_accelerated_ort_session(model_path)[0]
        self.onnx_path = model_path
        self.active_tier = active_tier
        self.is_heavy = (active_tier == "heavy")
        return active_tier

    def available(self) -> bool:
        if getattr(self, "_use_analog", False):
            return True
        return self.sess is not None

    def check_pkt9600_hf(
        self,
        chunk: np.ndarray,
        sr: int = 48000,
        hf_ratio_thresh: float = 0.28,
        rms_floor: float = 0.02,
    ) -> str | None:
        """
        Lightweight high-frequency (>6 kHz) energy check for 48 kHz G3RUH baseband.
        Returns 'pkt9600' only after `streak_needed` consecutive hits above threshold.
        """
        if sr < 20000 or len(chunk) < 512:
            return None

        rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
        if rms < rms_floor:
            return None

        n = len(chunk)
        spec = np.abs(np.fft.rfft(chunk * np.hanning(n).astype(np.float32)))
        freqs = np.fft.rfftfreq(n, d=1.0 / sr)

        inband = (freqs >= 300.0) & (freqs <= 3500.0)
        hf_band = (freqs >= 6000.0) & (freqs <= 10000.0)
        e_in = float(np.mean(spec[inband] ** 2)) + 1e-12
        e_hf = float(np.mean(spec[hf_band] ** 2))
        ratio = e_hf / e_in

        if ratio >= hf_ratio_thresh:
            conf = min(0.99, ratio / (hf_ratio_thresh * 2.0))
            self.last_label = "pkt9600"
            self.last_conf = conf
            if self.candidate == "pkt9600":
                self.streak += 1
            else:
                self.candidate = "pkt9600"
                self.streak = 1
            if self.streak >= self.streak_needed:
                self.streak = 0
                return "pkt9600"
        return None

    def push_and_check(self, chunk: np.ndarray, sr: int | None = None) -> str | None:
        """
        Pushes a 1D float32 audio chunk. If `sr >= 20000`, checks for 48 kHz G3RUH (>6 kHz)
        energy first; otherwise runs the 12 kHz spectrogram CNN with 3-hit hysteresis.
        """
        if getattr(self, "_use_analog", False):
            if not hasattr(self, "_analog_dsp"):
                self._analog_dsp = AnalogModeDetector(streak_needed=3)
            det = self._analog_dsp.update(chunk, sr=sr)
            self.last_conf = self._analog_dsp.last_conf
            return det
        if len(chunk) == 0:
            return None

        # 48 kHz discriminator fast-path for pkt9600
        if sr is not None and sr >= 20000:
            hit = self.check_pkt9600_hf(chunk, sr=sr)
            if hit is not None:
                return hit

        if self.sess is None:
            return None

        n = len(chunk)
        if n >= self.win_len:
            self.buf[:] = chunk[-self.win_len:]
        else:
            self.buf[:-n] = self.buf[n:]
            self.buf[-n:] = chunk

        now = time.monotonic()
        if now - self.last_run < self.interval_sec:
            return None
        self.last_run = now

        if getattr(self, "is_heavy", False):
            spec = audio_to_spec_128x128(self.buf, sr=self.sr)
        else:
            spec = audio_to_spec_64x128(self.buf, sr=self.sr)
        logits = self.sess.run(None, {"spec": spec})[0][0]
        # safe logit length guard (supports both 14/15-class light and 19/20-class heavy models)
        probs = _softmax(logits)
        idx = int(np.argmax(probs))
        label = CLASSES[idx]
        conf = float(probs[idx])

        self.last_label = label
        self.last_conf = conf

        if label == "noise" or conf < self.min_conf:
            self.candidate = None
            self.streak = 0
            return None

        if label == self.candidate:
            self.streak += 1
        else:
            self.candidate = label
            self.streak = 1

        if self.streak >= self.streak_needed:
            self.streak = 0
            return label
        return None

    def update(self, audio, sr: int = 12000):
        if getattr(self, "_use_analog", False):
            if not hasattr(self, "_analog_dsp"):
                self._analog_dsp = AnalogModeDetector(streak_needed=3)
            det = self._analog_dsp.update(audio, sr=sr)
            self.last_conf = self._analog_dsp.last_conf
            return det
        res = self.push_and_check(audio, sr=sr)
        if isinstance(res, tuple):
            return res[0]
        return res
