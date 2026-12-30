import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi, sosfilt, sosfilt_zi

WEAK_SIG_FAMILIES = {"ft8_js8", "js8", "ft4_ft2", "wspr", "jt65", "q65", "msk144"}
LINEAR_ONLY_FAMILIES = WEAK_SIG_FAMILIES | {
    "winlink", "freedv", "dmr", "p25", "m17", "pkt9600", "vhf1200", "hf300",
}
PHASE_OR_MFSK_NO_NR = {"psk31", "mt63", "olivia", "ifk", "mfsk16", "sstv", "wefax", "cw", "rtty", "jtty"}

_HANN_CACHE: dict[int, np.ndarray] = {}


def cached_hann(n: int) -> np.ndarray:
    w = _HANN_CACHE.get(n)
    if w is None:
        w = np.hanning(n).astype(np.float32)
        if len(_HANN_CACHE) < 32:
            _HANN_CACHE[n] = w
    return w


def get_analog_bandpass(family: str, variant: str = "", center_hz: float = 1500.0, sr: int = 12000) -> tuple[float, float, str]:
    """Return (lo_hz, hi_hz, filter_kind) matched to each mode & variant without any ML."""
    v = (variant or "").upper()
    nyq = sr * 0.5

    if family == "cw":
        bw = 260.0 if "32" in v else 180.0
        lo, hi, kind = center_hz - bw, center_hz + bw, "bpf"
    elif family == "rtty":
        shift = 850.0 if "850" in v else 170.0
        half = shift * 0.5 + 140.0
        lo, hi, kind = center_hz - half, center_hz + half, "twin_peak"
    elif family == "psk31":
        half = 180.0 if "125" in v else (120.0 if "63" in v else 85.0)
        lo, hi, kind = center_hz - half, center_hz + half, "bpf"
    elif family == "olivia":
        bw = 1000.0 if "1000" in v else (500.0 if "500" in v else 250.0)
        lo, hi, kind = center_hz - bw * 0.58, center_hz + bw * 0.58, "bpf"
    elif family == "mt63":
        bw = 500.0 if "500" in v else (1000.0 if "1000" in v else 2000.0)
        lo, hi, kind = center_hz - bw * 0.55, center_hz + bw * 0.55, "bpf"
    elif family == "ifk":
        bw = 420.0 if ("22" in v or "FSQ-6" in v) else 280.0
        lo, hi, kind = center_hz - bw * 0.65, center_hz + bw * 0.65, "bpf"
    elif family == "mfsk16":
        bw = 1300.0 if "64" in v else (650.0 if "32" in v else 360.0)
        lo, hi, kind = center_hz - bw * 0.6, center_hz + bw * 0.6, "bpf"
    elif family == "hell":
        half = 260.0 if "FSK" in v else 140.0
        lo, hi, kind = center_hz - half, center_hz + half, "bpf"
    elif family == "sstv":
        lo, hi, kind = 1000.0, 2550.0, "bpf"
    elif family == "wefax":
        lo, hi, kind = 1300.0, 2500.0, "bpf"
    elif family == "hf300":
        lo, hi, kind = (1950.0, 2480.0, "bpf") if "2110" in v else (1420.0, 1980.0, "bpf")
    elif family == "vhf1200":
        lo, hi, kind = 980.0, 2450.0, "bpf"
    elif family == "pkt9600":
        lo, hi, kind = 120.0, min(5800.0, nyq * 0.90), "bpf"
    elif family in ("dmr", "p25", "m17"):
        lo, hi, kind = 60.0, min(6800.0, nyq * 0.90), "bpf"
    elif family == "wspr":
        lo, hi, kind = 1340.0, 1660.0, "bpf"
    elif family == "msk144":
        lo, hi, kind = 600.0, 2400.0, "bpf"
    elif family == "freedv":
        if "2400" in v:
            lo, hi, kind = 250.0, min(5200.0, nyq * 0.90), "bpf"
        elif "2020" in v:
            lo, hi, kind = 450.0, 2550.0, "bpf"
        elif "700D" in v:
            lo, hi, kind = 950.0, 2050.0, "bpf"
        else:
            lo, hi, kind = 720.0, 2280.0, "bpf"
    elif family == "winlink":
        lo, hi, kind = (1200.0, 1800.0, "bpf") if "500" in v else (300.0, 2750.0, "bpf")
    elif family == "ssb_voice":
        if "NARROW" in v:
            lo, hi, kind = 320.0, 2200.0, "bpf"
        elif "ESSB" in v:
            lo, hi, kind = 180.0, 3400.0, "bpf"
        elif "AM" in v:
            lo, hi, kind = 180.0, min(3800.0, nyq * 0.90), "bpf"
        elif "FM" in v:
            lo, hi, kind = 280.0, 3000.0, "bpf"
        else:
            lo, hi, kind = 280.0, 2700.0, "bpf"
    else:
        lo, hi, kind = 200.0, 2850.0, "bpf"

    lo = float(max(40.0, min(lo, nyq * 0.82)))
    hi = float(max(lo + 60.0, min(hi, nyq * 0.94)))
    return lo, hi, kind


class AnalogDSPChain:
    """Fast vectorized classical (zero-ML) DSP prefilter: NB + Mode BPF/Twin-Peak + Spectral Sub + AGC."""

    def __init__(self, sr: int = 12000):
        self.sr = sr
        self._cfg_key = None
        self._sos_main = None
        self._zi_main = None
        self._sos_mark = None
        self._zi_mark = None
        self._sos_space = None
        self._zi_space = None
        self._de_b = np.array([0.35], dtype=np.float32)
        self._de_a = np.array([1.0, -0.65], dtype=np.float32)
        self._de_zi = lfilter_zi(self._de_b, self._de_a).astype(np.float32) * 0.0
        self._noise_mag: np.ndarray | None = None
        self._agc_gain = 1.0

    def reset(self):
        self._cfg_key = None
        self._noise_mag = None
        self._agc_gain = 1.0
        self._de_zi.fill(0.0)

    def _ensure_filters(self, sr: int, family: str, variant: str, center_hz: float):
        lo, hi, kind = get_analog_bandpass(family, variant, center_hz, sr)
        key = (sr, int(lo), int(hi), kind, int(center_hz), "850" in (variant or ""))
        if key == self._cfg_key:
            return kind
        self._cfg_key = key
        self.sr = sr
        nyq = sr * 0.5
        self._sos_main = butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        self._zi_main = sosfilt_zi(self._sos_main) * 0.0
        if kind == "twin_peak":
            shift = 850.0 if "850" in (variant or "") else 170.0
            m_hz = float(np.clip(center_hz - shift * 0.5, 160.0, nyq * 0.88))
            s_hz = float(np.clip(center_hz + shift * 0.5, 160.0, nyq * 0.88))
            self._sos_mark = butter(3, [max(50.0, m_hz - 95.0) / nyq, min(nyq * 0.94, m_hz + 95.0) / nyq], btype="bandpass", output="sos")
            self._zi_mark = sosfilt_zi(self._sos_mark) * 0.0
            self._sos_space = butter(3, [max(50.0, s_hz - 95.0) / nyq, min(nyq * 0.94, s_hz + 95.0) / nyq], btype="bandpass", output="sos")
            self._zi_space = sosfilt_zi(self._sos_space) * 0.0
        else:
            self._sos_mark = self._sos_space = None
        return kind

    def _noise_blanker(self, x: np.ndarray) -> np.ndarray:
        med = float(np.median(np.abs(x)) + 1e-5)
        thresh = max(0.02, 5.5 * med)
        mask = np.abs(x) > thresh
        if np.any(mask):
            y = x.copy()
            ay = np.abs(y[mask])
            y[mask] = np.sign(y[mask]) * (thresh + 0.15 * (ay - thresh))
            return y
        return x

    def _spectral_subtract(self, x: np.ndarray, beta: float = 1.15, floor: float = 0.22) -> np.ndarray:
        n = len(x)
        win = cached_hann(n)
        spec = np.fft.rfft(x * win)
        mag = np.abs(spec)
        if self._noise_mag is None or len(self._noise_mag) != len(mag):
            self._noise_mag = np.maximum(mag * 0.5, 1e-5).astype(np.float32)
        else:
            lower = mag < self._noise_mag
            self._noise_mag[lower] = 0.85 * self._noise_mag[lower] + 0.15 * mag[lower]
            self._noise_mag[~lower] = 0.992 * self._noise_mag[~lower] + 0.008 * mag[~lower]
        gain = np.maximum(floor, 1.0 - beta * (self._noise_mag / (mag + 1e-6)))
        y = np.fft.irfft(spec * gain, n=n).astype(np.float32)
        return np.clip(y * 1.45, -1.0, 1.0)

    def process(
        self,
        audio: np.ndarray,
        sr: int,
        family: str,
        variant: str = "",
        center_hz: float = 1500.0,
        enable_nb: bool = True,
        enable_nr: bool = True,
        enable_agc: bool = True,
        deemph: bool = False,
    ) -> np.ndarray:
        if len(audio) < 8:
            return np.ascontiguousarray(audio, dtype=np.float32)
        x = np.ascontiguousarray(audio, dtype=np.float32)

        if enable_nb and family not in LINEAR_ONLY_FAMILIES and family not in ("sstv", "wefax", "cw"):
            x = self._noise_blanker(x)

        kind = self._ensure_filters(sr, family, variant, center_hz)
        x64 = x.astype(np.float64, copy=False)
        if kind == "twin_peak" and self._sos_mark is not None and self._sos_space is not None:
            ym, self._zi_mark = sosfilt(self._sos_mark, x64, zi=self._zi_mark)
            ys, self._zi_space = sosfilt(self._sos_space, x64, zi=self._zi_space)
            y = (0.72 * (ym + ys)).astype(np.float32)
        else:
            yf, self._zi_main = sosfilt(self._sos_main, x64, zi=self._zi_main)
            y = yf.astype(np.float32)

        if deemph and family in ("vhf1200", "pkt9600"):
            y, self._de_zi = lfilter(self._de_b, self._de_a, y, zi=self._de_zi)
            y = y.astype(np.float32, copy=False)

        if enable_nr and family not in LINEAR_ONLY_FAMILIES and family not in PHASE_OR_MFSK_NO_NR:
            y = self._spectral_subtract(y)

        if enable_agc and family not in LINEAR_ONLY_FAMILIES:
            rms = float(np.sqrt(np.mean(y * y)) + 1e-6)
            target_rms = 0.14 if family in ("ssb_voice", "freedv") else 0.18
            desired = float(np.clip(target_rms / rms, 0.25, 8.0))
            rate = 0.35 if desired < self._agc_gain else 0.06
            self._agc_gain += rate * (desired - self._agc_gain)
            y = y * np.float32(self._agc_gain)

        peak = float(np.max(np.abs(y)))
        if peak > 0.90:
            if family in ("sstv", "wefax"):
                # Keep FM envelope strictly linear (avoid tanh odd-harmonic carrier ripple)
                y = y * np.float32(0.92 / peak)
            else:
                y = np.tanh(y * np.float32(1.15)) * np.float32(0.92)
        return np.ascontiguousarray(y, dtype=np.float32)


class AnalogModeDetector:
    """Pure-DSP heuristic mode classifier (zero ML) with 3-hit hysteresis for tier='analog'."""

    def __init__(self, sr: int = 12000, streak_needed: int = 3):
        self.sr = sr
        self.streak_needed = streak_needed
        self._last_guess: str | None = None
        self._streak = 0
        self.last_conf = 0.0

    def update(self, audio: np.ndarray, sr: int | None = None, shared_spec: tuple[np.ndarray, np.ndarray] | None = None) -> str | None:
        sr = sr or self.sr
        if len(audio) < 512:
            return None
        rms = float(np.sqrt(np.mean(audio * audio)))
        if rms < 0.015:
            return None

        if shared_spec is not None:
            freqs, mag = shared_spec
            pwr = mag * mag
        else:
            n = len(audio)
            pwr = np.abs(np.fft.rfft(audio * cached_hann(n))) ** 2
            freqs = np.fft.rfftfreq(n, 1.0 / sr)

        mask = (freqs >= 150.0) & (freqs <= min(3200.0, sr * 0.46))
        f_sub, p_sub = freqs[mask], pwr[mask]
        if len(p_sub) < 16:
            return None

        tot = float(np.sum(p_sub) + 1e-12)
        cdf = np.cumsum(p_sub) / tot
        bw90 = float(f_sub[np.searchsorted(cdf, 0.95)] - f_sub[np.searchsorted(cdf, 0.05)])

        def band_p(lo: float, hi: float) -> float:
            m = (freqs >= lo) & (freqs <= hi)
            return float(np.mean(pwr[m])) if np.any(m) else 0.0

        guess, conf = None, 0.55
        if band_p(1140, 1260) > 3.0 * band_p(1350, 1450) and band_p(1840, 1960) > 3.0 * band_p(1600, 1750):
            guess, conf = "sstv", 0.78
        elif band_p(1100, 1300) > 2.0 * band_p(1500, 1800) and band_p(2100, 2300) > 2.0 * band_p(1500, 1800):
            guess, conf = "vhf1200", 0.74
        elif bw90 < 120.0:
            guess, conf = "cw", 0.70
        elif 140.0 <= bw90 <= 380.0:
            guess, conf = "rtty", 0.60
        elif bw90 > 1350.0:
            guess, conf = "ssb_voice", 0.64
        elif 1380.0 <= float(f_sub[np.argmax(p_sub)]) <= 1620.0 and bw90 < 240.0:
            guess, conf = "wspr", 0.52

        self.last_conf = conf if guess else 0.0
        if not guess:
            return None
        if guess == self._last_guess:
            self._streak += 1
        else:
            self._last_guess = guess
            self._streak = 1
        if self._streak >= self.streak_needed:
            self._streak = 0
            return guess
        return None
