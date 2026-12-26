import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, lfilter, lfilter_zi


class PassbandNotchFilter:
    """Real-time stateful bandpass (HPF/LPF) + precision manual notch filter for QRM slicing."""

    def __init__(self, sr: int = 12000):
        self.sr = sr
        self.bp_enabled = False
        self.hpf_hz = 250.0
        self.lpf_hz = 2800.0
        self.notch_enabled = False
        self.notch_hz = 1000.0
        self.notch_q = 28.0
        self._bp_sos = None
        self._bp_zi = None
        self._n_b = None
        self._n_a = None
        self._n_zi = None
        self._rebuild()

    def configure(self, sr: int, bp_enabled: bool, hpf_hz: float, lpf_hz: float, notch_enabled: bool, notch_hz: float):
        changed = (
            sr != self.sr
            or abs(hpf_hz - self.hpf_hz) > 1.0
            or abs(lpf_hz - self.lpf_hz) > 1.0
            or abs(notch_hz - self.notch_hz) > 1.0
        )
        self.sr = sr
        self.bp_enabled = bool(bp_enabled)
        self.hpf_hz = float(np.clip(hpf_hz, 40.0, sr * 0.40))
        self.lpf_hz = float(np.clip(lpf_hz, self.hpf_hz + 150.0, sr * 0.47))
        self.notch_enabled = bool(notch_enabled)
        self.notch_hz = float(np.clip(notch_hz, 80.0, sr * 0.46))
        if changed:
            self._rebuild()

    def _rebuild(self):
        nyq = self.sr * 0.5
        self._bp_sos = butter(4, [self.hpf_hz / nyq, self.lpf_hz / nyq], btype="bandpass", output="sos")
        self._bp_zi = sosfilt_zi(self._bp_sos) * 0.0
        self._n_b, self._n_a = iirnotch(self.notch_hz / nyq, self.notch_q)
        self._n_zi = lfilter_zi(self._n_b, self._n_a) * 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0 or (not self.bp_enabled and not self.notch_enabled):
            return x
        y = x.astype(np.float64, copy=False)
        if self.bp_enabled and self._bp_sos is not None:
            y, self._bp_zi = sosfilt(self._bp_sos, y, zi=self._bp_zi)
        if self.notch_enabled and self._n_b is not None:
            y, self._n_zi = lfilter(self._n_b, self._n_a, y, zi=self._n_zi)
        return y.astype(np.float32)
