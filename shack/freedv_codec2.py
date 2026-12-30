"""Native ctypes FreeDV modem/vocoder wrapper using system libcodec2.so.1.2."""
from __future__ import annotations
import ctypes
import ctypes.util
import numpy as np
from scipy.signal import resample_poly

_FREEDV_MODES = {
    "1600": 0,
    "700D": 7,
    "700E": 13,
}


def find_libcodec2() -> str | None:
    p = ctypes.util.find_library("codec2")
    if p:
        return p
    for cand in (
        "/usr/lib/x86_64-linux-gnu/libcodec2.so.1.2",
        "/usr/lib/x86_64-linux-gnu/libcodec2.so",
        "/usr/local/lib/libcodec2.so",
    ):
        try:
            ctypes.CDLL(cand)
            return cand
        except OSError:
            continue
    return None


def _resample(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if int(src_sr) == int(dst_sr) or len(wav) == 0:
        return np.ascontiguousarray(wav, dtype=np.float32)
    g = int(np.gcd(int(src_sr), int(dst_sr)))
    return np.ascontiguousarray(
        resample_poly(wav.astype(np.float64), int(dst_sr) // g, int(src_sr) // g),
        dtype=np.float32,
    )


class FreeDVCodec2:
    """Real-time FreeDV 1600 / 700D / 700E TX/RX via libcodec2."""

    def __init__(self, mode: str = "700D"):
        self.lib_path = find_libcodec2()
        self.mode = self._parse_mode(mode)
        self.available = False
        self._lib = None
        self._h = None
        self.modem_sr = 8000
        self.n_speech = 0
        self.n_modem_max = 0
        self._rx_buf = np.zeros(0, dtype=np.int16)
        if not self.lib_path:
            return
        try:
            lib = ctypes.CDLL(self.lib_path)
            lib.freedv_open.argtypes = [ctypes.c_int]
            lib.freedv_open.restype = ctypes.c_void_p
            lib.freedv_close.argtypes = [ctypes.c_void_p]
            lib.freedv_get_modem_sample_rate.argtypes = [ctypes.c_void_p]
            lib.freedv_get_modem_sample_rate.restype = ctypes.c_int
            lib.freedv_get_n_speech_samples.argtypes = [ctypes.c_void_p]
            lib.freedv_get_n_speech_samples.restype = ctypes.c_int
            lib.freedv_get_n_max_modem_samples.argtypes = [ctypes.c_void_p]
            lib.freedv_get_n_max_modem_samples.restype = ctypes.c_int
            lib.freedv_nin.argtypes = [ctypes.c_void_p]
            lib.freedv_nin.restype = ctypes.c_int
            lib.freedv_tx.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int16),
                ctypes.POINTER(ctypes.c_int16),
            ]
            lib.freedv_rx.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int16),
                ctypes.POINTER(ctypes.c_int16),
            ]
            lib.freedv_rx.restype = ctypes.c_int
            if hasattr(lib, 'freedv_set_squelch_en'):
                lib.freedv_set_squelch_en.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._lib = lib
            self.set_mode(self.mode)
        except Exception:
            self.available = False

    @staticmethod
    def _parse_mode(mode: str) -> str:
        u = (mode or "700D").upper()
        for k in ("700E", "700D", "1600"):
            if k in u:
                return k
        return "700D"

    def set_mode(self, mode: str):
        self.close()
        self.mode = self._parse_mode(mode)
        if self._lib is None:
            return
        h = self._lib.freedv_open(_FREEDV_MODES[self.mode])
        if h:
            self._h = h
            if hasattr(self._lib, 'freedv_set_squelch_en'):
                self._lib.freedv_set_squelch_en(self._h, 0)
            self.modem_sr = int(self._lib.freedv_get_modem_sample_rate(h))
            self.n_speech = int(self._lib.freedv_get_n_speech_samples(h))
            self.n_modem_max = int(self._lib.freedv_get_n_max_modem_samples(h))
            self._rx_buf = np.zeros(0, dtype=np.int16)
            self.available = True
        else:
            self.available = False

    def encode_speech(self, speech: np.ndarray, sr: int = 12000) -> np.ndarray:
        """Modulate float32 speech samples into FreeDV modem audio at `sr`."""
        if not self.available or self._h is None or len(speech) == 0:
            return np.zeros(0, dtype=np.float32)
        s8 = _resample(speech, sr, self.modem_sr)
        pcm = (np.clip(s8, -1.0, 1.0) * 32767.0).astype(np.int16)
        out_chunks = []
        n_sp = self.n_speech
        out_buf = (ctypes.c_int16 * self.n_modem_max)()
        for i in range(0, len(pcm), n_sp):
            blk = pcm[i:i + n_sp]
            if len(blk) < n_sp:
                blk = np.pad(blk, (0, n_sp - len(blk)))
            in_ptr = blk.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
            self._lib.freedv_tx(self._h, out_buf, in_ptr)
            out_chunks.append(np.ctypeslib.as_array(out_buf).copy())
        if not out_chunks:
            return np.zeros(0, dtype=np.float32)
        mod8 = np.concatenate(out_chunks).astype(np.float32) / 32768.0
        return _resample(mod8, self.modem_sr, sr)

    def decode_modem(self, modem_audio: np.ndarray, sr: int = 12000) -> np.ndarray:
        """Demodulate float32 FreeDV modem audio into float32 speech at `sr`."""
        if not self.available or self._h is None or len(modem_audio) == 0:
            return np.zeros(0, dtype=np.float32)
        m8 = _resample(modem_audio, sr, self.modem_sr)
        pcm = (np.clip(m8, -1.0, 1.0) * 32767.0).astype(np.int16)
        self._rx_buf = np.concatenate([self._rx_buf, pcm])
        out_chunks = []
        sp_buf = (ctypes.c_int16 * self.n_speech)()
        while True:
            nin = int(self._lib.freedv_nin(self._h))
            if len(self._rx_buf) < nin:
                break
            chunk = np.ascontiguousarray(self._rx_buf[:nin], dtype=np.int16)
            self._rx_buf = self._rx_buf[nin:]
            in_ptr = chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
            nout = int(self._lib.freedv_rx(self._h, sp_buf, in_ptr))
            if nout > 0:
                out_chunks.append(np.ctypeslib.as_array(sp_buf)[:nout].copy())
        if not out_chunks:
            return np.zeros(0, dtype=np.float32)
        sp8 = np.concatenate(out_chunks).astype(np.float32) / 32768.0
        return _resample(sp8, self.modem_sr, sr)

    def close(self):
        if self._lib is not None and self._h is not None:
            try:
                self._lib.freedv_close(self._h)
            except Exception:
                pass
            self._h = None
        self.available = False

    def __del__(self):
        self.close()
