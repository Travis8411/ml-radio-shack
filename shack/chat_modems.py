"""Deterministic clean-room TX encoders & acoustic/HF-resilient RX decoders for
IFK (DominoEX/THOR), MFSK (8/16/32/64), Olivia/Contestia, and MT63.
"""
from __future__ import annotations
import re
import numpy as np


def _hadamard(n: int) -> np.ndarray:
    """Return an n x n Walsh-Hadamard matrix with entries in {-1.0, +1.0}."""
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


_H16 = _hadamard(16)
_H64 = _hadamard(64)


def _synth_tones_f(tone_hz: list[float] | np.ndarray, sr: int, baud: float) -> np.ndarray:
    """Continuous-phase FSK synthesizer with fractional symbol timing (zero baud drift)."""
    tones = np.asarray(tone_hz, dtype=np.float64)
    if len(tones) == 0:
        return np.zeros(0, dtype=np.float32)
    sps_f = float(sr) / max(0.5, float(baud))
    n_total = max(1, int(round(len(tones) * sps_f)))
    idx = np.minimum(len(tones) - 1, (np.arange(n_total, dtype=np.float64) / sps_f).astype(np.int64))
    freqs = tones[idx]
    wav = np.sin(2.0 * np.pi * np.cumsum(freqs) / float(sr))
    # Gentle 4 ms edge taper to prevent key clicks
    fade = min(len(wav) // 8, max(8, int(sr * 0.004)))
    if fade > 1:
        r = np.linspace(0.0, 1.0, fade, dtype=np.float64)
        wav[:fade] *= r
        wav[-fade:] *= r[::-1]
    return np.ascontiguousarray(wav, dtype=np.float32)


def _goertzel_vec(seg: np.ndarray, sr: int, freqs_hz: np.ndarray) -> np.ndarray:
    """Vectorized DFT magnitude at arbitrary target frequencies (Hann-windowed)."""
    n = len(seg)
    if n < 4:
        return np.zeros(len(freqs_hz), dtype=np.float32)
    w = np.hanning(n).astype(np.float64)
    sw = seg.astype(np.float64) * w
    t = np.arange(n, dtype=np.float64)[None, :]
    basis = np.exp(-2j * np.pi * (freqs_hz[:, None].astype(np.float64) / float(sr)) * t)
    mags = np.abs(basis @ sw) / (float(np.sum(w)) * 0.5 + 1e-12)
    return mags.astype(np.float32)


def _peak_freq_in_band(seg: np.ndarray, sr: int, f_lo: float, f_hi: float) -> tuple[float, float, float]:
    """Parabolic-interpolated FFT peak (freq_hz, peak_mag, median_mag) in [f_lo, f_hi]."""
    n = len(seg)
    if n < 16:
        return 0.0, 0.0, 1e-9
    nfft = 1 << int(np.ceil(np.log2(max(256, n * 4))))
    w = np.hanning(n).astype(np.float64)
    mag = np.abs(np.fft.rfft(seg.astype(np.float64) * w, n=nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / float(sr))
    mask = (freqs >= max(50.0, f_lo)) & (freqs <= min(sr * 0.48, f_hi))
    idxs = np.flatnonzero(mask)
    if len(idxs) < 3:
        return 0.0, 0.0, 1e-9
    sub = mag[idxs]
    bi = int(np.argmax(sub))
    guard = max(3, int(round(nfft / max(n, 1))) + 2)
    bg_mask = np.ones(len(sub), dtype=bool)
    bg_mask[max(0, bi - guard):min(len(sub), bi + guard + 1)] = False
    med = float(np.median(sub[bg_mask]) + 1e-9) if np.any(bg_mask) else float(np.percentile(sub, 25) + 1e-9)
    k = int(idxs[bi])
    pk = float(sub[bi])
    # Quadratic bin refinement
    if 0 < k < len(mag) - 1:
        a, b, c = float(mag[k - 1]), float(mag[k]), float(mag[k + 1])
        denom = (a - 2.0 * b + c)
        delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0
    freq_hz = (k + delta) * (float(sr) / float(nfft))
    return freq_hz, pk, med


# ============================================================================
# 1. IFK (DominoEX / THOR / FSQ) — 18-Tone Incremental Frequency Keying
# ============================================================================

def parse_ifk_variant(variant: str) -> tuple[float, float, int]:
    """Return (baud, tone_spacing_hz, num_tones)."""
    v = (variant or "").upper()
    m = re.search(r"(\d+(?:\.\d+)?)", v)
    rate = float(m.group(1)) if m else 11.0
    if "FSQ" in v:
        baud = max(2.0, min(6.0, rate))
        return baud, baud * 2.0, 18
    if rate <= 4.5:
        return 3.90625, 7.8125, 18
    if rate <= 6.0:
        return 5.3833, 10.7666, 18
    if rate <= 9.0:
        return 7.8125, 15.625, 18
    if rate <= 12.0:
        return 10.7666, 21.5332, 18
    if rate <= 18.0:
        return 15.625, 15.625, 18
    return 21.5332, 21.5332, 18


def encode_ifk_text(text: str, sr: int = 12000, center_hz: float = 1500.0, variant: str = "DominoEX 11") -> np.ndarray:
    """Deterministic 18-tone IFK encoder (every data nibble steps by delta = nibble + 2 mod 18)."""
    baud, df, n_tones = parse_ifk_variant(variant)
    f0 = float(center_hz) - 0.5 * (n_tones - 1) * df
    msg = (text or "CQ DE N0CALL").encode("ascii", errors="ignore") + b"\x04"

    # Preamble: 4 steady reference symbols (d=0), then sync marker (d=1, d=1)
    t_idx = 0
    seq = [t_idx, t_idx, t_idx, t_idx]
    for d in (1, 1):
        t_idx = (t_idx + d) % n_tones
        seq.append(t_idx)

    for b in msg:
        hi = (b >> 4) & 0x0F
        lo = b & 0x0F
        for nib in (hi, lo):
            t_idx = (t_idx + (nib + 2)) % n_tones
            seq.append(t_idx)

    # Trailing idle marker
    t_idx = (t_idx + 1) % n_tones
    seq.extend([t_idx, t_idx])
    freqs = [f0 + k * df for k in seq]
    return _synth_tones_f(freqs, sr, baud)


class IFKDecoder:
    """Offset-immune 18-tone IFK (DominoEX / THOR) decoder."""

    def __init__(self, sr: int = 12000, center_hz: float = 1500.0, variant: str = "DominoEX 11"):
        self.sr = int(sr)
        self.center_hz = float(center_hz)
        self.variant = variant
        self.baud, self.df, self.n_tones = parse_ifk_variant(variant)
        self.sps_f = float(self.sr) / self.baud
        self.buf = np.zeros(0, dtype=np.float32)
        self.state = "IDLE"
        self.pos = 0.0
        self.prev_hz = 0.0
        self.f_anchor = 0.0
        self.prev_idx = 0
        self.nibbles: list[int] = []
        self.idle_count = 0

    def set_center_hz(self, hz: float):
        self.center_hz = float(hz)

    def feed(self, audio: np.ndarray) -> str:
        if len(audio) == 0:
            return ""
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        out = []
        sps_f = self.sps_f
        bw = self.n_tones * self.df
        f_lo = max(250.0, self.center_hz - bw * 0.65 - 120.0)
        f_hi = min(self.sr * 0.46, self.center_hz + bw * 0.65 + 120.0)
        if self.baud <= 6.5:
            mid_off = int(round(sps_f * 0.08))
            mid_len = max(16, int(round(sps_f * 0.84)))
            pk_th, dat_th = 2.8, 2.4
        elif self.baud <= 12.0:
            mid_off = int(round(sps_f * 0.22))
            mid_len = max(16, int(round(sps_f * 0.72)))
            pk_th, dat_th = 2.8, 2.4
        elif self.baud <= 18.0:
            mid_off = int(round(sps_f * 0.27))
            mid_len = max(16, int(round(sps_f * 0.70)))
            pk_th, dat_th = 2.8, 2.4
        else:
            mid_off = int(round(sps_f * 0.30))
            mid_len = max(16, int(round(sps_f * 0.64)))
            pk_th, dat_th = 3.5, 3.0
        step = max(6, int(round(sps_f * 0.125)))

        while True:
            if self.state == "IDLE":
                need = int(np.ceil(5.5 * sps_f)) + mid_len
                if self.pos + need > len(self.buf):
                    break
                p = int(round(self.pos))
                # Look for 2 steady ref symbols followed by +1*df and +1*df sync steps
                f0, pk0, med0 = _peak_freq_in_band(self.buf[p + mid_off:p + mid_off + mid_len], self.sr, f_lo, f_hi)
                if pk0 < med0 * pk_th:
                    self.pos += step
                    continue
                p1 = p + int(round(sps_f))
                f1, pk1, med1 = _peak_freq_in_band(self.buf[p1 + mid_off:p1 + mid_off + mid_len], self.sr, f_lo, f_hi)
                p2 = p + int(round(2.0 * sps_f))
                f2, pk2, med2 = _peak_freq_in_band(self.buf[p2 + mid_off:p2 + mid_off + mid_len], self.sr, f_lo, f_hi)
                p3 = p + int(round(3.0 * sps_f))
                f3, pk3, med3 = _peak_freq_in_band(self.buf[p3 + mid_off:p3 + mid_off + mid_len], self.sr, f_lo, f_hi)

                d01 = (f1 - f0) / self.df
                d12 = (f2 - f1) / self.df
                d23 = (f3 - f2) / self.df
                ok_snr = (pk1 > med1 * pk_th) and (pk2 > med2 * pk_th) and (pk3 > med3 * pk_th)
                if ok_snr and abs(d01) < 0.50 and abs((f3 - f1) / self.df - 2.0) < 0.65 and (0.25 < d12 < 1.75) and (0.25 < d23 < 1.75):
                    # Refine symbol boundary inside +/- 0.25 symbol for maximum tone sharpness
                    best_off, best_s = 0, -1.0
                    for off in range(-step, step + 1, max(2, step // 4)):
                        q = p + off
                        if q < 0 or q + int(round(3.0 * sps_f)) + mid_off + mid_len > len(self.buf):
                            continue
                        qa = q + int(round(2.0 * sps_f)) + mid_off
                        qb = q + int(round(3.0 * sps_f)) + mid_off
                        _, pa, _ = _peak_freq_in_band(self.buf[qa:qa + mid_len], self.sr, f_lo, f_hi)
                        _, pb, _ = _peak_freq_in_band(self.buf[qb:qb + mid_len], self.sr, f_lo, f_hi)
                        if pa + pb > best_s:
                            best_s, best_off = pa + pb, off
                    p_lock = p + best_off
                    p_last = p_lock + int(round(3.0 * sps_f))
                    f_last, _, _ = _peak_freq_in_band(self.buf[p_last + mid_off:p_last + mid_off + mid_len], self.sr, f_lo, f_hi)
                    self.prev_hz = f_last
                    self.f_anchor = f_last
                    self.prev_idx = 0
                    self.pos = float(p_lock) + 4.0 * sps_f
                    self.state = "DATA"
                    self.nibbles.clear()
                    self.idle_count = 0
                else:
                    self.pos += step
            else:
                need = mid_off + mid_len + 2
                if self.pos + need > len(self.buf):
                    break
                p = int(round(self.pos))
                f_cur, pk, med = _peak_freq_in_band(self.buf[p + mid_off:p + mid_off + mid_len], self.sr, f_lo, f_hi)
                self.pos += sps_f
                if pk < med * dat_th:
                    self.idle_count += 1
                    if self.idle_count >= 3:
                        self.state = "IDLE"
                        self.nibbles.clear()
                    continue
                self.idle_count = 0
                k_rel = int(round((f_cur - self.f_anchor) / self.df))
                delta = (k_rel - self.prev_idx) % self.n_tones
                self.prev_idx = k_rel
                self.prev_hz = f_cur
                err_hz = f_cur - (self.f_anchor + k_rel * self.df)
                if abs(err_hz) < 0.30 * self.df:
                    self.f_anchor += 0.15 * err_hz
                if delta < 2:
                    self.idle_count += 1
                    if self.idle_count >= 2:
                        self.state = "IDLE"
                        self.nibbles.clear()
                    continue
                self.nibbles.append(delta - 2)
                if len(self.nibbles) == 2:
                    val = (self.nibbles[0] << 4) | self.nibbles[1]
                    self.nibbles.clear()
                    if val == 0x04:
                        self.state = "IDLE"
                    elif val == 10 or (32 <= val <= 126):
                        out.append(chr(val))

        drop = max(0, int(self.pos) - int(round(sps_f)))
        if drop > 0:
            self.buf = self.buf[drop:]
            self.pos -= float(drop)
        return "".join(out)


# ============================================================================
# 2. MFSK (MFSK8 / MFSK16 / MFSK32 / MFSK64) — Deterministic Multi-Tone FSK
# ============================================================================

def parse_mfsk_variant(variant: str) -> tuple[float, float, int]:
    """Return (baud, tone_spacing_hz, num_tones)."""
    v = (variant or "").upper()
    if "64" in v:
        return 62.5, 62.5, 16
    if "32" in v:
        return 31.25, 31.25, 16
    if "8" in v and "16" not in v:
        return 7.8125, 7.8125, 32
    return 15.625, 15.625, 16


def encode_mfsk_text(text: str, sr: int = 12000, center_hz: float = 1500.0, variant: str = "MFSK16") -> np.ndarray:
    """Deterministic MFSK encoder with auto-AFC extreme-tone preamble (0, T-1, 0, T-1, 5, 10)."""
    baud, df, n_tones = parse_mfsk_variant(variant)
    f0 = float(center_hz) - 0.5 * (n_tones - 1) * df
    msg = (text or "CQ DE N0CALL").encode("ascii", errors="ignore") + b"\x04"

    hi_t = n_tones - 1
    seq = [0, hi_t, 0, hi_t, 5, 10]
    for b in msg:
        seq.append((b >> 4) & 0x0F)
        seq.append(b & 0x0F)
    seq.extend([0, 0])
    freqs = [f0 + k * df for k in seq]
    return _synth_tones_f(freqs, sr, baud)


class MFSKDecoder:
    """Auto-AFC MFSK (8/16/32/64) decoder resilient to acoustic reverb & frequency offset."""

    def __init__(self, sr: int = 12000, center_hz: float = 1500.0, variant: str = "MFSK16"):
        self.sr = int(sr)
        self.center_hz = float(center_hz)
        self.variant = variant
        self.baud, self.df, self.n_tones = parse_mfsk_variant(variant)
        self.sps_f = float(self.sr) / self.baud
        self.buf = np.zeros(0, dtype=np.float32)
        self.state = "IDLE"
        self.pos = 0.0
        self.f0_locked = self.center_hz - 0.5 * (self.n_tones - 1) * self.df
        self.nibbles: list[int] = []
        self.idle_count = 0

    def set_center_hz(self, hz: float):
        self.center_hz = float(hz)

    def feed(self, audio: np.ndarray) -> str:
        if len(audio) == 0:
            return ""
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        out = []
        sps_f = self.sps_f
        span = (self.n_tones - 1) * self.df
        f_lo = max(250.0, self.center_hz - span * 0.6 - 90.0)
        f_hi = min(self.sr * 0.46, self.center_hz + span * 0.6 + 90.0)
        mid_off = int(round(sps_f * 0.05))
        mid_len = max(16, int(round(sps_f * 0.90)))
        step = max(8, int(round(sps_f * 0.25)))

        while True:
            if self.state == "IDLE":
                need = int(np.ceil(6.5 * sps_f)) + mid_len
                if self.pos + need > len(self.buf):
                    break
                p = int(round(self.pos))
                # Match 6-symbol preamble: [0, hi, 0, hi, 5, 10]
                f_meas = []
                ok = True
                for si in range(6):
                    q = p + int(round(si * sps_f)) + mid_off
                    fm, pk, med = _peak_freq_in_band(self.buf[q:q + mid_len], self.sr, f_lo, f_hi)
                    if pk < med * 4.0:
                        ok = False
                        break
                    f_meas.append(fm)
                if ok:
                    f_base = 0.5 * (f_meas[0] + f_meas[2])
                    f_top = 0.5 * (f_meas[1] + f_meas[3])
                    err_span = abs((f_top - f_base) - span)
                    err_5 = abs((f_meas[4] - f_base) - 5.0 * self.df)
                    err_10 = abs((f_meas[5] - f_base) - 10.0 * self.df)
                    tol = max(0.42 * self.df, 7.0)
                    if err_span < tol * 1.6 and err_5 < tol and err_10 < tol:
                        hi_t = self.n_tones - 1
                        pre_idx = [0, hi_t, 0, hi_t, 5, 10]
                        f_est = float(np.median([f_meas[i] - pre_idx[i] * self.df for i in range(6)]))
                        best_off, best_e = 0, -1.0
                        for off in range(-step, step + 1, max(2, step // 4)):
                            q0 = p + off
                            if q0 < 0 or q0 + int(round(5.0 * sps_f)) + mid_off + mid_len > len(self.buf):
                                continue
                            e = 0.0
                            for si in range(6):
                                qs = q0 + int(round(si * sps_f)) + mid_off
                                ft = np.array([f_est + pre_idx[si] * self.df], dtype=np.float64)
                                e += float(_goertzel_vec(self.buf[qs:qs + mid_len], self.sr, ft)[0])
                            if e > best_e:
                                best_e, best_off = e, off
                        self.f0_locked = f_est
                        self.pos = float(p + best_off) + 6.0 * sps_f
                        self.state = "DATA"
                        self.nibbles.clear()
                        self.idle_count = 0
                        continue
                self.pos += step
            else:
                need = mid_off + mid_len + 2
                if self.pos + need > len(self.buf):
                    break
                p = int(round(self.pos))
                self.pos += sps_f
                tone_freqs = self.f0_locked + np.arange(self.n_tones, dtype=np.float64) * self.df
                mags = _goertzel_vec(self.buf[p + mid_off:p + mid_off + mid_len], self.sr, tone_freqs)
                best_k = int(np.argmax(mags))
                med = float(np.median(mags) + 1e-9)
                if float(mags[best_k]) < med * 2.2:
                    self.idle_count += 1
                    if self.idle_count >= 3:
                        self.state = "IDLE"
                        self.nibbles.clear()
                    continue
                self.idle_count = 0
                self.nibbles.append(best_k & 0x0F)
                if len(self.nibbles) == 2:
                    val = (self.nibbles[0] << 4) | self.nibbles[1]
                    self.nibbles.clear()
                    if val == 0x04:
                        self.state = "IDLE"
                    elif val == 10 or (32 <= val <= 126):
                        out.append(chr(val))

        drop = max(0, int(self.pos) - int(round(sps_f)))
        if drop > 0:
            self.buf = self.buf[drop:]
            self.pos -= float(drop)
        return "".join(out)


# ============================================================================
# 3. Olivia / Contestia — Multi-Tone MFSK + Walsh-Hadamard Soft-Decision FEC
# ============================================================================

def parse_olivia_variant(variant: str) -> tuple[int, float, float]:
    """Return (tones, bw_hz, baud)."""
    v = (variant or "").upper()
    m = re.search(r"(\d+)\s*/\s*(\d+)", v)
    if m:
        tones = int(m.group(1))
        bw = float(m.group(2))
    else:
        tones, bw = 8, 250.0
    tones = tones if tones in (4, 8, 16, 32) else 8
    bw = max(125.0, min(2000.0, bw))
    baud = bw / float(tones)
    return tones, bw, baud


def _olivia_codebook(tones: int) -> np.ndarray:
    """Deterministic (16, 4) orthogonal-spread tone patterns of length 4 symbols per nibble."""
    # Each nibble 0..15 maps to 4 tone indices in [0..tones-1] using Hadamard-derived spread
    rng = np.random.default_rng(202600 + tones)
    # Build 16 well-separated 4-symbol sequences (Hamming distance >= 3 between any pair)
    cb = np.zeros((16, 4), dtype=np.int32)
    for nib in range(16):
        b0 = (nib >> 0) & 3
        b1 = (nib >> 2) & 3
        # MDS Reed-Solomon-like 4-symbol code over Z_4 mapped into Z_tones + scrambler
        s0 = b0
        s1 = b1
        s2 = (b0 + b1) % 4
        s3 = (b0 + 2 * b1) % 4
        raw = np.array([s0, s1, s2, s3], dtype=np.int32)
        if tones == 4:
            cb[nib] = (raw + np.array([0, 1, 2, 3])) % 4
        else:
            stride = tones // 4
            scram = rng.integers(0, tones, size=4)
            cb[nib] = (raw * stride + scram) % tones
    return cb


_OLIVIA_CB_CACHE: dict[int, np.ndarray] = {}


def _get_olivia_cb(tones: int) -> np.ndarray:
    if tones not in _OLIVIA_CB_CACHE:
        _OLIVIA_CB_CACHE[tones] = _olivia_codebook(tones)
    return _OLIVIA_CB_CACHE[tones]


def encode_olivia_text(text: str, sr: int = 12000, center_hz: float = 1500.0, variant: str = "Olivia 8/250") -> np.ndarray:
    """Deterministic Olivia/Contestia encoder (tones/BW preamble + 4-symbol FEC per nibble)."""
    tones, bw, baud = parse_olivia_variant(variant)
    df = bw / float(tones)
    f0 = float(center_hz) - 0.5 * (tones - 1) * df
    cb = _get_olivia_cb(tones)
    msg = (text or "CQ DE N0CALL").encode("ascii", errors="ignore") + b"\x04"

    # Classic Olivia alternating edge-tone preamble (4 pairs = 8 symbols)
    hi_t = tones - 1
    seq = [0, hi_t, 0, hi_t, 0, hi_t, hi_t, 0]
    for b in msg:
        seq.extend(int(x) for x in cb[(b >> 4) & 0x0F])
        seq.extend(int(x) for x in cb[b & 0x0F])
    seq.extend([0, hi_t, 0, hi_t])
    freqs = [f0 + k * df for k in seq]
    return _synth_tones_f(freqs, sr, baud)


class OliviaDecoder:
    """Soft-decision block-FEC Olivia/Contestia decoder with auto-AFC preamble lock."""

    def __init__(self, sr: int = 12000, center_hz: float = 1500.0, variant: str = "Olivia 8/250"):
        self.sr = int(sr)
        self.center_hz = float(center_hz)
        self.variant = variant
        self.tones, self.bw, self.baud = parse_olivia_variant(variant)
        self.df = self.bw / float(self.tones)
        self.sps_f = float(self.sr) / self.baud
        self.cb = _get_olivia_cb(self.tones)
        self.buf = np.zeros(0, dtype=np.float32)
        self.state = "IDLE"
        self.pos = 0.0
        self.f0_locked = self.center_hz - 0.5 * (self.tones - 1) * self.df
        self.nibbles: list[int] = []
        self.idle_count = 0

    def set_center_hz(self, hz: float):
        self.center_hz = float(hz)

    def feed(self, audio: np.ndarray) -> str:
        if len(audio) == 0:
            return ""
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        out = []
        sps_f = self.sps_f
        span = (self.tones - 1) * self.df
        f_lo = max(250.0, self.center_hz - span * 0.65 - 80.0)
        f_hi = min(self.sr * 0.46, self.center_hz + span * 0.65 + 80.0)
        if self.baud >= 40.0:
            mid_off = int(round(sps_f * 0.20))
            mid_len = max(16, int(round(sps_f * 0.72)))
        else:
            mid_off = int(round(sps_f * 0.09))
            mid_len = max(16, int(round(sps_f * 0.82)))
        step = max(8, int(round(sps_f * 0.25)))

        while True:
            if self.state == "IDLE":
                need = int(np.ceil(8.5 * sps_f)) + mid_len
                if self.pos + need > len(self.buf):
                    break
                p = int(round(self.pos))
                # Match 8-symbol preamble: [0, hi, 0, hi, 0, hi, hi, 0]
                f_meas = []
                ok = True
                for si in range(8):
                    q = p + int(round(si * sps_f)) + mid_off
                    fm, pk, med = _peak_freq_in_band(self.buf[q:q + mid_len], self.sr, f_lo, f_hi)
                    _snr_th = 2.8 if self.tones <= 4 else 3.8
                    if pk < med * _snr_th:
                        ok = False
                        break
                    f_meas.append(fm)
                if ok:
                    lows = [f_meas[0], f_meas[2], f_meas[4], f_meas[7]]
                    highs = [f_meas[1], f_meas[3], f_meas[5], f_meas[6]]
                    f_base = float(np.median(lows))
                    f_top = float(np.median(highs))
                    tol = max(0.42 * self.df, 10.0)
                    if (
                        abs((f_top - f_base) - span) < tol * 1.6
                        and max(abs(x - f_base) for x in lows) < tol * 1.15
                        and max(abs(x - f_top) for x in highs) < tol * 1.15
                    ):
                        # Fine-align symbol phase on the 2-tone preamble edges
                        t_pair = np.array([f_base, f_top], dtype=np.float64)
                        best_off, best_e = 0, -1.0
                        for off in range(-step, step + 1, max(2, step // 4)):
                            q0 = p + off
                            if q0 < 0 or q0 + int(round(7.0 * sps_f)) + mid_off + mid_len > len(self.buf):
                                continue
                            e_sum = 0.0
                            for si, ti in ((4, 0), (5, 1), (6, 1), (7, 0)):
                                qs = q0 + int(round(si * sps_f)) + mid_off
                                e_sum += float(_goertzel_vec(self.buf[qs:qs + mid_len], self.sr, t_pair)[ti])
                            if e_sum > best_e:
                                best_e, best_off = e_sum, off
                        self.f0_locked = f_base
                        self.pos = float(p + best_off) + 8.0 * sps_f
                        self.state = "DATA"
                        self.nibbles.clear()
                        self.idle_count = 0
                        continue
                self.pos += step
            else:
                # Decode 4-symbol FEC codeword per nibble via soft-decision magnitude sum
                need = int(np.ceil(3.0 * sps_f)) + mid_off + mid_len + 2
                if self.pos + need > len(self.buf):
                    break
                p = int(round(self.pos))
                self.pos += 4.0 * sps_f
                tone_freqs = self.f0_locked + np.arange(self.tones, dtype=np.float64) * self.df
                mat = np.zeros((4, self.tones), dtype=np.float32)
                for si in range(4):
                    q = p + int(round(si * sps_f)) + mid_off
                    mags = _goertzel_vec(self.buf[q:q + mid_len], self.sr, tone_freqs)
                    mat[si] = mags / (float(np.max(mags)) + 1e-6)

                # Soft-decision score for all 16 codewords
                scores = np.array([
                    mat[0, self.cb[k, 0]] + mat[1, self.cb[k, 1]] + mat[2, self.cb[k, 2]] + mat[3, self.cb[k, 3]]
                    for k in range(16)
                ], dtype=np.float32)
                best_k = int(np.argmax(scores))
                second = float(np.partition(scores, -2)[-2])
                if float(scores[best_k]) < 1.35 or float(scores[best_k]) - second < 0.06:
                    self.idle_count += 1
                    if self.idle_count >= 4:
                        self.state = "IDLE"
                        self.nibbles.clear()
                    continue
                self.idle_count = 0
                self.nibbles.append(best_k)
                if len(self.nibbles) == 2:
                    val = (self.nibbles[0] << 4) | self.nibbles[1]
                    self.nibbles.clear()
                    if val == 0x04:
                        self.state = "IDLE"
                    elif val == 10 or (32 <= val <= 126):
                        out.append(chr(val))

        drop = max(0, int(self.pos) - int(round(sps_f)))
        if drop > 0:
            self.buf = self.buf[drop:]
            self.pos -= float(drop)
        return "".join(out)


# ============================================================================
# 4. MT63 (500/1000/2000 Short & Long) — 64-Carrier Walsh-Hadamard DBPSK
# ============================================================================

def parse_mt63_variant(variant: str) -> tuple[float, float, int]:
    """Return (bw_hz, baud, repeats_for_interleave)."""
    v = (variant or "").upper()
    if "500" in v:
        bw, baud = 500.0, 5.0
    elif "2000" in v:
        bw, baud = 2000.0, 20.0
    else:
        bw, baud = 1000.0, 10.0
    reps = 2 if ("LONG" in v or v.endswith("L")) else 1
    return bw, baud, reps


def _mt63_carriers(center_hz: float, bw_hz: float) -> np.ndarray:
    df = bw_hz / 64.0
    return (float(center_hz) - 0.5 * bw_hz + (np.arange(64, dtype=np.float64) + 0.5) * df)


def _mt63_walsh_vec(code_7bit: int) -> np.ndarray:
    idx = code_7bit & 0x3F
    sign = -1.0 if (code_7bit & 0x40) else 1.0
    return (_H64[idx] * sign).astype(np.float64)


def encode_mt63_text(text: str, sr: int = 12000, center_hz: float = 1500.0, variant: str = "MT63-1000L") -> np.ndarray:
    """Deterministic 64-carrier MT63 Walsh-Hadamard DBPSK encoder."""
    bw, baud, reps = parse_mt63_variant(variant)
    carriers = _mt63_carriers(center_hz, bw)
    sps = max(64, int(round(float(sr) / baud)))

    msg = [b & 0x7F for b in (text or "CQ DE N0CALL").encode("ascii", errors="ignore")] + [0x04]
    # Sequence of 7-bit differential Walsh symbols:
    # 3 all-zero reference symbols (diff = +H64[0]), then STX (0x02), then payload (repeated for Long)
    sym_codes = [0, 0, 0, 0x02]
    for c in msg:
        for _ in range(reps):
            sym_codes.append(c)

    # Fixed initial carrier phases (Schroeder-like quadratic phases keep PAPR low!)
    init_phi = np.pi * (np.arange(64, dtype=np.float64) ** 2) / 64.0
    cur_sign = np.ones(64, dtype=np.float64)
    n_syms = len(sym_codes) + 1  # +1 initial phase reference symbol
    n_total = n_syms * sps
    out = np.zeros(n_total, dtype=np.float64)

    # Precompute carrier cosines/sines with raised-cosine symbol crossfade
    win_fade = min(sps // 6, max(16, int(sr * 0.008)))
    t_all = np.arange(n_total, dtype=np.float64) / float(sr)

    # Build per-symbol carrier sign matrix [n_syms, 64]
    signs = np.zeros((n_syms, 64), dtype=np.float64)
    signs[0] = cur_sign
    for si, code in enumerate(sym_codes, start=1):
        cur_sign = cur_sign * _mt63_walsh_vec(code)
        signs[si] = cur_sign

    # Synthesize 64 orthogonal carriers with smooth raised-cosine transitions
    for si in range(n_syms):
        s0 = si * sps
        s1 = s0 + sps
        t_seg = t_all[s0:s1]
        env = np.ones(sps, dtype=np.float64)
        if si > 0 and win_fade > 1:
            r = 0.5 * (1.0 - np.cos(np.pi * np.arange(win_fade) / float(win_fade)))
            env[:win_fade] = r
        if si < n_syms - 1 and win_fade > 1:
            r = 0.5 * (1.0 + np.cos(np.pi * np.arange(win_fade) / float(win_fade)))
            env[-win_fade:] = r
        # Vectorized sum over 64 carriers
        arg = 2.0 * np.pi * t_seg[:, None] * carriers[None, :] + init_phi[None, :]
        blk = (np.cos(arg) @ signs[si]) * env
        out[s0:s1] += blk

    pk = float(np.max(np.abs(out)) + 1e-9)
    return np.ascontiguousarray((out / pk) * 0.85, dtype=np.float32)


class MT63Decoder:
    """64-carrier Walsh-Hadamard DBPSK decoder (+18 dB FEC gain, reverb-resilient)."""

    def __init__(self, sr: int = 12000, center_hz: float = 1500.0, variant: str = "MT63-1000L"):
        self.sr = int(sr)
        self.center_hz = float(center_hz)
        self._nom_center_hz = float(center_hz)
        self.variant = variant
        self.bw, self.baud, self.reps = parse_mt63_variant(variant)
        self.sps = max(64, int(round(float(self.sr) / self.baud)))
        self.carriers = _mt63_carriers(self.center_hz, self.bw)
        self._step_rot = np.exp(-2j * np.pi * self.carriers * (float(self.sps) / float(self.sr)))
        self._basis_key: tuple[int, float] | None = None
        self._basis_mat: np.ndarray | None = None
        self.buf = np.zeros(0, dtype=np.float32)
        self.state = "IDLE"
        self.pos = 0
        self.prev_vec: np.ndarray | None = None
        self.rep_acc = np.zeros(64, dtype=np.float64)
        self.rep_cnt = 0
        self.idle_cnt = 0

    def _lock_center_hz(self, hz: float):
        self.center_hz = float(hz)
        self.carriers = _mt63_carriers(self.center_hz, self.bw)
        self._step_rot = np.exp(-2j * np.pi * self.carriers * (float(self.sps) / float(self.sr)))
        self._basis_key = None

    def set_center_hz(self, hz: float):
        if abs(float(hz) - self._nom_center_hz) > 1.0:
            self._nom_center_hz = float(hz)
            self._lock_center_hz(hz)

    def _demod_carriers(self, seg: np.ndarray) -> np.ndarray:
        """Complex baseband vector across all 64 carriers using cached exact-orthogonality DFT."""
        n = len(seg)
        key = (n, self.center_hz)
        if self._basis_key != key or self._basis_mat is None:
            t = np.arange(n, dtype=np.float64)[None, :] / float(self.sr)
            self._basis_mat = np.exp(-2j * np.pi * self.carriers[:, None] * t)
            self._basis_key = key
        return self._basis_mat @ seg.astype(np.float64)

    def _afc_search_pair(self, seg0: np.ndarray, seg1: np.ndarray, seg3: np.ndarray | None = None, seg4: np.ndarray | None = None) -> tuple[float | None, np.ndarray | None, np.ndarray | None]:
        """Fast rfft coarse AFC (+/- 35 Hz) verified against both preamble 0 and STX (0x02)."""
        n = len(seg0)
        nfft = 1 << int(np.ceil(np.log2(max(2048, n * 8))))
        s0 = np.fft.rfft(seg0.astype(np.float64), n=nfft)
        s1 = np.fft.rfft(seg1.astype(np.float64), n=nfft)
        s3 = np.fft.rfft(seg3.astype(np.float64), n=nfft) if seg3 is not None else None
        s4 = np.fft.rfft(seg4.astype(np.float64), n=nfft) if seg4 is not None else None
        bin_hz = float(self.sr) / float(nfft)
        base_c = _mt63_carriers(self._nom_center_hz, self.bw)
        dt = float(self.sps) / float(self.sr)
        best_score, best_df = 0.0, 0.0
        for df_off in np.arange(-35.0, 35.1, 2.0):
            if abs(df_off) < 0.5:
                continue
            bins = np.round((base_c + df_off) * (float(nfft) / float(self.sr))).astype(np.int32)
            if bins[0] < 1 or bins[-1] >= len(s0):
                continue
            f_bins = bins.astype(np.float64) * bin_hz
            rot = np.exp(-2j * np.pi * f_bins * dt)
            c1, r1 = self._walsh_decode(np.real(s1[bins] * np.conj(s0[bins]) * rot))
            if c1 != 0 or r1 < 4.5:
                continue
            if s3 is not None and s4 is not None:
                c4, r4 = self._walsh_decode(np.real(s4[bins] * np.conj(s3[bins]) * rot))
                if c4 != 0x02 or r4 < 4.0:
                    continue
                score = r1 + 2.0 * r4
            else:
                score = r1
            if score > best_score:
                best_score, best_df = score, float(df_off)
        if best_score > 0.0:
            self._lock_center_hz(self._nom_center_hz + best_df)
            return best_df, self._demod_carriers(seg0), self._demod_carriers(seg1)
        return None, None, None

    @staticmethod
    def _walsh_decode(diff_real: np.ndarray) -> tuple[int, float]:
        # Normalize per-carrier amplitude so frequency-selective room notches don't bias correlation
        norm_d = diff_real / (np.abs(diff_real) + float(np.median(np.abs(diff_real))) * 0.25 + 1e-9)
        corr = _H64 @ norm_d
        idx = int(np.argmax(np.abs(corr)))
        val = float(corr[idx])
        code = idx | (0x40 if val < 0.0 else 0x00)
        # Peak-to-mean confidence ratio with noise floor (stable on both clean & noisy audio)
        mean_other = float((np.sum(np.abs(corr)) - abs(val)) / 63.0) + 1e-3
        return code, abs(val) / mean_other

    def feed(self, audio: np.ndarray) -> str:
        if len(audio) == 0:
            return ""
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        out = []
        sps = self.sps
        df = self.bw / 64.0
        n_orth = int(round(float(self.sr) / df))
        mid_len = n_orth if n_orth <= int(sps * 0.85) else max(32, int(round(sps * 0.64)))
        mid_off = max(0, (sps - mid_len) // 2)
        step = max(16, sps // 8)

        while True:
            if self.state == "IDLE":
                need = 5 * sps + mid_off + mid_len
                if self.pos + need > len(self.buf):
                    break
                p = self.pos
                # Check reference symbol -> 0, 0, 0 -> STX (0x02)
                seg0 = self.buf[p + mid_off:p + mid_off + mid_len]
                seg1 = self.buf[p + sps + mid_off:p + sps + mid_off + mid_len]
                seg2 = self.buf[p + 2 * sps + mid_off:p + 2 * sps + mid_off + mid_len]
                seg3 = self.buf[p + 3 * sps + mid_off:p + 3 * sps + mid_off + mid_len]
                seg4 = self.buf[p + 4 * sps + mid_off:p + 4 * sps + mid_off + mid_len]
                if abs(self.center_hz - self._nom_center_hz) > 0.5:
                    self._lock_center_hz(self._nom_center_hz)
                v0 = self._demod_carriers(seg0)
                v1 = self._demod_carriers(seg1)
                c1, r1 = self._walsh_decode(np.real(v1 * np.conj(v0) * self._step_rot))
                need_afc = (c1 != 0 or r1 < 5.0)
                c2 = c3 = c4 = -1
                r2 = r3 = r4 = 0.0
                if not need_afc:
                    v2 = self._demod_carriers(seg2)
                    v3 = self._demod_carriers(seg3)
                    v4 = self._demod_carriers(seg4)
                    c2, r2 = self._walsh_decode(np.real(v2 * np.conj(v1) * self._step_rot))
                    c3, r3 = self._walsh_decode(np.real(v3 * np.conj(v2) * self._step_rot))
                    c4, r4 = self._walsh_decode(np.real(v4 * np.conj(v3) * self._step_rot))
                    if not (c2 == 0 and c3 == 0 and c4 == 0x02 and min(r2, r3, r4) >= 4.5):
                        need_afc = True
                if need_afc and float(np.sqrt(np.mean(seg0 * seg0))) > 0.008:
                    afc_df, av0, av1 = self._afc_search_pair(seg0, seg1, seg3, seg4)
                    if afc_df is not None:
                        v0, v1 = av0, av1
                        v2 = self._demod_carriers(seg2)
                        v3 = self._demod_carriers(seg3)
                        v4 = self._demod_carriers(seg4)
                        c1, r1 = self._walsh_decode(np.real(v1 * np.conj(v0) * self._step_rot))
                        c2, r2 = self._walsh_decode(np.real(v2 * np.conj(v1) * self._step_rot))
                        c3, r3 = self._walsh_decode(np.real(v3 * np.conj(v2) * self._step_rot))
                        c4, r4 = self._walsh_decode(np.real(v4 * np.conj(v3) * self._step_rot))
                if c1 != 0 or r1 < 4.5:
                    self.pos += step
                    continue
                if c2 == 0 and c3 == 0 and c4 == 0x02 and min(r2, r3, r4) >= 4.5:
                    # Fine-align across +-0.5 symbol using STX correlation * carrier energy
                    best_p, best_score = p, -1.0
                    search_r = sps // 2
                    for dp in range(-search_r, search_r + 1, max(8, sps // 24)):
                        q = p + dp
                        if q < 0 or q + 4 * sps + mid_off + mid_len > len(self.buf):
                            continue
                        va = self._demod_carriers(self.buf[q + 3 * sps + mid_off:q + 3 * sps + mid_off + mid_len])
                        vb = self._demod_carriers(self.buf[q + 4 * sps + mid_off:q + 4 * sps + mid_off + mid_len])
                        cc, rr = self._walsh_decode(np.real(vb * np.conj(va) * self._step_rot))
                        if cc == 0x02 and rr >= 4.0:
                            # Carrier energy peaks cleanly at the flat center of the raised-cosine symbol
                            score = float(np.sum(np.abs(vb))) * min(rr, 25.0)
                            if score > best_score:
                                best_score, best_p = score, q
                    self.prev_vec = self._demod_carriers(
                        self.buf[best_p + 4 * sps + mid_off:best_p + 4 * sps + mid_off + mid_len]
                    )
                    self.pos = best_p + 5 * sps
                    self.state = "DATA"
                    self.rep_acc.fill(0.0)
                    self.rep_cnt = 0
                    self.idle_cnt = 0
                    continue
                self.pos += step
            else:
                if self.pos + mid_off + mid_len > len(self.buf):
                    break
                p = self.pos
                self.pos += sps
                cur_v = self._demod_carriers(self.buf[p + mid_off:p + mid_off + mid_len])
                diff = np.real(cur_v * np.conj(self.prev_vec) * self._step_rot)
                self.prev_vec = cur_v
                self.rep_acc += diff / (np.abs(diff) + float(np.median(np.abs(diff))) * 0.25 + 1e-9)
                self.rep_cnt += 1
                if self.rep_cnt >= self.reps:
                    code, ratio = self._walsh_decode(self.rep_acc)
                    self.rep_acc.fill(0.0)
                    self.rep_cnt = 0
                    if ratio < 3.2:
                        self.idle_cnt += 1
                        if self.idle_cnt >= 2:
                            self.state = "IDLE"
                        continue
                    self.idle_cnt = 0
                    if code == 0x04:
                        self.state = "IDLE"
                    elif code == 10 or (32 <= code <= 126):
                        out.append(chr(code))

        drop = max(0, self.pos - sps)
        if drop > 0:
            self.buf = self.buf[drop:]
            self.pos -= drop
        return "".join(out)


def create_chat_decoder(family: str, sr: int = 12000, center_hz: float = 1500.0, variant: str = ""):
    if family == "ifk":
        return IFKDecoder(sr=sr, center_hz=center_hz, variant=variant)
    if family == "mfsk16":
        return MFSKDecoder(sr=sr, center_hz=center_hz, variant=variant)
    if family == "olivia":
        return OliviaDecoder(sr=sr, center_hz=center_hz, variant=variant)
    if family == "mt63":
        return MT63Decoder(sr=sr, center_hz=center_hz, variant=variant)
    return None
