"""WSJT-X 3.2/3.3-style JTTY modem (4-GFSK, 31.25 baud, 1.888 s frames).

Frame layout (59 symbols @ 31.25 baud = 1.888 s, ~125 Hz BW):
  - 13-symbol sync preamble (0.416 s)
  - 46-symbol data field    (1.472 s)
  - 34-bit payload (5 packed 6-bit chars + 4 ctrl bits) + CRC-12 = 46 bits
  - Convolutional FEC: K=10, rate 1/2 -> 92 coded bits -> 46 2-bit symbols (4 tones)

Note: For strict over-the-air interop with WSJT-X 3.3, replace SYNC_13,
CONV_G1, CONV_G2, and CRC12_POLY with the exact values from WSJT-X source.
"""
from __future__ import annotations
import numpy as np

# JTTY constants isolated for exact WSJT-X 3.3 alignment
BAUD = 31.25
TONES = 4
TONE_SPACING_HZ = 31.25
N_SYNC = 13
N_DATA = 46
N_FRAME = N_SYNC + N_DATA  # 59 symbols -> 59 / 31.25 = 1.888 s

# Placeholder 13-symbol sync pattern (values 0..3) and K=10 rate-1/2 polynomials
SYNC_13 = np.array([3, 1, 0, 2, 3, 2, 0, 1, 3, 0, 2, 1, 3], dtype=np.int32)
CONV_K = 10
CONV_G1 = 0o1335  # 10-bit generator polynomial 1 (octal)
CONV_G2 = 0o1723  # 10-bit generator polynomial 2 (octal)
CRC12_POLY = 0x80F

# 6-bit free-text alphabet (64 chars; index 0 = space)
_ALPHA = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,/?-+=:()@!#*;'\"<>[]_&$\\^~"
_CHAR_TO_IDX = {ch: i for i, ch in enumerate(_ALPHA)}

JTTY_VARIANTS: dict[str, tuple[float, float]] = {
    "JTTY (31.25 baud 4-GFSK)": (31.25, 125.0),
}

JTTY_DIAL_FREQS_MHZ: dict[str, float] = {
    "160m": 1.838, "80m": 3.575, "40m": 7.090, "30m": 10.140,
    "20m": 14.090, "17m": 18.100, "15m": 21.090, "12m": 24.920,
    "10m": 28.090, "6m": 50.160, "2m": 144.160,
}


def parse_jtty_variant(variant: str) -> tuple[float, float]:
    return 31.25, 125.0


def _crc12(bits34: list[int]) -> list[int]:
    reg = 0
    for b in bits34:
        fb = ((reg >> 11) & 1) ^ (b & 1)
        reg = ((reg << 1) & 0xFFF)
        if fb:
            reg ^= CRC12_POLY
    return [(reg >> (11 - i)) & 1 for i in range(12)]


def _parity10(x: int) -> int:
    return bin(x & 0x3FF).count("1") & 1


def _conv_encode_tb(bits46: list[int]) -> list[int]:
    """Rate-1/2 K=10 tail-biting convolutional encoder -> 92 coded bits."""
    # Preload shift register with last K-1=9 bits for tail-biting
    reg = 0
    for b in bits46[-(CONV_K - 1):]:
        reg = ((reg << 1) | (b & 1)) & 0x3FF
    out: list[int] = []
    for b in bits46:
        reg = ((reg << 1) | (b & 1)) & 0x3FF
        out.append(_parity10(reg & CONV_G1))
        out.append(_parity10(reg & CONV_G2))
    return out


def _viterbi_decode_simple(soft92: np.ndarray) -> list[int]:
    """Hard/soft Viterbi decoder for K=10 rate-1/2 convolutional code (46 bits)."""
    n_states = 1 << (CONV_K - 1)  # 512 states
    n_steps = len(soft92) // 2
    # Precompute expected parity pairs for each (state, input_bit)
    st_arr = np.arange(n_states, dtype=np.int32)
    mask10 = 0x3FF
    nxt0 = ((st_arr << 1) & (n_states - 1))
    nxt1 = (((st_arr << 1) | 1) & (n_states - 1))
    reg0 = (st_arr << 1) & mask10
    reg1 = ((st_arr << 1) | 1) & mask10

    def _par_vec(v: np.ndarray, poly: int) -> np.ndarray:
        x = v & poly
        p = np.zeros_like(x)
        for _ in range(CONV_K):
            p ^= (x & 1)
            x >>= 1
        return p.astype(np.float32)

    o0_a = 2.0 * _par_vec(reg0, CONV_G1) - 1.0
    o0_b = 2.0 * _par_vec(reg0, CONV_G2) - 1.0
    o1_a = 2.0 * _par_vec(reg1, CONV_G1) - 1.0
    o1_b = 2.0 * _par_vec(reg1, CONV_G2) - 1.0

    # Two-pass circular Viterbi for tail-biting convergence
    pm = np.zeros(n_states, dtype=np.float32)
    tb = np.zeros((n_steps, n_states), dtype=np.uint8)
    prev_st = np.zeros((n_steps, n_states), dtype=np.int16)

    for _pass in range(2):
        for t in range(n_steps):
            ra = float(soft92[2 * t])
            rb = float(soft92[2 * t + 1])
            m0 = pm + ra * o0_a + rb * o0_b
            m1 = pm + ra * o1_a + rb * o1_b
            new_pm = np.full(n_states, -1e9, dtype=np.float32)
            # Even states reached from bit=0, odd states from bit=1
            for s_idx in range(n_states):
                ns0 = int(nxt0[s_idx])
                if m0[s_idx] > new_pm[ns0]:
                    new_pm[ns0] = m0[s_idx]
                    tb[t, ns0] = 0
                    prev_st[t, ns0] = s_idx
                ns1 = int(nxt1[s_idx])
                if m1[s_idx] > new_pm[ns1]:
                    new_pm[ns1] = m1[s_idx]
                    tb[t, ns1] = 1
                    prev_st[t, ns1] = s_idx
            pm = new_pm - float(np.max(new_pm))

    cur = int(np.argmax(pm))
    bits = [0] * n_steps
    for t in range(n_steps - 1, -1, -1):
        bits[t] = int(tb[t, cur])
        cur = int(prev_st[t, cur])
    return bits


def _pack_5chars(chunk: str) -> list[int]:
    """Pack up to 5 ASCII characters into 34 bits (5 * 6-bit + 4 ctrl bits = 0000)."""
    s = chunk.upper().ljust(5)[:5]
    bits: list[int] = []
    for ch in s:
        idx = _CHAR_TO_IDX.get(ch, 0)
        for i in range(5, -1, -1):
            bits.append((idx >> i) & 1)
    bits.extend([0, 0, 0, 0])  # 4 control bits (free-text mode)
    return bits


def _unpack_5chars(bits34: list[int]) -> str:
    chars = []
    for c in range(5):
        val = 0
        for i in range(6):
            val = (val << 1) | (bits34[c * 6 + i] & 1)
        chars.append(_ALPHA[val] if val < len(_ALPHA) else " ")
    return "".join(chars)


def _mod_4gfsk(symbols: np.ndarray, sr: int, base_hz: float) -> np.ndarray:
    """Phase-continuous 4-GFSK waveform at 31.25 baud (Gaussian-smoothed transitions)."""
    sps = float(sr) / BAUD
    n_total = int(round(len(symbols) * sps))
    # Expand symbol frequencies
    idx = np.clip((np.arange(n_total) / sps).astype(np.int32), 0, len(symbols) - 1)
    freqs = base_hz + symbols[idx].astype(np.float64) * TONE_SPACING_HZ
    # Smooth transitions (BT ~ 1.0 approximation via short Hann window)
    k_len = max(3, int(round(sps * 0.25)) | 1)
    win = np.hanning(k_len)
    win /= np.sum(win)
    freqs_s = np.convolve(freqs, win, mode="same")
    # Preserve edge levels
    half = k_len // 2
    freqs_s[:half] = freqs[:half]
    freqs_s[-half:] = freqs[-half:]
    phase = 2.0 * np.pi * np.cumsum(freqs_s) / float(sr)
    wav = np.sin(phase).astype(np.float32)
    # Soft 5 ms ramp on frame edges
    ramp = min(int(sr * 0.005), len(wav) // 4)
    if ramp > 0:
        w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp, dtype=np.float32))
        wav[:ramp] *= w
        wav[-ramp:] *= w[::-1]
    return wav


def encode_jtty_text(
    text: str,
    sr: int = 12000,
    center_hz: float = 1500.0,
    variant: str = "JTTY (31.25 baud 4-GFSK)",
) -> np.ndarray:
    """Encode arbitrary text into consecutive 1.888 s JTTY 4-GFSK frames."""
    # Center the 4 tones around center_hz (base_hz = lowest tone)
    base_hz = float(center_hz) - 1.5 * TONE_SPACING_HZ
    msg = (text or "").upper()
    if not msg:
        return np.zeros(0, dtype=np.float32)
    frames = []
    for i in range(0, len(msg), 5):
        payload34 = _pack_5chars(msg[i:i + 5])
        bits46 = payload34 + _crc12(payload34)
        coded92 = _conv_encode_tb(bits46)
        data_syms = np.array([(coded92[2 * j] << 1) | coded92[2 * j + 1] for j in range(N_DATA)], dtype=np.int32)
        frame_syms = np.concatenate([SYNC_13, data_syms])
        frames.append(_mod_4gfsk(frame_syms, sr, base_hz))
    return np.concatenate(frames).astype(np.float32)


class JTTYDecoder:
    """Asynchronous 4-GFSK JTTY decoder (sync correlation + soft Viterbi + CRC-12)."""

    def __init__(self, sr: int = 12000, center_hz: float = 1500.0, variant: str = "JTTY (31.25 baud 4-GFSK)"):
        self.sr = int(sr)
        self.center_hz = float(center_hz)
        self.variant = variant
        self.base_hz = self.center_hz - 1.5 * TONE_SPACING_HZ
        self.sps = float(self.sr) / BAUD
        self.frame_len = int(round(N_FRAME * self.sps))
        self.buf = np.zeros(0, dtype=np.float32)
        self._tone_basis = self._build_basis()

    def _build_basis(self) -> np.ndarray:
        n = int(round(self.sps))
        t = np.arange(n, dtype=np.float64) / float(self.sr)
        freqs = self.base_hz + np.arange(TONES, dtype=np.float64) * TONE_SPACING_HZ
        return np.exp(-2j * np.pi * freqs[:, None] * t[None, :]).astype(np.complex64)

    def set_center_hz(self, hz: float):
        if abs(float(hz) - self.center_hz) > 0.5:
            self.center_hz = float(hz)
            self.base_hz = self.center_hz - 1.5 * TONE_SPACING_HZ
            self._tone_basis = self._build_basis()

    def _sym_mags(self, seg: np.ndarray) -> np.ndarray:
        """Compute 4-tone magnitudes for a single symbol window."""
        n = self._tone_basis.shape[1]
        if len(seg) < n:
            seg = np.pad(seg, (0, n - len(seg)))
        elif len(seg) > n:
            seg = seg[:n]
        return np.abs(self._tone_basis @ seg.astype(np.float32))

    def _decode_frame(self, start_idx: int) -> str | None:
        # Extract 46 data symbols as soft bipolar bit LLRs
        soft92 = np.zeros(2 * N_DATA, dtype=np.float32)
        for j in range(N_DATA):
            s_i = start_idx + int(round((N_SYNC + j) * self.sps))
            seg = self.buf[s_i:s_i + int(round(self.sps))]
            mags = self._sym_mags(seg)
            p = mags / (float(np.sum(mags)) + 1e-7)
            # Bit MSB (tones 2,3 vs 0,1) and LSB (tones 1,3 vs 0,2)
            soft92[2 * j] = (p[2] + p[3]) - (p[0] + p[1])
            soft92[2 * j + 1] = (p[1] + p[3]) - (p[0] + p[2])
        bits46 = _viterbi_decode_simple(soft92)
        payload34 = bits46[:34]
        rx_crc = bits46[34:46]
        if rx_crc != _crc12(payload34):
            return None
        return _unpack_5chars(payload34)

    def feed(self, audio: np.ndarray) -> str:
        if len(audio) == 0:
            return ""
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        out = []
        sps_i = int(round(self.sps))
        step = max(16, sps_i // 4)
        pos = 0

        while pos + self.frame_len <= len(self.buf):
            # Score 13-symbol sync correlation at candidate offset `pos`
            score = 0.0
            noise = 0.0
            for k in range(N_SYNC):
                si = pos + int(round(k * self.sps))
                mags = self._sym_mags(self.buf[si:si + sps_i])
                st = int(SYNC_13[k])
                score += float(mags[st])
                noise += float(np.sum(mags) - mags[st]) / 3.0
            ratio = score / (noise + 1e-6)
            if ratio > 2.2:
                # Local refinement within ±step
                best_pos, best_r = pos, ratio
                for off in range(max(0, pos - step), min(len(self.buf) - self.frame_len, pos + step + 1), max(4, step // 4)):
                    sc = ns = 0.0
                    for k in range(N_SYNC):
                        si = off + int(round(k * self.sps))
                        mags = self._sym_mags(self.buf[si:si + sps_i])
                        st = int(SYNC_13[k])
                        sc += float(mags[st])
                        ns += float(np.sum(mags) - mags[st]) / 3.0
                    rr = sc / (ns + 1e-6)
                    if rr > best_r:
                        best_r, best_pos = rr, off
                txt = self._decode_frame(best_pos)
                if txt is not None:
                    out.append(txt)
                    pos = best_pos + self.frame_len - step
                    continue
            pos += step

        if pos > 0:
            self.buf = self.buf[pos:]
        return "".join(out)
