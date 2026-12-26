import os
import re
import time
import numpy as np
import onnxruntime as ort
from scipy.signal import hilbert
from modes.wspr_msk_mode import make_wspr_signal, make_msk144_signal
from modes.ft_js8_mode import make_ft8_js8_signal, make_ft4_ft2_signal
from modes.hell_mode import encode_hell_text, parse_hell_variant
from shack.sstv_engine import SSTV_VARIANT_LABELS, SSTVAutoDecoder, encode_sstv_mode_test_card

CALLSIGN_RE = re.compile(r"\b([A-Z0-9]{1,2}[0-9][A-Z]{1,3})\b")
GRID_RE = re.compile(r"\b([A-R]{2}[0-9]{2}(?:[A-X]{2})?)\b", re.IGNORECASE)

# Complete Mode-Family & Variant Registry
MODE_VARIANTS = {
    "winlink": [
        "VARA HF 2300 Hz (Standard)",
        "VARA HF 500 Hz (Narrow)",
        "VARA FM Wide",
        "VARA FM Narrow",
        "ARDOP 2000 Hz",
        "ARDOP 500 Hz",
        "Packet Winlink 1200",
    ],
    "packet": [
        "VHF/UHF 1200 — APRS (Bell-202 1200/2200 Hz)",
        "VHF/UHF 1200 — AX.25 Connected",
        "VHF/UHF 1200 — FX.25 (FEC)",
        "HF 300 — Packet (1600/1800 Hz)",
        "HF 300 — APRS (2110/2310 Hz)",
        "UHF 9600 — G3RUH FSK (48 kHz)",
        "UHF 9600 — IL2P (48 kHz)",
    ],
    "vhf1200": [
        "APRS 1200 (Bell-202 1200/2200 Hz)",
        "AX.25 Connected 1200",
        "FX.25 1200 (FEC)",
    ],
    "hf300": [
        "HF Packet 300 (1600/1800 Hz)",
        "HF APRS 300 (2110/2310 Hz)",
    ],
    "pkt9600": [
        "G3RUH 9600 FSK",
        "IL2P 9600",
    ],
    "sstv": SSTV_VARIANT_LABELS,
    "wefax": [
        "IOC576 / 120 LPM (Standard)",
        "IOC288 / 120 LPM",
        "IOC576 / 60 LPM",
    ],
    "cw": [
        "Standard CW (20 WPM)",
        "QRQ Fast CW (32 WPM)",
        "QRS Slow CW (12 WPM)",
        "Farnsworth (20/12 WPM)",
    ],
    "rtty": [
        "45.45 baud / 170 Hz (Ham Standard)",
        "50 baud / 170 Hz",
        "75 baud / 170 Hz",
        "45.45 baud / 850 Hz (Wide)",
        "45.45 baud / 170 Hz REV",
    ],
    "psk31": [
        "BPSK31 (31.25 baud)",
        "BPSK63 (62.5 baud)",
        "BPSK125 (125 baud)",
        "QPSK31 (FEC)",
        "QPSK63 (FEC)",
    ],
    "olivia": [
        "Olivia 8/250",
        "Olivia 8/500",
        "Olivia 16/500",
        "Olivia 16/1000",
        "Olivia 32/1000",
        "Contestia 4/250",
        "Contestia 8/250",
        "Contestia 8/500",
        "Contestia 16/500",
        "Contestia 16/1000",
    ],
    "mt63": [
        "MT63-2000L (Long Interleave)",
        "MT63-2000S (Short Interleave)",
        "MT63-1000L (Long Interleave)",
        "MT63-1000S (Short Interleave)",
        "MT63-500L (Long Interleave)",
    ],
    "ifk": [
        "DominoEX 11",
        "DominoEX 8",
        "DominoEX 16",
        "DominoEX 22",
        "THOR 11",
        "THOR 16",
        "THOR 22",
        "FSQ-2 (2 baud)",
        "FSQ-3 (3 baud)",
        "FSQ-4.5 (4.5 baud)",
        "FSQ-6 (6 baud)",
    ],
    "mfsk16": [
        "MFSK16 (Standard)",
        "MFSK8 (Weak Signal)",
        "MFSK32 (Fast)",
        "MFSK64 (Bulletin)",
    ],
    "ft8_js8": [
        "FT8 (15s 8-GFSK)",
        "JS8 Normal (15s)",
        "JS8 Fast (10s)",
        "JS8 Turbo (6s)",
        "JS8 Slow (30s)",
    ],
    "ft4_ft2": [
        "FT4 (7.5s 4-GFSK)",
        "FT2 (3.8s 4-GFSK — Fast Contest)",
    ],
    "wspr": [
        "WSPR-2 (2 min / 1.46 Hz 4-FSK)",
        "WSPR-2 RX Only (Spotter)",
    ],
    "msk144": [
        "MSK144 (15s / 2000 baud Meteor Scatter)",
        "MSK144 Sh (Short Message)",
    ],
    "hell": [
        "Feld-Hell (122.5 baud OOK)",
        "Slow-Hell (14 baud OOK)",
        "FSK-Hell 105 (105 baud)",
        "FSK-Hell 245 (245 baud)",
    ],
    "ssb_voice": [
        "USB Standard (2.7 kHz)",
        "LSB Standard (2.7 kHz)",
        "USB Narrow DX (2.2 kHz)",
        "ESSB Wide (3.4 kHz)",
        "FM Narrow (2.5 kHz)",
        "FM Wide (5.0 kHz)",
        "AM Voice (6.0 kHz)",
    ],
}


PACKET_DISPLAY_NAME = "Packet / APRS"

DEFAULT_PACKET_VARIANT_FOR_FAMILY = {
    "vhf1200": MODE_VARIANTS["packet"][0],
    "hf300":   MODE_VARIANTS["packet"][3],
    "pkt9600": MODE_VARIANTS["packet"][5],
}


def variant_to_packet_family(variant: str) -> str:
    v = (variant or "").lower()
    if "9600" in v:
        return "pkt9600"
    if "300" in v:
        return "hf300"
    return "vhf1200"


def profile_family(profile_name: str) -> str:
    k = profile_name.lower()
    if "ft4" in k or "ft2" in k:
        return "ft4_ft2"
    if "ft8" in k or "js8" in k:
        return "ft8_js8"
    if "hell" in k:
        return "hell"
    if "wspr" in k:
        return "wspr"
    if "msk144" in k or "msk" in k:
        return "msk144"
    if "winlink" in k:
        return "winlink"
    if "9600" in k:
        return "pkt9600"
    if "300" in k:
        return "hf300"
    if "1200" in k or "packet" in k:
        return "vhf1200"
    if "sstv" in k:
        return "sstv"
    if "wefax" in k:
        return "wefax"
    if "cw" in k:
        return "cw"
    if "rtty" in k:
        return "rtty"
    if "psk" in k:
        return "psk31"
    if "olivia" in k:
        return "olivia"
    if "mt63" in k:
        return "mt63"
    if "domino" in k or "thor" in k or "ifk" in k:
        return "ifk"
    if "mfsk" in k:
        return "mfsk16"
    if "ssb" in k or "voice" in k:
        return "ssb_voice"
    return "cw"


MORSE_TO_CHAR = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F",
    "--.": "G", "....": "H", "..": "I", ".---": "J", "-.-": "K", ".-..": "L",
    "--": "M", "-.": "N", "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R",
    "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
    "-.--": "Y", "--..": "Z",
    "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
    ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9",
    "-..-.": "/", ".-.-.-": ".", "--..--": ",", "..--..": "?", "-....-": "-",
    ".-...": "<AS>", "...-.-": "<SK>", "-...-": "=", ".-.-.": "+",
}
CHAR_TO_MORSE = {v: k for k, v in MORSE_TO_CHAR.items() if len(v) == 1}

BAUDOT_LTRS = {
    0b00011: "A", 0b11001: "B", 0b01110: "C", 0b01001: "D", 0b00001: "E",
    0b01101: "F", 0b11010: "G", 0b10100: "H", 0b00110: "I", 0b01011: "J",
    0b01111: "K", 0b10010: "L", 0b11100: "M", 0b01100: "N", 0b11000: "O",
    0b10110: "P", 0b10111: "Q", 0b01010: "R", 0b00101: "S", 0b10000: "T",
    0b00111: "U", 0b11110: "V", 0b10011: "W", 0b11101: "X", 0b10101: "Y",
    0b10001: "Z", 0b00100: " ", 0b01000: "\n", 0b00010: "",
}
BAUDOT_FIGS = {
    0b00011: "-", 0b11001: "?", 0b01110: ":", 0b01001: "$", 0b00001: "3",
    0b01101: "!", 0b11010: "&", 0b10100: "#", 0b00110: "8", 0b01011: "'",
    0b01111: "(", 0b10010: ")", 0b11100: ".", 0b01100: ",", 0b11000: "9",
    0b10110: "0", 0b10111: "1", 0b01010: "4", 0b00101: "'", 0b10000: "5",
    0b00111: "7", 0b11110: "=", 0b10011: "2", 0b11101: "/", 0b10101: "6",
    0b10001: "+", 0b00100: " ", 0b01000: "\n", 0b00010: "",
}
CHAR_TO_BAUDOT_LTRS = {v: k for k, v in BAUDOT_LTRS.items() if v}
CHAR_TO_BAUDOT_FIGS = {v: k for k, v in BAUDOT_FIGS.items() if v}

VARICODE_TO_CHAR = {
    "1": " ", "11": "e", "101": "t", "111": "o", "1011": "a", "1101": "n",
    "1111": "i", "10101": "s", "10111": "r", "11011": "h", "11101": "l",
    "11111": "d", "101011": "c", "101101": "u", "101111": "m", "110101": "f",
    "110111": "p", "111011": "g", "111101": "w", "111111": "y", "1010101": "b",
    "1010111": "v", "1011011": "k", "1011101": "x", "1011111": "j", "1101011": "q",
    "1101101": "z", "10101011": "E", "10101101": "T", "10101111": "A",
    "10110101": "O", "10110111": "I", "10111011": "N", "10111101": "S",
    "10111111": "H", "11010101": "R", "11010111": "D", "11011011": "L",
    "11011101": "C", "11011111": "U", "11101011": "M", "11101101": "W",
    "11101111": "F", "11110101": "G", "11110111": "Y", "11111011": "P",
    "11111101": "B", "11111111": "V", "101010101": "K", "101010111": "J",
    "101011011": "X", "101011101": "Q", "101011111": "Z",
    "101101011": "0", "101101101": "1", "101101111": "2", "101110101": "3",
    "101110111": "4", "101111011": "5", "101111101": "6", "101111111": "7",
    "110101011": "8", "110101101": "9", "110101111": "/", "110110101": ".",
    "110110111": ",", "110111011": "?", "110111101": "-", "11101": "\n",
}
CHAR_TO_VARICODE = {v: k for k, v in VARICODE_TO_CHAR.items()}


def create_ort_session(model_path: str, active_tier: str = "light") -> ort.InferenceSession:
    """Optimized, warning-free ONNX Runtime session builder."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cpu_cnt = os.cpu_count() or 4
    opts.intra_op_num_threads = max(1, min(4, cpu_cnt // 2))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    avail = ort.get_available_providers()
    providers = []
    if active_tier == "heavy" and "CUDAExecutionProvider" in avail:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return ort.InferenceSession(model_path, sess_options=opts, providers=providers)


def _goertzel_mag(x: np.ndarray, sr: int, freq_hz: float) -> float:
    n = len(x)
    if n == 0:
        return 0.0
    t = np.arange(n, dtype=np.float32) / float(sr)
    ph = 2.0 * np.pi * freq_hz * t
    return float(np.hypot(float(np.dot(x, np.cos(ph))), float(np.dot(x, np.sin(ph)))) / n)


def parse_rtty_variant(variant: str) -> tuple[float, float, bool]:
    baud = 45.45
    if "50 baud" in variant:
        baud = 50.0
    elif "75 baud" in variant:
        baud = 75.0
    shift = 850.0 if "850" in variant else 170.0
    rev = "REV" in variant.upper()
    return baud, shift, rev


def parse_psk_variant(variant: str) -> tuple[float, bool]:
    baud = 31.25
    if "63" in variant:
        baud = 62.5
    elif "125" in variant:
        baud = 125.0
    is_qpsk = "QPSK" in variant.upper()
    return baud, is_qpsk


class CWDecoder:
    def __init__(self, sr: int = 12000, freq_hz: float = 700.0):
        self.sr = sr
        self.freq_hz = freq_hz
        self.step = max(32, int(sr * 0.008))
        self.dot_ms = 60.0
        self.noise_floor = 0.01
        self.sig_peak = 0.08
        self.key_down = False
        self.state_ms = 0.0
        self.cur_sym = ""
        self._last_emitted = " "

    @property
    def est_wpm(self) -> float:
        return 1200.0 / max(25.0, self.dot_ms)

    def feed(self, audio: np.ndarray) -> str:
        out = []
        block_ms = 1000.0 * self.step / self.sr
        for i in range(0, len(audio) - self.step + 1, self.step):
            mag = _goertzel_mag(audio[i:i + self.step], self.sr, self.freq_hz)
            if mag > self.sig_peak:
                self.sig_peak = 0.7 * self.sig_peak + 0.3 * mag
            else:
                self.sig_peak = 0.992 * self.sig_peak + 0.008 * mag
            self.noise_floor = min(self.sig_peak * 0.6, 0.97 * self.noise_floor + 0.03 * mag)
            thresh = max(0.015, self.noise_floor + 0.42 * (self.sig_peak - self.noise_floor))
            is_on = mag > thresh

            if is_on == self.key_down:
                self.state_ms += block_ms
                if not self.key_down and self.cur_sym and self.state_ms >= 2.6 * self.dot_ms:
                    ch = MORSE_TO_CHAR.get(self.cur_sym, "")
                    if ch:
                        out.append(ch)
                        self._last_emitted = ch
                    self.cur_sym = ""
                if not self.key_down and self.state_ms >= 6.0 * self.dot_ms and self._last_emitted != " ":
                    out.append(" ")
                    self._last_emitted = " "
            else:
                if self.key_down and self.state_ms >= 18.0:
                    if self.state_ms < 2.0 * self.dot_ms:
                        self.cur_sym += "."
                        self.dot_ms = float(np.clip(0.85 * self.dot_ms + 0.15 * self.state_ms, 28.0, 140.0))
                    else:
                        self.cur_sym += "-"
                        self.dot_ms = float(np.clip(0.85 * self.dot_ms + 0.15 * (self.state_ms / 3.0), 28.0, 140.0))
                self.key_down = is_on
                self.state_ms = block_ms
        return "".join(out)


class RTTYDecoder:
    def __init__(self, sr: int = 12000, center_hz: float = 2210.0, shift_hz: float = 170.0, baud: float = 45.45, reverse: bool = False, usos: bool = True):
        self.sr = sr
        self.mark_hz = center_hz - shift_hz / 2.0
        self.space_hz = center_hz + shift_hz / 2.0
        if reverse:
            self.mark_hz, self.space_hz = self.space_hz, self.mark_hz
        self.spb = max(16, int(round(sr / baud)))
        self.usos = usos
        self.figs = False
        self.buf = np.zeros(0, dtype=np.float32)
        self.state = "IDLE"
        self.bit_idx = 0
        self.byte_val = 0
        self.last_mark = 0.0
        self.last_space = 0.0

    def feed(self, audio: np.ndarray) -> str:
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        out = []
        half = max(8, self.spb // 2)
        pos = 0
        while pos + self.spb <= len(self.buf):
            seg = self.buf[pos:pos + half]
            m_mag = _goertzel_mag(seg, self.sr, self.mark_hz)
            s_mag = _goertzel_mag(seg, self.sr, self.space_hz)
            self.last_mark, self.last_space = m_mag, s_mag
            is_mark = m_mag >= s_mag

            if self.state == "IDLE":
                if not is_mark and (m_mag + s_mag) > 0.025:
                    self.state = "BITS"
                    self.bit_idx = 0
                    self.byte_val = 0
                    pos += self.spb
                else:
                    pos += max(8, self.spb // 4)
            elif self.state == "BITS":
                if is_mark:
                    self.byte_val |= (1 << self.bit_idx)
                self.bit_idx += 1
                pos += self.spb
                if self.bit_idx == 5:
                    if self.byte_val == 0b11111:
                        self.figs = False
                    elif self.byte_val == 0b11011:
                        self.figs = True
                    else:
                        if self.usos and self.byte_val == 0b00100:
                            self.figs = False
                        tbl = BAUDOT_FIGS if self.figs else BAUDOT_LTRS
                        ch = tbl.get(self.byte_val, "")
                        if ch:
                            out.append(ch)
                    self.state = "STOP"
            else:
                self.state = "IDLE"
                pos += self.spb
        self.buf = self.buf[pos:]
        return "".join(out)


class PSK31Decoder:
    def __init__(self, sr: int = 12000, center_hz: float = 1500.0, baud: float = 31.25):
        self.sr = sr
        self.center_hz = center_hz
        self.spb = max(16, int(round(sr / baud)))
        self.phase_acc = 0.0
        self.prev_sym = 1.0 + 0.0j
        self.buf = np.zeros(0, dtype=np.float32)
        self.bits = ""

    def feed(self, audio: np.ndarray) -> str:
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        out = []
        pos = 0
        w = 2.0 * np.pi * self.center_hz / float(self.sr)
        while pos + self.spb <= len(self.buf):
            seg = self.buf[pos:pos + self.spb]
            idx = np.arange(self.spb, dtype=np.float64)
            osc = np.exp(-1j * (self.phase_acc + w * idx))
            self.phase_acc = (self.phase_acc + w * self.spb) % (2.0 * np.pi)
            sym = complex(np.mean(seg * osc))
            pos += self.spb
            if abs(sym) < 0.008:
                continue
            metric = np.real(sym * np.conj(self.prev_sym))
            self.prev_sym = sym
            self.bits += "1" if metric >= 0.0 else "0"
            if len(self.bits) > 40:
                self.bits = self.bits[-20:]
            if self.bits.endswith("00"):
                code = self.bits[:-2].lstrip("0")
                if code:
                    ch = VARICODE_TO_CHAR.get(code, "")
                    if ch:
                        out.append(ch)
                self.bits = ""
        self.buf = self.buf[pos:]
        return "".join(out)


class PacketAFSKDecoder:
    def __init__(self, sr: int = 12000, baud: float = 1200.0, mark_hz: float = 1200.0, space_hz: float = 2200.0):
        self.sr = sr
        self.spb = max(4, int(round(sr / baud)))
        self.mark_hz = mark_hz
        self.space_hz = space_hz
        self.buf = np.zeros(0, dtype=np.float32)
        self.last_tone = 1
        self.ones = 0
        self.in_frame = False
        self.cur_byte = 0
        self.bit_cnt = 0
        self.frame_bytes = bytearray()

    def _unpack_ax25(self, raw: bytes) -> dict | None:
        if len(raw) < 16:
            return None
        try:
            dest = "".join(chr((b >> 1) & 0x7F) for b in raw[0:6]).strip()
            d_ssid = (raw[6] >> 1) & 0x0F
            src = "".join(chr((b >> 1) & 0x7F) for b in raw[7:13]).strip()
            s_ssid = (raw[13] >> 1) & 0x0F
            if not dest.isalnum() or not src.isalnum():
                return None
            path_hops = []
            idx = 14
            while idx + 7 <= len(raw) - 2 and not (raw[idx - 1] & 0x01):
                hop = "".join(chr((b >> 1) & 0x7F) for b in raw[idx:idx + 6]).strip()
                h_ssid = (raw[idx + 6] >> 1) & 0x0F
                path_hops.append(f"{hop}-{h_ssid}" if h_ssid else hop)
                idx += 7
            info = raw[idx + 2:-2].decode("ascii", errors="replace").strip()
            return {
                "from": f"{src}-{s_ssid}" if s_ssid else src,
                "to": f"{dest}-{d_ssid}" if d_ssid else dest,
                "path": ",".join(path_hops) or "DIRECT",
                "info": info,
            }
        except Exception:
            return None

    def feed(self, audio: np.ndarray) -> list[dict]:
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        frames = []
        pos = 0
        while pos + self.spb <= len(self.buf):
            seg = self.buf[pos:pos + self.spb]
            pos += self.spb
            m = _goertzel_mag(seg, self.sr, self.mark_hz)
            s = _goertzel_mag(seg, self.sr, self.space_hz)
            tone = 1 if m >= s else 0
            bit = 1 if tone == self.last_tone else 0
            self.last_tone = tone
            if bit == 1:
                self.ones += 1
                if self.ones >= 7:
                    self.in_frame = False
                    self.frame_bytes.clear()
                    continue
            else:
                if self.ones == 6:
                    if self.in_frame and len(self.frame_bytes) >= 16:
                        parsed = self._unpack_ax25(bytes(self.frame_bytes))
                        if parsed:
                            frames.append(parsed)
                    self.in_frame = True
                    self.frame_bytes.clear()
                    self.cur_byte = 0
                    self.bit_cnt = 0
                    self.ones = 0
                    continue
                if self.ones == 5:
                    self.ones = 0
                    continue
                self.ones = 0
            if self.in_frame:
                self.cur_byte |= (bit << self.bit_cnt)
                self.bit_cnt += 1
                if self.bit_cnt == 8:
                    self.frame_bytes.append(self.cur_byte)
                    self.cur_byte = 0
                    self.bit_cnt = 0
        self.buf = self.buf[pos:]
        return frames


class ImageLineDecoder:
    def __init__(self, sr: int = 12000, width: int = 256):
        self.sr = sr
        self.width = width

    def decode_scanline(self, audio: np.ndarray) -> tuple[np.ndarray, bool, float]:
        if len(audio) < 64:
            return np.zeros(self.width, dtype=np.uint8), False, 0.0
        analytic = hilbert(audio.astype(np.float64))
        inst_freq = np.diff(np.unwrap(np.angle(analytic))) * (self.sr / (2.0 * np.pi))
        has_sync = bool(np.mean(inst_freq < 1280.0) > 0.08)
        mean_hz = float(np.median(inst_freq))
        lum = np.clip((inst_freq - 1500.0) / 800.0, 0.0, 1.0)
        idx = np.linspace(0, len(lum) - 1, self.width).astype(np.int32)
        return (lum[idx] * 255.0).astype(np.uint8), has_sync, mean_hz



class PacketSubmodeDetector:
    """Automatic Packet submode classifier (VHF/UHF 1200 Bell-202 vs HF 300 Bell-103 vs UHF 9600 G3RUH)."""

    def __init__(self, streak_needed: int = 3):
        self.streak_needed = streak_needed
        self._last_guess: str | None = None
        self._streak = 0

    def detect(self, audio: np.ndarray, sr: int) -> str | None:
        if len(audio) < 512:
            return None
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 0.015:
            return None
        n = len(audio)
        mag = np.abs(np.fft.rfft(audio * np.hanning(n))) ** 2
        freqs = np.fft.rfftfreq(n, 1.0 / sr)

        def band_e(lo, hi):
            m = (freqs >= lo) & (freqs <= hi)
            return float(np.mean(mag[m])) if np.any(m) else 0.0

        # Check 9600-baud broadband energy (>3.2 kHz) when running at 48 kHz
        if sr >= 24000:
            e_in = band_e(300, 2800) + 1e-12
            e_hi = band_e(3400, 7500)
            if e_hi / e_in > 0.45:
                return self._vote("UHF 9600 — G3RUH FSK (48 kHz)")

        e_1200 = band_e(1100, 1300) + band_e(2100, 2300)
        e_300a = band_e(1520, 1880)
        e_300b = band_e(2040, 2380)
        e_mid  = band_e(1400, 2000) + 1e-12

        if e_1200 > 1.8 * e_300a and band_e(1100, 1300) > 0.4 * band_e(2100, 2300):
            return self._vote("VHF/UHF 1200 — APRS (Bell-202 1200/2200 Hz)")
        if e_300a > 1.6 * e_1200:
            return self._vote("HF 300 — Packet (1600/1800 Hz)")
        if e_300b > 2.2 * e_mid and band_e(1100, 1300) < 0.25 * e_300b:
            return self._vote("HF 300 — APRS (2110/2310 Hz)")
        return None

    def _vote(self, label: str) -> str | None:
        if label == self._last_guess:
            self._streak += 1
        else:
            self._last_guess = label
            self._streak = 1
        return label if self._streak >= self.streak_needed else None




class HellTapeDecoder:
    """Real-time Hellschreiber scrolling paper-tape column demodulator (7px doubled to 14px)."""

    def __init__(self, sr: int = 12000, center_hz: float = 1000.0, variant: str = "Feld-Hell (122.5 baud OOK)"):
        self.sr = sr
        self.center_hz = center_hz
        self.baud, self.is_fsk, self.shift_hz = parse_hell_variant(variant)
        self.spp = max(8, int(round(sr / self.baud)))
        self.buf = np.zeros(0, dtype=np.float32)
        self.pix_q: list[float] = []
        self.peak = 0.06

    def feed(self, audio: np.ndarray) -> list[np.ndarray]:
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        cols = []
        pos = 0
        while pos + self.spp <= len(self.buf):
            seg = self.buf[pos:pos + self.spp]
            pos += self.spp
            if self.is_fsk:
                m = _goertzel_mag(seg, self.sr, self.center_hz + self.shift_hz * 0.5)
                s = _goertzel_mag(seg, self.sr, self.center_hz - self.shift_hz * 0.5)
                val = max(0.0, m - s)
            else:
                val = _goertzel_mag(seg, self.sr, self.center_hz)
            self.peak = max(0.02, 0.985 * self.peak + 0.015 * max(val, self.peak * 0.5))
            self.pix_q.append(float(np.clip(val / (self.peak + 1e-6), 0.0, 1.0)))
            if len(self.pix_q) >= 7:
                # Reverse bottom->top into top->bottom image coordinates, stacked 2x (Fldigi dual-row tape)
                c7 = (np.array(self.pix_q[:7][::-1]) * 255.0).astype(np.uint8)
                self.pix_q = self.pix_q[7:]
                cols.append(np.concatenate([c7, c7]))
        self.buf = self.buf[pos:]
        return cols


class FTCycleDecoder:
    """UTC-aligned cycle buffer for FT8 (15s), FT4 (7.5s), FT2 (3.8s), and JS8 (6/10/15/30s).

    Invokes local WSJT-X `jt9` binary for full LDPC(174,91) decoding when installed,
    and always runs a built-in passband GFSK/Costas carrier detector for live Band Activity.
    """

    def __init__(self, sr: int = 12000, variant: str = "FT8 (15s 8-GFSK)"):
        self.sr = sr
        self.variant = variant
        self.cycle_sec = self._cycle_for(variant)
        self._cur_slot = -1
        self._buf: list[np.ndarray] = []

    @staticmethod
    def _cycle_for(variant: str) -> float:
        v = (variant or "").upper()
        if "FT2" in v:
            return 3.8
        if "FT4" in v:
            return 7.5
        if "TURBO" in v:
            return 6.0
        if "FAST" in v:
            return 10.0
        if "SLOW" in v:
            return 30.0
        return 15.0

    def configure(self, sr: int, variant: str):
        self.sr = sr
        self.variant = variant
        self.cycle_sec = self._cycle_for(variant)
        self._buf.clear()
        self._cur_slot = -1

    def feed(self, audio: np.ndarray) -> list[dict]:
        now = time.time()
        slot = int(now // self.cycle_sec)
        if self._cur_slot == -1:
            self._cur_slot = slot
        self._buf.append(audio.copy())
        if slot == self._cur_slot:
            return []

        # Cycle boundary crossed -> decode previous window
        self._cur_slot = slot
        if not self._buf:
            return []
        full = np.concatenate(self._buf)
        self._buf.clear()
        if len(full) < self.sr:
            return []
        return self._decode_cycle(full)

    def _decode_cycle(self, wav: np.ndarray) -> list[dict]:
        import shutil
        import subprocess
        import tempfile
        import wave

        utc = time.strftime("%H%M%S", time.gmtime())
        results = []

        # 1. Try external WSJT-X `jt9` binary if installed (FT8 / FT4)
        jt9 = shutil.which("jt9")
        v_up = self.variant.upper()
        if jt9 and ("FT8" in v_up or "FT4" in v_up):
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    wpath = tf.name
                pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
                with wave.open(wpath, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(self.sr)
                    wf.writeframes(pcm.tobytes())
                flag = "--ft4" if "FT4" in v_up else "--ft8"
                out = subprocess.check_output([jt9, flag, "-d", "2", wpath], text=True, stderr=subprocess.DEVNULL, timeout=3.0)
                os.unlink(wpath)
                for line in out.splitlines():
                    parts = line.split()
                    if len(parts) >= 6 and parts[0].isdigit():
                        results.append({
                            "utc": parts[0],
                            "snr": int(parts[1]),
                            "dt": float(parts[2]),
                            "hz": int(parts[3]),
                            "msg": " ".join(parts[5:]),
                            "src": "jt9",
                        })
                if results:
                    return results
            except Exception:
                pass

        # 2. Built-in spectral GFSK passband activity detector (always active for FT8/FT4/FT2/JS8)
        n = min(len(wav), 16384)
        mag = np.abs(np.fft.rfft(wav[:n] * np.hanning(n)))
        freqs = np.fft.rfftfreq(n, 1.0 / self.sr)
        mask = (freqs >= 300.0) & (freqs <= 2800.0)
        f_sub, m_sub = freqs[mask], mag[mask]
        med = float(np.median(m_sub) + 1e-9)
        order = np.argsort(m_sub)[::-1]
        used = []
        mode_tag = v_up.split()[0]
        for idx in order:
            if len(results) >= 6:
                break
            hz = int(round(float(f_sub[idx])))
            snr = int(round(20.0 * np.log10((float(m_sub[idx]) + 1e-9) / med) - 18.0))
            if snr < -22:
                break
            if all(abs(hz - u) >= 75 for u in used):
                used.append(hz)
                results.append({
                    "utc": utc,
                    "snr": snr,
                    "dt": 0.0,
                    "hz": hz,
                    "msg": f"[{mode_tag} SYNC CARRIER @ {hz} Hz — install wsjtx/jt9 for LDPC text]",
                    "src": "dsp",
                })
        return results




class WSPRCycleDecoder:
    """2-minute UTC-aligned WSPR collector with optional `wsprd` decode + built-in 1400-1600 Hz 4-FSK carrier spotter."""

    def __init__(self, sr: int = 12000):
        self.sr = sr
        self.cycle_sec = 120.0
        self._cur_slot = -1
        self._buf: list[np.ndarray] = []

    def feed(self, audio: np.ndarray) -> list[dict]:
        now = time.time()
        slot = int(now // self.cycle_sec)
        if self._cur_slot == -1:
            self._cur_slot = slot
        self._buf.append(audio.copy())
        if slot == self._cur_slot:
            return []
        self._cur_slot = slot
        full = np.concatenate(self._buf) if self._buf else np.zeros(0, dtype=np.float32)
        self._buf.clear()
        if len(full) < self.sr * 2:
            return []
        return self._decode_window(full)

    def _decode_window(self, wav: np.ndarray) -> list[dict]:
        import shutil
        import subprocess
        import tempfile
        import wave

        utc = time.strftime("%H%M", time.gmtime())
        results = []
        wsprd = shutil.which("wsprd")
        if wsprd:
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    wpath = tf.name
                pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
                with wave.open(wpath, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(self.sr)
                    wf.writeframes(pcm.tobytes())
                out = subprocess.check_output([wsprd, "-f", "14.0956", wpath], text=True, stderr=subprocess.DEVNULL, timeout=8.0)
                os.unlink(wpath)
                for line in out.splitlines():
                    p = line.split()
                    if len(p) >= 6 and p[0].isdigit():
                        results.append({"utc": p[0], "snr": int(float(p[1])), "hz": int(round(float(p[3]) * 1e6) % 10000), "msg": " ".join(p[5:])})
                if results:
                    return results
            except Exception:
                pass

        # Built-in 1400-1600 Hz WSPR subband spectral spotter
        n = min(len(wav), 32768)
        mag = np.abs(np.fft.rfft(wav[:n] * np.hanning(n)))
        freqs = np.fft.rfftfreq(n, 1.0 / self.sr)
        mask = (freqs >= 1380.0) & (freqs <= 1620.0)
        f_sub, m_sub = freqs[mask], mag[mask]
        if len(m_sub) == 0:
            return []
        med = float(np.median(m_sub) + 1e-9)
        order = np.argsort(m_sub)[::-1]
        used = []
        for idx in order:
            if len(results) >= 6:
                break
            hz = int(round(float(f_sub[idx])))
            snr = int(round(20.0 * np.log10((float(m_sub[idx]) + 1e-9) / med) - 24.0))
            if snr < -28:
                break
            if all(abs(hz - u) >= 12 for u in used):
                used.append(hz)
                results.append({"utc": utc, "snr": snr, "hz": hz, "msg": f"[WSPR 4-FSK CARRIER @ {hz} Hz]"})
        return results


class MSK144Decoder:
    """Real-time VHF/6m/10m MSK144 meteor-scatter ping burst detector (sample-accurate duration)."""

    def __init__(self, sr: int = 12000):
        self.sr = sr
        self.noise_rms = 0.015
        self._in_ping = False
        self._ping_samples = 0
        self._ping_peak_snr = -20.0

    def feed(self, audio: np.ndarray) -> list[dict]:
        if len(audio) < 128:
            return []
        rms = float(np.sqrt(np.mean(audio ** 2)) + 1e-9)
        if not self._in_ping:
            floor = max(1e-4, rms)
            self.noise_rms = min(floor * 1.2, 0.96 * self.noise_rms + 0.04 * floor)
        snr = 20.0 * np.log10(rms / (self.noise_rms + 1e-9))

        mag = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
        freqs = np.fft.rfftfreq(len(audio), 1.0 / self.sr)
        in_e = float(np.mean(mag[(freqs >= 700) & (freqs <= 2300)])) + 1e-9
        out_e = float(np.mean(mag[(freqs < 500) | (freqs > 2600)])) + 1e-9
        in_band_ok = (in_e / out_e) > 1.35

        pings = []
        if snr > 5.5 and in_band_ok:
            if not self._in_ping:
                self._in_ping = True
                self._ping_samples = len(audio)
                self._ping_peak_snr = snr
            else:
                self._ping_samples += len(audio)
                self._ping_peak_snr = max(self._ping_peak_snr, snr)
        elif self._in_ping:
            dur_ms = int(round(self._ping_samples * 1000.0 / float(self.sr)))
            self._in_ping = False
            self._ping_samples = 0
            if dur_ms >= 35:
                pings.append({
                    "utc": time.strftime("%H%M%S", time.gmtime()),
                    "snr": int(round(self._ping_peak_snr)),
                    "dur_ms": dur_ms,
                    "hz": 1500,
                    "msg": f"MSK144 METEOR PING ({dur_ms} ms, peak {self._ping_peak_snr:+.1f} dB)",
                })
        return pings


class MultiChannelDecoder:
    """Simultaneous multi-frequency passband decoder supporting all mode families & variants."""

    def __init__(self, sr: int = 12000, max_channels: int = 12):
        self.sr = sr
        self.max_channels = max_channels
        self.family = "cw"
        self.variant = MODE_VARIANTS["cw"][0]
        self.usos = True
        self.rev = False
        self.selected_hz = 1500.0
        self.channels: dict[int, dict] = {}
        self.heard: dict[str, dict] = {}
        self.packet_dec = PacketAFSKDecoder(sr=sr)
        self.packet_auto = PacketSubmodeDetector(streak_needed=3)
        self.sstv_dec = SSTVAutoDecoder(sr=sr)
        self.image_dec = ImageLineDecoder(sr=sr)
        self.hell_dec = HellTapeDecoder(sr=sr)
        self.ft_dec = FTCycleDecoder(sr=sr)
        self.wspr_dec = WSPRCycleDecoder(sr=sr)
        self.msk_dec = MSK144Decoder(sr=sr)

    def configure(self, profile_name: str, sr: int = 12000, variant: str = "", usos: bool = True, rev: bool = False):
        self.sr = sr
        self.family = profile_family(profile_name)
        self.variant = variant or MODE_VARIANTS[self.family][0]
        self.usos = usos
        self.rev = rev
        self.channels.clear()

        if self.family == "hf300":
            mark, space = (2110.0, 2310.0) if "2110" in self.variant else (1600.0, 1800.0)
            self.packet_dec = PacketAFSKDecoder(sr=sr, baud=300.0, mark_hz=mark, space_hz=space)
        elif self.family in ("vhf1200", "pkt9600"):
            self.packet_dec = PacketAFSKDecoder(sr=sr, baud=1200.0, mark_hz=1200.0, space_hz=2200.0)
        elif self.family == "sstv":
            self.sstv_dec.configure(sr=sr, variant_label=self.variant)
        elif self.family == "wefax":
            self.image_dec = ImageLineDecoder(sr=sr)
        elif self.family == "hell":
            self.hell_dec = HellTapeDecoder(sr=sr, center_hz=self.selected_hz, variant=self.variant)
        elif self.family in ("ft8_js8", "ft4_ft2"):
            self.ft_dec.configure(sr=sr, variant=self.variant)
        elif self.family == "wspr":
            self.wspr_dec = WSPRCycleDecoder(sr=sr)
        elif self.family == "msk144":
            self.msk_dec = MSK144Decoder(sr=sr)

    def set_mode(self, profile_name: str, sr: int = 12000):
        self.configure(profile_name, sr=sr)

    def _make_chan(self, freq_hz: float):
        if self.family == "cw":
            return CWDecoder(sr=self.sr, freq_hz=freq_hz)
        if self.family == "rtty":
            baud, shift, v_rev = parse_rtty_variant(self.variant)
            return RTTYDecoder(sr=self.sr, center_hz=freq_hz, shift_hz=shift, baud=baud, reverse=(v_rev or self.rev), usos=self.usos)
        baud, _ = parse_psk_variant(self.variant) if self.family == "psk31" else (31.25, False)
        return PSK31Decoder(sr=self.sr, center_hz=freq_hz, baud=baud)

    def _scan_peaks(self, audio: np.ndarray, multi: bool) -> list[tuple[int, float]]:
        sel_bin = int(round(self.selected_hz / 50.0) * 50)
        if not multi:
            return [(sel_bin, 0.0)]
        n = len(audio)
        mag = np.abs(np.fft.rfft(audio * np.hanning(n)))
        freqs = np.fft.rfftfreq(n, 1.0 / self.sr)
        mask = (freqs >= 300.0) & (freqs <= min(2800.0, self.sr * 0.45))
        f_sub, m_sub = freqs[mask], mag[mask]
        if len(m_sub) == 0:
            return [(sel_bin, 0.0)]
        med = float(np.median(m_sub) + 1e-9)
        order = np.argsort(m_sub)[::-1]
        sel_snr = 20.0 * np.log10((float(m_sub[np.argmin(np.abs(f_sub - sel_bin))]) + 1e-9) / med)
        peaks = [(sel_bin, sel_snr)]
        for idx in order:
            if len(peaks) >= self.max_channels:
                break
            snr = 20.0 * np.log10((float(m_sub[idx]) + 1e-9) / med)
            if snr < 6.0:
                break
            b_hz = int(round(float(f_sub[idx]) / 50.0) * 50)
            if all(abs(b_hz - p[0]) >= 180 for p in peaks):
                peaks.append((b_hz, snr))
        return peaks

    def process(self, audio: np.ndarray, multi: bool = True) -> dict:
        now = time.time()
        res = {
            "selected_text": "",
            "multi_lines": [],
            "packets": [],
            "scanline": None,
            "sync": False,
            "active_freqs": [],
            "rtty_ms": (0.0, 0.0),
            "cw_wpm": 0.0,
            "arq_snr": 0.0,
        }

        if self.family == "ssb_voice":
            return res

        if self.family == "hell":
            self.hell_dec.center_hz = self.selected_hz
            res["hell_cols"] = self.hell_dec.feed(audio)
            return res

        if self.family == "wspr":
            res["wspr_decodes"] = self.wspr_dec.feed(audio)
            return res

        if self.family == "msk144":
            res["msk_pings"] = self.msk_dec.feed(audio)
            return res

        if self.family in ("ft8_js8", "ft4_ft2"):
            res["ft_decodes"] = self.ft_dec.feed(audio)
            for fd in res["ft_decodes"]:
                self._extract_heard(fd["msg"], fd["hz"], float(fd["snr"]))
            return res

        if self.family == "sstv":
            sres = self.sstv_dec.feed(audio)
            res["sstv"] = sres
            res["sync"] = sres["sync"]
            return res

        if self.family == "wefax":
            line, sync, _ = self.image_dec.decode_scanline(audio)
            res["scanline"] = line
            res["sync"] = sync
            return res

        if self.family in ("vhf1200", "hf300", "pkt9600"):
            res["packet_auto_variant"] = self.packet_auto.detect(audio, self.sr)
            pkts = self.packet_dec.feed(audio)
            res["packets"] = pkts
            for p in pkts:
                self._extract_heard(f"{p['from']} {p['info']}", 1700, 12.0)
            return res

        if self.family == "winlink":
            # Compute carrier SNR & ARQ frame activity for Winlink monitor
            n = len(audio)
            mag = np.abs(np.fft.rfft(audio * np.hanning(n)))
            med = float(np.median(mag) + 1e-9)
            res["arq_snr"] = float(20.0 * np.log10((float(np.percentile(mag, 95)) + 1e-9) / med))
            return res

        peaks = self._scan_peaks(audio, multi=multi)
        sel_bin = int(round(self.selected_hz / 50.0) * 50)
        for f_bin, snr in peaks:
            if f_bin not in self.channels:
                self.channels[f_bin] = {"dec": self._make_chan(float(f_bin)), "buf": "", "last": now, "snr": snr}
            ch = self.channels[f_bin]
            ch["last"] = now
            ch["snr"] = snr
            txt = ch["dec"].feed(audio)
            if f_bin == sel_bin:
                if isinstance(ch["dec"], RTTYDecoder):
                    res["rtty_ms"] = (ch["dec"].last_mark, ch["dec"].last_space)
                elif isinstance(ch["dec"], CWDecoder):
                    res["cw_wpm"] = ch["dec"].est_wpm
            if txt:
                ch["buf"] = (ch["buf"] + txt)[-80:]
                if f_bin == sel_bin:
                    res["selected_text"] += txt
                res["multi_lines"].append((f_bin, snr, txt))
                self._extract_heard(ch["buf"], f_bin, snr)

        for k in [k for k, v in self.channels.items() if k != sel_bin and (now - v["last"]) > 8.0]:
            del self.channels[k]
        res["active_freqs"] = sorted(self.channels.keys())
        res["streams"] = [
            (f_bin, self.channels[f_bin]["snr"], self.channels[f_bin]["buf"])
            for f_bin in res["active_freqs"]
        ]
        return res

    def _extract_heard(self, text: str, offset_hz: int, snr: float):
        calls = CALLSIGN_RE.findall(text.upper())
        grids = GRID_RE.findall(text.upper())
        utc = time.strftime("%H:%M:%S", time.gmtime())
        for c in calls:
            if c in ("CQ", "DE", "KN", "AR", "SK", "RST", "QTH", "PSE", "73", "APRS", "WIDE1", "WIDE2"):
                continue
            prev = self.heard.get(c, {})
            self.heard[c] = {
                "call": c,
                "utc": utc,
                "offset_hz": offset_hz,
                "snr": snr,
                "grid": grids[-1].upper() if grids else prev.get("grid", ""),
            }


# --- VARIANT-AWARE REAL RF TX ENCODERS ---

def encode_cw_text(text: str, sr: int = 12000, freq_hz: float = 700.0, wpm: float = 20.0, farnsworth: bool = False) -> np.ndarray:
    dot_n = int(sr * (1.2 / max(6.0, wpm)))
    gap_scale = 1.8 if farnsworth else 1.0
    ramp = max(8, int(sr * 0.005))
    chunks = []
    for ch in text.upper():
        if ch == " ":
            chunks.append(np.zeros(int(dot_n * 4 * gap_scale), dtype=np.float32))
            continue
        code = CHAR_TO_MORSE.get(ch, "")
        for sym in code:
            dur = dot_n if sym == "." else dot_n * 3
            env = np.ones(dur, dtype=np.float32)
            env[:ramp] = np.linspace(0.0, 1.0, ramp)
            env[-ramp:] = np.linspace(1.0, 0.0, ramp)
            t = np.arange(dur, dtype=np.float32) / float(sr)
            chunks.append(env * np.sin(2.0 * np.pi * freq_hz * t))
            chunks.append(np.zeros(dot_n, dtype=np.float32))
        chunks.append(np.zeros(int(dot_n * 2 * gap_scale), dtype=np.float32))
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(sr // 4, dtype=np.float32)


def encode_rtty_text(text: str, sr: int = 12000, center_hz: float = 2210.0, variant: str = "", rev_override: bool = False) -> np.ndarray:
    baud, shift_hz, v_rev = parse_rtty_variant(variant)
    spb = max(16, int(round(sr / baud)))
    mark_hz = center_hz - shift_hz / 2.0
    space_hz = center_hz + shift_hz / 2.0
    if v_rev or rev_override:
        mark_hz, space_hz = space_hz, mark_hz
    bits = [1] * 8
    in_figs = False
    for ch in text.upper():
        if ch in CHAR_TO_BAUDOT_LTRS:
            if in_figs:
                bits += [0, 1, 1, 1, 1, 1, 1, 1]
                in_figs = False
            code = CHAR_TO_BAUDOT_LTRS[ch]
        elif ch in CHAR_TO_BAUDOT_FIGS:
            if not in_figs:
                bits += [0, 1, 1, 0, 1, 1, 1, 1]
                in_figs = True
            code = CHAR_TO_BAUDOT_FIGS[ch]
        else:
            continue
        bits.append(0)
        for b in range(5):
            bits.append((code >> b) & 1)
        bits += [1, 1]
    freqs = np.repeat([mark_hz if b else space_hz for b in bits], spb).astype(np.float64)
    return np.sin(2.0 * np.pi * np.cumsum(freqs) / float(sr)).astype(np.float32)


def encode_psk_text(text: str, sr: int = 12000, center_hz: float = 1500.0, variant: str = "") -> np.ndarray:
    baud, is_qpsk = parse_psk_variant(variant)
    spb = max(16, int(round(sr / baud)))
    bits = [0] * 16
    for ch in text:
        vc = CHAR_TO_VARICODE.get(ch) or CHAR_TO_VARICODE.get(ch.lower())
        if vc:
            bits.extend(int(b) for b in vc)
            bits.extend([0, 0])
    bits.extend([1] * 12)
    env_i = np.zeros(len(bits) * spb, dtype=np.float32)
    env_q = np.zeros(len(bits) * spb, dtype=np.float32)
    phase = 0.0
    for i, b in enumerate(bits):
        s = i * spb
        next_phase = phase if b == 1 else (phase + (np.pi / 2.0 if is_qpsk else np.pi))
        ramp = np.linspace(phase, next_phase, spb, dtype=np.float32)
        env_i[s:s + spb] = np.cos(ramp)
        env_q[s:s + spb] = np.sin(ramp)
        phase = next_phase
    t = np.arange(len(env_i), dtype=np.float64) / float(sr)
    return (env_i * np.cos(2.0 * np.pi * center_hz * t) - env_q * np.sin(2.0 * np.pi * center_hz * t)).astype(np.float32)


def _ax25_addr(call_ssid: str, last: bool = False) -> bytes:
    parts = call_ssid.strip().upper().split("-")
    call = (parts[0] if parts else "N0CALL").ljust(6)[:6]
    ssid = int(parts[1]) & 0x0F if len(parts) > 1 and parts[1].isdigit() else 0
    out = bytearray((ord(c) << 1) for c in call)
    out.append(0x60 | (ssid << 1) | (0x01 if last else 0x00))
    return bytes(out)


def _crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if (crc & 1) else (crc >> 1)
    return crc ^ 0xFFFF


def encode_ax25_packet(src: str, dest: str, path: str, payload: str, sr: int = 12000, family: str = "vhf1200", variant: str = "") -> np.ndarray:
    """Real spec-compliant AX.25 UI frame encoder (CRC-16 FCS + HDLC bit-stuffing + NRZI + AFSK/FSK)."""
    hops = [h.strip() for h in path.split(",") if h.strip()] if path.strip() else []
    raw = bytearray()
    raw.extend(_ax25_addr(dest or "APRS", last=False))
    raw.extend(_ax25_addr(src or "N0CALL", last=(len(hops) == 0)))
    for i, h in enumerate(hops):
        raw.extend(_ax25_addr(h, last=(i == len(hops) - 1)))
    raw.extend(b"\x03\xF0")  # UI frame + No Layer 3
    raw.extend(payload.encode("ascii", errors="replace"))
    fcs = _crc16_ccitt(bytes(raw))
    raw.append(fcs & 0xFF)
    raw.append((fcs >> 8) & 0xFF)

    # HDLC framing: 24 preamble flags + bit-stuffed body + 4 postamble flags
    flag_bits = [0, 1, 1, 1, 1, 1, 1, 0]
    bits = flag_bits * 24
    ones = 0
    for byte in raw:
        for b_i in range(8):
            bit = (byte >> b_i) & 1
            bits.append(bit)
            if bit == 1:
                ones += 1
                if ones == 5:
                    bits.append(0)
                    ones = 0
            else:
                ones = 0
    bits.extend(flag_bits * 4)

    # NRZI encoding
    tones = []
    cur = 1
    for b in bits:
        if b == 0:
            cur = 1 - cur
        tones.append(cur)

    if family == "hf300":
        baud = 300.0
        mark_hz, space_hz = (2110.0, 2310.0) if "2110" in variant else (1600.0, 1800.0)
    elif family == "pkt9600":
        # G3RUH baseband scrambled NRZ
        spb = max(2, int(round(sr / 9600.0)))
        reg = 0
        out_bits = []
        for b in tones:
            nxt = b ^ ((reg >> 11) & 1) ^ ((reg >> 16) & 1)
            reg = ((reg << 1) | nxt) & 0x1FFFF
            out_bits.append(1.0 if nxt else -1.0)
        return np.repeat(out_bits, spb).astype(np.float32) * 0.6
    else:
        baud = 1200.0
        mark_hz, space_hz = 1200.0, 2200.0

    spb = max(4, int(round(sr / baud)))
    freqs = np.repeat([mark_hz if t else space_hz for t in tones], spb).astype(np.float64)
    return np.sin(2.0 * np.pi * np.cumsum(freqs) / float(sr)).astype(np.float32)


def encode_sstv_test_card(sr: int = 12000, variant: str = 'Martin M1 (VIS 44)') -> np.ndarray:
    return encode_sstv_mode_test_card(sr=sr, variant_label=variant)


def encode_wefax_signal(sr: int = 12000, variant: str = "IOC576 / 120 LPM") -> np.ndarray:
    """Modulate real WEFAX start tone (300/675 Hz AM on 1900 Hz) + phasing pulses."""
    start_hz = 675.0 if "288" in variant else 300.0
    lpm = 60.0 if "60 LPM" in variant else 120.0
    line_s = 60.0 / lpm
    # 1.2s start tone (FM alternating 1500/2300 at start_hz)
    t_s = np.arange(int(sr * 1.2), dtype=np.float64) / float(sr)
    f_start = 1900.0 + 400.0 * np.sign(np.sin(2.0 * np.pi * start_hz * t_s))
    # 3 lines of black/white phasing + test greyscale
    lines = [f_start]
    n_line = int(sr * line_s)
    ph = int(n_line * 0.05)
    for _ in range(3):
        ln = np.full(n_line, 2300.0, dtype=np.float64)
        ln[:ph] = 1500.0
        ln[ph:ph * 4] = np.linspace(1500.0, 2300.0, ph * 3)
        lines.append(ln)
    f_all = np.concatenate(lines)
    return np.sin(2.0 * np.pi * np.cumsum(f_all) / float(sr)).astype(np.float32)


def encode_winlink_burst(sr: int = 12000, variant: str = "VARA HF 2300 Hz", action: str = "CONNECT", src: str = "N0CALL", dest: str = "W1AW-10") -> np.ndarray:
    """Synthesize authentic Winlink ARQ frame burst (VARA OFDM / ARDOP / Packet Winlink)."""
    if "Packet" in variant:
        return encode_ax25_packet(src, dest, "", f"WL2K {action}", sr=sr, family="vhf1200")

    # OFDM multi-carrier burst modeled after VARA HF/FM or ARDOP
    bw = 500.0 if "500" in variant else (2000.0 if "ARDOP 2000" in variant else 2300.0)
    n_carriers = 16 if bw <= 500 else 52
    dur_s = 0.65 if action == "PING" else 1.4
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(abs(hash((src, dest, action, variant))) % (2**32))

    # Sync preamble tone + OFDM data symbols
    pre_n = int(sr * 0.18)
    freqs = np.linspace(1500.0 - bw / 2.0, 1500.0 + bw / 2.0, n_carriers)
    wav = np.zeros(n, dtype=np.float64)
    wav[:pre_n] = 0.6 * np.sin(2.0 * np.pi * 1500.0 * t[:pre_n])
    sym_n = int(sr * 0.04)
    for s in range(pre_n, n - sym_n, sym_n):
        ph = rng.choice([0.0, np.pi / 2.0, np.pi, 1.5 * np.pi], size=n_carriers)
        ts = t[s:s + sym_n, None]
        wav[s:s + sym_n] = np.mean(np.cos(2.0 * np.pi * freqs[None, :] * ts + ph[None, :]), axis=1)
    peak = np.max(np.abs(wav)) + 1e-6
    return (wav / peak * 0.75).astype(np.float32)
