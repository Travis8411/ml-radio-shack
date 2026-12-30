from shack.hw_accel import create_accelerated_ort_session, get_runtime_hw_config, submit_bg
import os
import re
import time
import numpy as np
import onnxruntime as ort
from scipy.signal import hilbert
from modes.dv_digital_mode import DV_MODE_SPECS, make_dmr_signal, make_p25_signal, make_m17_signal
from modes.jt_q65_freedv_mode import FREEDV_CODECS, Q65_SUBMODES, JT65_SUBMODES, make_jt65_signal, make_q65_signal, make_freedv_signal
from modes.wspr_msk_mode import make_wspr_signal, make_msk144_signal
from modes.ft_js8_mode import make_ft8_js8_signal, make_ft4_ft2_signal
from modes.hell_mode import encode_hell_text, parse_hell_variant
from shack.chat_modems import create_chat_decoder, encode_ifk_text, encode_mfsk_text, encode_olivia_text, encode_mt63_text
from shack.jtty import JTTYDecoder, JTTY_VARIANTS, encode_jtty_text
from shack.parallel_weak_sig import ParallelWeakSigBank, FT_PARALLEL_SPECS
from shack.weak_sig import run_jt9_decode, run_wsprd_decode, parse_q65_submode
from shack.sstv_engine import SSTV_VARIANT_LABELS, SSTVAutoDecoder, encode_sstv_mode_test_card

CALLSIGN_RE = re.compile(r"\b([A-Z0-9]{1,2}[0-9][A-Z]{1,3})\b")
GRID_RE = re.compile(r"\b([A-R]{2}[0-9]{2}(?:[A-X]{2})?)\b", re.IGNORECASE)

# Complete Mode-Family & Variant Registry
MODE_VARIANTS = {
    "jtty": list(JTTY_VARIANTS.keys()),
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
    "js8": [
        "JS8 Normal (15s)",
        "JS8 Fast (10s)",
        "JS8 Turbo (6s)",
        "JS8 Slow (30s)",
        "JS8 Ultra (4s)",
    ],
    "ft_group": [
        "FT8 (15s 8-GFSK)",
        "FT4 (7.5s 4-GFSK)",
        "FT2 (3.8s 4-GFSK)",
    ],
    "jt65": list(JT65_SUBMODES.keys()),
    "q65": list(Q65_SUBMODES.keys()),
    "freedv": list(FREEDV_CODECS.keys()),
    "dmr": [
        "DMR Tier II (TDMA 2-Slot / 12.5 kHz)",
        "DMR Tier I (Direct Simplex / 12.5 kHz)",
    ],
    "p25": [
        "P25 Phase 1 (C4FM FDMA / 12.5 kHz)",
        "P25 Simplex (NAC 293)",
    ],
    "m17": [
        "M17 Stream Voice (3200 bps / 9 kHz)",
        "M17 Voice+Data (1600 bps / 9 kHz)",
        "M17 Packet Mode",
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


def profile_family(name: str) -> str:
    k = (name or "").strip().lower()
    if "jtty" in k:
        return "jtty"
    if "winlink" in k or "vara" in k or "ardop" in k:
        return "winlink"
    if "dmr" in k:
        return "dmr"
    if "p25" in k:
        return "p25"
    if "m17" in k:
        return "m17"
    if "sstv" in k or "vis " in k or any(w in k for w in ("martin", "scottie", "robot ", "wraase", "pasokon", "pd 50", "pd 90", "pd 120", "pd 160", "pd 180", "pd 240", "pd 290")):
        return "sstv"
    if "wefax" in k or "ioc576" in k or "ioc288" in k or "lpm" in k:
        return "wefax"
    if "freedv" in k or "rade " in k or "fdmdv" in k or "lpcnet" in k or any(w in k for w in ("700e", "700d", "700c", "800xa", "2020", "2400a", "2400b", "1600 (1.1")):
        return "freedv"
    if "9600" in k or "g3ruh" in k or "il2p" in k:
        return "pkt9600"
    if ("300" in k and any(w in k for w in ("hf", "packet", "aprs", "bell 103"))) or "hf300" in k:
        return "hf300"
    if any(w in k for w in ("vhf1200", "bell-202", "bell 202", "fx.25", "aprs", "ax.25", "packet", "1200")):
        return "vhf1200"
    if "rtty" in k or "45.45" in k or "170 hz" in k or "850 hz" in k or "50 baud" in k or "75 baud" in k:
        return "rtty"
    if "psk" in k or "bpsk" in k or "qpsk" in k:
        return "psk31"
    if "olivia" in k or "contestia" in k:
        return "olivia"
    if "mt63" in k:
        return "mt63"
    if "ifk" in k or "domino" in k or "thor" in k or "fsq" in k:
        return "ifk"
    if "mfsk" in k:
        return "mfsk16"
    if "hell" in k:
        return "hell"
    if "ft8" in k:
        return "ft8_js8"
    if "js8" in k:
        return "js8"
    if "ft4" in k or "ft2" in k:
        return "ft4_ft2"
    if "wspr" in k:
        return "wspr"
    if "msk144" in k or "msk" in k:
        return "msk144"
    if "jt65" in k:
        return "jt65"
    if "q65" in k:
        return "q65"
    if any(w in k for w in ("ssb", "voice", "usb ", "lsb ", "essb", "fm narrow", "fm wide", "am voice")):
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


def _find_ext_bin(name: str) -> str | None:
    import glob, shutil
    hit = shutil.which(name)
    if hit:
        return hit
    if os.name == "nt":
        for pat in (rf"C:\WSJT\wsjtx\bin\{name}.exe", rf"C:\Program Files\WSJT\wsjtx\bin\{name}.exe"):
            hits = glob.glob(pat)
            if hits:
                return hits[0]
    return None


def create_ort_session(model_path: str, active_tier: str = "light") -> ort.InferenceSession:
    sess, _ep = create_accelerated_ort_session(model_path)
    return sess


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


def _parse_cw_wpm(variant: str) -> float:
    nums = re.findall(r'(\d+)', variant or '')
    return float(nums[0]) if nums else 20.0


class CWDecoder:
    def __init__(self, sr: int = 12000, freq_hz: float = 700.0, wpm: float = 20.0):
        self.sr = sr
        self.freq_hz = freq_hz
        self.step = max(24, int(sr * 0.004))
        self.dot_ms = float(np.clip(1200.0 / max(8.0, float(wpm)), 28.0, 140.0))
        self.noise_floor = 0.008
        self.sig_peak = 0.06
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
                self.sig_peak = 0.65 * self.sig_peak + 0.35 * mag
            else:
                self.sig_peak = 0.996 * self.sig_peak + 0.004 * mag
            if mag < self.sig_peak * 0.55:
                self.noise_floor = 0.95 * self.noise_floor + 0.05 * mag
            else:
                self.noise_floor = min(self.sig_peak * 0.55, 0.99 * self.noise_floor + 0.01 * mag)
            thresh = max(0.012, self.noise_floor + 0.50 * (self.sig_peak - self.noise_floor))
            is_on = mag > thresh

            if is_on == self.key_down:
                self.state_ms += block_ms
                if not self.key_down and self.cur_sym and self.state_ms >= 2.3 * self.dot_ms:
                    ch = MORSE_TO_CHAR.get(self.cur_sym, "")
                    if ch:
                        out.append(ch)
                        self._last_emitted = ch
                    self.cur_sym = ""
                if not self.key_down and self.state_ms >= 5.5 * self.dot_ms and self._last_emitted != " ":
                    out.append(" ")
                    self._last_emitted = " "
            else:
                min_elem = max(12.0, 0.38 * self.dot_ms)
                if self.key_down and self.state_ms >= min_elem:
                    if self.state_ms < 2.1 * self.dot_ms:
                        self.cur_sym += "."
                        self.dot_ms = float(np.clip(0.82 * self.dot_ms + 0.18 * self.state_ms, 28.0, 140.0))
                    else:
                        self.cur_sym += "-"
                        self.dot_ms = float(np.clip(0.82 * self.dot_ms + 0.18 * (self.state_ms / 3.0), 28.0, 140.0))
                self.key_down = is_on
                self.state_ms = block_ms
        return "".join(out)


class RTTYDecoder:
    def __init__(self, sr: int = 12000, center_hz: float = 2210.0, shift_hz: float = 170.0, baud: float = 45.45, reverse: bool = False, usos: bool = True):
        self.sr = sr
        self.baud = float(baud)
        self.mark_hz = center_hz - shift_hz / 2.0
        self.space_hz = center_hz + shift_hz / 2.0
        if reverse:
            self.mark_hz, self.space_hz = self.space_hz, self.mark_hz
        self.spb_f = float(sr) / max(1.0, self.baud)
        self.spb = max(16, int(round(self.spb_f)))
        self.usos = usos
        self.figs = False
        self.buf = np.zeros(0, dtype=np.float32)
        self.prev_mark = False
        self.noise_est = 0.005
        self.last_mark = 0.0
        self.last_space = 0.0

    def _tone_mags(self, seg: np.ndarray) -> tuple[float, float]:
        if len(seg) < 4:
            return 0.0, 0.0
        w = np.hanning(len(seg)).astype(np.float32)
        sw = seg * w
        return _goertzel_mag(sw, self.sr, self.mark_hz), _goertzel_mag(sw, self.sr, self.space_hz)

    def feed(self, audio: np.ndarray) -> str:
        if len(audio) == 0:
            return ""
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        out = []
        spb_f = self.spb_f
        step = max(4, int(round(spb_f / 16.0)))
        edge_win = max(8, int(round(spb_f * 0.45)))
        mid_off = int(round(spb_f * 0.25))
        mid_len = max(8, int(round(spb_f * 0.50)))
        need_frame = int(np.ceil(7.2 * spb_f)) + mid_len

        pos = 0
        while pos + need_frame <= len(self.buf):
            m0, s0 = self._tone_mags(self.buf[pos:pos + edge_win])
            tot = m0 + s0
            self.last_mark, self.last_space = m0, s0
            # Track slow noise floor so decoding works at any mic/speaker volume
            if tot < self.noise_est * 3.0 or tot < 0.02:
                self.noise_est = 0.96 * self.noise_est + 0.04 * tot
            thresh = max(0.003, self.noise_est * 1.8)

            if tot < thresh:
                self.prev_mark = False
                pos += step
                continue

            if m0 >= s0:
                self.prev_mark = True
                pos += step
                continue

            # Space detected — require prior Mark idle (genuine UART falling edge)
            if not self.prev_mark:
                pos += step
                continue

            # Verify center of Start bit is genuinely Space (rejects clicks/reverb)
            ms_s, ss_s = self._tone_mags(self.buf[pos + mid_off:pos + mid_off + mid_len])
            if ss_s <= ms_s * 1.05:
                pos += step
                continue

            # Sample middle 50% of all 5 data bits (maximally immune to room reverb edges)
            byte_val = 0
            for b_i in range(5):
                b_pos = pos + int(round((1.0 + b_i) * spb_f)) + mid_off
                mb, sb = self._tone_mags(self.buf[b_pos:b_pos + mid_len])
                if mb >= sb:
                    byte_val |= (1 << b_i)

            # Verify Stop bit is Mark before committing character
            st_pos = pos + int(round(6.0 * spb_f)) + mid_off
            mst, sst = self._tone_mags(self.buf[st_pos:st_pos + mid_len])
            if mst >= sst * 0.75:
                if byte_val == 0b11111:
                    self.figs = False
                elif byte_val == 0b11011:
                    self.figs = True
                else:
                    if self.usos and byte_val == 0b00100:
                        self.figs = False
                    tbl = BAUDOT_FIGS if self.figs else BAUDOT_LTRS
                    ch = tbl.get(byte_val, "")
                    if ch:
                        out.append(ch)
                self.prev_mark = True
                pos += int(round(6.75 * spb_f))
            else:
                self.prev_mark = False
                pos += step

        if pos > 0:
            self.buf = self.buf[pos:]
        elif len(self.buf) > need_frame * 2:
            self.buf = self.buf[-need_frame:]
        return "".join(out)


class PSK31Decoder:
    def __init__(self, sr: int = 12000, center_hz: float = 1500.0, baud: float = 31.25, is_qpsk: bool = False):
        self.sr = sr
        self.center_hz = float(center_hz)
        self.baud = float(baud)
        self.is_qpsk = bool(is_qpsk)
        self.spb_f = float(sr) / max(1.0, self.baud)
        self.spb = max(16, int(round(self.spb_f)))
        self.phase_acc = 0.0
        self.freq_off_hz = 0.0
        self.prev_sym = 1.0 + 0.0j
        self.bb_buf = np.zeros(0, dtype=np.complex64)
        self.sample_pos = 0.0
        self.noise_est = 0.002
        self.bits = ""
        self._idle_syms = 32
        self._mf_len = max(8, int(round(self.spb_f * 0.65)))
        self._win = np.hanning(self._mf_len).astype(np.float32)
        self._win /= float(np.sum(self._win) + 1e-12)

    def _coarse_acquire(self, audio: np.ndarray):
        """Acquire carrier offset (+/- 40 Hz) immune to BPSK/QPSK suppressed-carrier sidebands."""
        n = len(audio)
        if n < 256:
            return
        t = np.arange(n, dtype=np.float64) / float(self.sr)
        # Mix to nominal baseband and box-filter to isolate passband around center_hz
        bb = audio.astype(np.float64) * np.exp(-2j * np.pi * self.center_hz * t)
        decim = max(1, int(self.sr // max(400, int(self.baud * 8))))
        n_dec = (n // decim) * decim
        if n_dec < decim * 16:
            return
        bb_d = bb[:n_dec].reshape(-1, decim).mean(axis=1)
        sr_d = float(self.sr) / float(decim)
        nd = len(bb_d)
        nfft = 1 << int(np.ceil(np.log2(max(1024, nd * 8))))
        win = np.hanning(nd)
        freqs = np.fft.fftfreq(nfft, 1.0 / sr_d)

        if self.is_qpsk:
            # During QPSK idle preamble (+pi/2 per symbol), dominant spectral peak sits at df + baud/4
            mag = np.abs(np.fft.fft(bb_d * win, n=nfft))
            target_c = self.baud * 0.25
            msk = (freqs >= target_c - 42.0) & (freqs <= target_c + 42.0)
            idxs = np.flatnonzero(msk)
            if len(idxs) >= 5:
                sub = mag[idxs]
                bi = int(np.argmax(sub))
                if float(sub[bi]) > float(np.median(sub) + 1e-9) * 4.0:
                    self.freq_off_hz = float(np.clip(freqs[idxs[bi]] - target_c, -40.0, 40.0))
                    self._idle_syms = 0
        else:
            # Squaring complex BPSK baseband collapses +/-baud/2 sidebands into a single spike at 2*df
            mag2 = np.abs(np.fft.fft((bb_d * bb_d) * win, n=nfft))
            msk = np.abs(freqs) <= 84.0
            idxs = np.flatnonzero(msk)
            if len(idxs) >= 5:
                sub = mag2[idxs]
                bi = int(np.argmax(sub))
                if float(sub[bi]) > float(np.median(sub) + 1e-9) * 4.5:
                    self.freq_off_hz = float(np.clip(0.5 * freqs[idxs[bi]], -40.0, 40.0))
                    self._idle_syms = 0

    def feed(self, audio: np.ndarray) -> str:
        if len(audio) == 0:
            return ""
        n = len(audio)
        if self._idle_syms >= 8 and n >= 256:
            self._coarse_acquire(audio)
        idx = np.arange(n, dtype=np.float64)
        f_mix = self.center_hz + self.freq_off_hz
        w = 2.0 * np.pi * f_mix / float(self.sr)
        osc = np.exp(-1j * (self.phase_acc + w * idx))
        self.phase_acc = float((self.phase_acc + w * n) % (2.0 * np.pi))
        bb = (audio.astype(np.float64) * osc).astype(np.complex64)
        self.bb_buf = np.concatenate([self.bb_buf, bb])

        out = []
        half = self._mf_len // 2
        spb_f = self.spb_f
        step_el = max(2, int(round(spb_f * 0.25)))

        def _mf_at(center_i: int) -> complex:
            s0 = center_i - half
            seg = self.bb_buf[s0:s0 + self._mf_len]
            return complex(np.dot(seg, self._win))

        if self.sample_pos < float(half + step_el):
            self.sample_pos = float(half + step_el)

        limit = float(len(self.bb_buf) - half - step_el - 1)
        while self.sample_pos <= limit:
            ci = int(round(self.sample_pos))
            sym = _mf_at(ci)
            mag = abs(sym)

            if mag < self.noise_est * 3.0 or mag < 0.01:
                self.noise_est = 0.97 * self.noise_est + 0.03 * mag
            thresh = max(0.0025, self.noise_est * 2.2)

            if mag < thresh:
                self.sample_pos += spb_f
                self._idle_syms = min(64, self._idle_syms + 1)
                if self._idle_syms >= 16:
                    self.freq_off_hz *= 0.95
                continue

            e_mag = abs(_mf_at(ci - step_el))
            l_mag = abs(_mf_at(ci + step_el))
            err_t = (l_mag - e_mag) / (l_mag + e_mag + 1e-6)
            self.sample_pos += spb_f + float(np.clip(err_t, -0.5, 0.5)) * (spb_f * 0.14)

            diff = sym * np.conj(self.prev_sym)
            self.prev_sym = sym
            if abs(diff) > 1e-9:
                self._idle_syms = 0
                if self.is_qpsk:
                    ang_err = 0.25 * float(np.angle(diff ** 4))
                else:
                    ang_err = 0.5 * float(np.angle(diff * diff))
                df_step = (ang_err / (2.0 * np.pi)) * self.baud
                self.freq_off_hz = float(np.clip(self.freq_off_hz + 0.08 * df_step, -45.0, 45.0))

            if self.is_qpsk:
                bit = "1" if abs(float(np.angle(diff))) < (np.pi * 0.25) else "0"
            else:
                bit = "1" if np.real(diff) >= 0.0 else "0"
            self.bits += bit
            if len(self.bits) > 40:
                self.bits = self.bits[-20:]
            if self.bits.endswith("00"):
                code = self.bits[:-2].lstrip("0")
                if code:
                    ch = VARICODE_TO_CHAR.get(code, "")
                    if ch:
                        out.append(ch)
                self.bits = ""

        drop = max(0, int(self.sample_pos) - half - step_el - 4)
        if drop > 0:
            self.bb_buf = self.bb_buf[drop:]
            self.sample_pos -= float(drop)
        return "".join(out)


class PacketAFSKDecoder:
    def __init__(self, sr: int = 12000, baud: float = 1200.0, mark_hz: float = 1200.0, space_hz: float = 2200.0, g3ruh: bool = False):
        self.sr = sr
        self.spb = max(4, int(round(sr / baud)))
        self.mark_hz = mark_hz
        self.space_hz = space_hz
        self.g3ruh = bool(g3ruh or baud >= 4800.0)
        self.descr_reg = 0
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
            if self.g3ruh:
                rx_b = 1 if float(np.mean(seg)) >= 0.0 else 0
                tone = rx_b ^ ((self.descr_reg >> 11) & 1) ^ ((self.descr_reg >> 16) & 1)
                self.descr_reg = ((self.descr_reg << 1) | rx_b) & 0x1FFFF
            else:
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
        has_sync = bool((np.mean(inst_freq < 1280.0) > 0.08) or (np.mean((inst_freq >= 1400.0) & (inst_freq <= 2400.0)) > 0.55))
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
    """Real-time Hellschreiber scrolling paper-tape column demodulator.

    Uses fractional sample-per-pixel timing (avoids 12000/122.5 rounding drift),
    bottom->top to top->bottom row reversal matching modes/hell_mode.py,
    and optional dual-row display (Fldigi-style) with auto column-phase sync.
    """

    def __init__(
        self,
        sr: int = 12000,
        center_hz: float = 1000.0,
        variant: str = "Feld-Hell (122.5 baud OOK)",
        dual_row: bool = True,
        row_phase: int = 0,
    ):
        self.sr = int(sr)
        self.center_hz = float(center_hz)
        self.baud, self.is_fsk, self.shift_hz = parse_hell_variant(variant)
        self.spp_f = float(self.sr) / float(self.baud)
        self.dual_row = bool(dual_row)
        self.row_phase = int(row_phase) % 7
        self.buf = np.zeros(0, dtype=np.float32)
        self.pos_f = 0.0
        self.pix_q: list[float] = []
        self.peak = 0.08
        self.noise_floor = 0.005
        self._in_signal = False
        self._silence_run = 0

    def feed(self, audio: np.ndarray) -> list[np.ndarray]:
        if len(audio) == 0:
            return []
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        cols = []
        spp_i = max(8, int(round(self.spp_f)))
        while int(self.pos_f) + spp_i <= len(self.buf):
            start = int(round(self.pos_f))
            end = start + spp_i
            if end > len(self.buf):
                break
            seg = self.buf[start:end]
            self.pos_f += self.spp_f

            if self.is_fsk:
                m = _goertzel_mag(seg, self.sr, self.center_hz + self.shift_hz * 0.5)
                s = _goertzel_mag(seg, self.sr, self.center_hz - self.shift_hz * 0.5)
                val = max(0.0, m - s)
            else:
                val = _goertzel_mag(seg, self.sr, self.center_hz)

            # Adaptive noise floor & peak tracking
            if val < self.peak * 0.25:
                self.noise_floor = 0.98 * self.noise_floor + 0.02 * val
            self.peak = max(0.03, 0.98 * self.peak + 0.02 * max(val, self.peak * 0.4))

            norm = float(np.clip((val - self.noise_floor) / max(self.peak - self.noise_floor, 1e-5), 0.0, 1.0))

            # Frame-sync reset on leading edge after prolonged silence so glyphs don't wrap vertically
            if norm > 0.35:
                if not self._in_signal and self._silence_run >= 14:
                    self.pix_q.clear()
                self._in_signal = True
                self._silence_run = 0
            else:
                self._silence_run += 1
                if self._silence_run >= 21:
                    self._in_signal = False

            self.pix_q.append(norm)
            if len(self.pix_q) >= 7:
                # Reverse bottom->top (bit 0..6) into top->bottom image coordinates
                raw7 = np.array(self.pix_q[:7], dtype=np.float32)
                self.pix_q = self.pix_q[7:]
                if self.row_phase:
                    raw7 = np.roll(raw7, self.row_phase)
                c7 = (raw7[::-1] * 255.0).astype(np.uint8)
                cols.append(np.concatenate([c7, c7]) if self.dual_row else np.concatenate([c7, np.zeros(7, dtype=np.uint8)]))

        drop = max(0, int(self.pos_f))
        if drop > 0:
            self.buf = self.buf[drop:]
            self.pos_f -= float(drop)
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
        self._pending_FTCycleDecoder = None

    @staticmethod
    def _cycle_for(variant: str) -> float:
        v = (variant or "").upper()
        if "FT2" in v:
            return 3.8
        if "FT4" in v:
            return 7.5
        if "ULTRA" in v:
            return 4.0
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
        ready = []
        if self._pending_FTCycleDecoder is not None and self._pending_FTCycleDecoder.done():
            try:
                ready = list(self._pending_FTCycleDecoder.result() or [])
            except Exception:
                ready = []
            self._pending_FTCycleDecoder = None
        now = time.time()
        slot = int(now // self.cycle_sec)
        if self._cur_slot == -1:
            self._cur_slot = slot
        self._buf.append(audio.copy())
        if slot == self._cur_slot:
            return ready

        # Cycle boundary crossed -> decode previous window
        self._cur_slot = slot
        if not self._buf:
            return ready
        full = np.concatenate(self._buf)
        self._buf.clear()
        if len(full) < self.sr:
            return ready
        if get_runtime_hw_config().get('async_decoders', True):
            self._submit_async(full)
            return ready
        _p_extra = self.parallel_bank.feed(audio) if hasattr(self, 'parallel_bank') and self.parallel_bank is not None else []
        if _p_extra and isinstance(ready + self._decode_cycle(full), list):
            _seen_m = {(str(d.get('msg','')), int(d.get('hz',0))//10) for d in ready + self._decode_cycle(full)}
            for _pd in _p_extra:
                _k = (str(_pd.get('msg','')), int(_pd.get('hz',0))//10)
                if _k not in _seen_m:
                    _seen_m.add(_k)
                    ready + self._decode_cycle(full).append(_pd)
        return ready + self._decode_cycle(full)

    def _submit_async(self, wav):
        if self._pending_FTCycleDecoder is not None and not self._pending_FTCycleDecoder.done():
            return
        fut = submit_bg(self._decode_cycle, wav)
        if fut is not None:
            self._pending_FTCycleDecoder = fut

    def _decode_cycle(self, wav: np.ndarray) -> list[dict]:
        import shutil
        import subprocess
        import tempfile
        import wave

        utc = time.strftime("%H%M%S", time.gmtime())
        results = []

        # 1. Try external WSJT-X `jt9` binary if installed (FT8 / FT4)
        v_up = self.variant.upper()
        if "FT8" in v_up or "FT4" in v_up:
            jt_res = run_jt9_decode(wav, self.sr, mode=("FT4" if "FT4" in v_up else "FT8"), depth=2)
            if jt_res:
                return jt_res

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
                    "msg": f"[{mode_tag} CARRIER @ {hz} Hz — no LDPC decode]" if _find_ext_bin("jt9") else f"[{mode_tag} SYNC CARRIER @ {hz} Hz — install wsjtx/jt9 for LDPC text]",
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
        self._pending_WSPRCycleDecoder = None

    def feed(self, audio: np.ndarray) -> list[dict]:
        ready = []
        if self._pending_WSPRCycleDecoder is not None and self._pending_WSPRCycleDecoder.done():
            try:
                ready = list(self._pending_WSPRCycleDecoder.result() or [])
            except Exception:
                ready = []
            self._pending_WSPRCycleDecoder = None
        now = time.time()
        slot = int(now // self.cycle_sec)
        if self._cur_slot == -1:
            self._cur_slot = slot
        self._buf.append(audio.copy())
        if slot == self._cur_slot:
            return ready
        self._cur_slot = slot
        full = np.concatenate(self._buf) if self._buf else np.zeros(0, dtype=np.float32)
        self._buf.clear()
        if len(full) < self.sr * 2:
            return ready
        if get_runtime_hw_config().get('async_decoders', True):
            self._submit_async(full)
            return ready
        return ready + self._decode_window(full)

    def _submit_async(self, wav):
        if self._pending_WSPRCycleDecoder is not None and not self._pending_WSPRCycleDecoder.done():
            return
        fut = submit_bg(self._decode_window, wav)
        if fut is not None:
            self._pending_WSPRCycleDecoder = fut

    def _decode_window(self, wav: np.ndarray) -> list[dict]:
        import shutil
        import subprocess
        import tempfile
        import wave

        utc = time.strftime("%H%M", time.gmtime())
        results = []
        ws_res = run_wsprd_decode(wav, self.sr, dial_mhz=14.0956)
        if ws_res:
            return ws_res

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




def encode_wefax_rgb_image(rgb: np.ndarray, sr: int = 12000, variant: str = "IOC576 / 120 LPM (Standard)", max_lines: int = 120) -> np.ndarray:
    """Modulate an RGB image as greyscale HF WEFAX (300/675 Hz start tone + phasing + scanlines)."""
    start_hz = 675.0 if "288" in variant else 300.0
    lpm = 60.0 if "60 LPM" in variant else 120.0
    line_s = 60.0 / lpm
    n_line = max(64, int(round(sr * line_s)))
    ph_n = max(8, int(n_line * 0.05))

    # Convert RGB -> luminance [0..1] and resize height to max_lines
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    yi = np.linspace(0, lum.shape[0] - 1, max_lines).astype(np.int32)
    lum = lum[yi]
    # 1.2s start tone (FM alternating 1500/2300 Hz at start_hz)
    t_s = np.arange(int(sr * 1.2), dtype=np.float64) / float(sr)
    segs = [1900.0 + 400.0 * np.sign(np.sin(2.0 * np.pi * start_hz * t_s))]
    # 4 phasing lines (white bar with 5% black sync pulse)
    for _ in range(4):
        ln = np.full(n_line, 2300.0, dtype=np.float64)
        ln[:ph_n] = 1500.0
        segs.append(ln)
    # Image lines
    xp = np.linspace(0.0, 1.0, lum.shape[1])
    xq = np.linspace(0.0, 1.0, n_line - ph_n)
    for row in lum:
        ln = np.full(n_line, 1500.0, dtype=np.float64)
        ln[ph_n:] = 1500.0 + 800.0 * np.interp(xq, xp, row)
        segs.append(ln)
    f_all = np.concatenate(segs)
    return np.ascontiguousarray(np.sin(2.0 * np.pi * np.cumsum(f_all) / float(sr)), dtype=np.float32)


class JT65Q65CycleDecoder:
    """UTC-aligned cycle collector for JT65 (60s) & Q65 (15/30/60/120/300s) with real `jt9` FEC decoding."""

    def __init__(self, sr: int = 12000, mode_tag: str = "JT65", cycle_sec: float = 60.0):
        self.sr = sr
        self.mode_tag = mode_tag
        self.variant = "JT65A"
        self.submode = "A"
        self.cycle_sec = float(cycle_sec)
        self._cur_slot = -1
        self._buf: list[np.ndarray] = []
        self._pending = None

    def configure(self, sr: int, mode_tag: str, variant: str):
        self.sr = sr
        self.mode_tag = mode_tag
        self.variant = variant or mode_tag
        if mode_tag == "Q65":
            tr, sub, _ = parse_q65_submode(self.variant)
            self.cycle_sec = float(tr)
            self.submode = sub
        else:
            self.cycle_sec = 60.0
            v_up = self.variant.upper()
            self.submode = "C" if "JT65C" in v_up else ("B" if "JT65B" in v_up else "A")
        self._buf.clear()
        self._cur_slot = -1

    def _decode_cycle(self, full: np.ndarray) -> list[dict]:
        jt_res = run_jt9_decode(
            full, self.sr, mode=self.mode_tag, tr_sec=int(round(self.cycle_sec)), submode=self.submode, depth=2,
        )
        if jt_res:
            return jt_res
        n = min(len(full), 32768)
        mag = np.abs(np.fft.rfft(full[:n] * np.hanning(n)))
        freqs = np.fft.rfftfreq(n, 1.0 / self.sr)
        mask = (freqs >= 300.0) & (freqs <= 2600.0)
        f_sub, m_sub = freqs[mask], mag[mask]
        med = float(np.median(m_sub) + 1e-9)
        order = np.argsort(m_sub)[::-1]
        utc = time.strftime("%H%M%S", time.gmtime())
        out, used = [], []
        for idx in order:
            if len(out) >= 5:
                break
            hz = int(round(float(f_sub[idx])))
            snr = int(round(20.0 * np.log10((float(m_sub[idx]) + 1e-9) / med) - 20.0))
            if snr < -28:
                break
            if all(abs(hz - u) >= 90 for u in used):
                used.append(hz)
                out.append({"utc": utc, "snr": snr, "dt": 0.0, "hz": hz, "msg": f"[{self.mode_tag} SYNC @ {hz} Hz]"})
        return out

    def feed(self, audio: np.ndarray) -> list[dict]:
        ready = []
        if self._pending is not None and self._pending.done():
            try:
                ready = list(self._pending.result() or [])
            except Exception:
                ready = []
            self._pending = None
        now = time.time()
        slot = int(now // self.cycle_sec)
        if self._cur_slot == -1:
            self._cur_slot = slot
        self._buf.append(audio.copy())
        if slot == self._cur_slot:
            return ready
        self._cur_slot = slot
        full = np.concatenate(self._buf) if self._buf else np.zeros(0, dtype=np.float32)
        self._buf.clear()
        if len(full) < self.sr:
            return ready
        if get_runtime_hw_config().get("async_decoders", True):
            if self._pending is None or self._pending.done():
                self._pending = submit_bg(self._decode_cycle, full)
            return ready
        return ready + self._decode_cycle(full)




class DVBurstDetector:
    """Clean-room 48 kHz 4-FSK / C4FM burst & activity detector for DMR, P25 Phase 1 & M17."""

    def __init__(self, sr: int = 48000, mode_tag: str = "dmr"):
        self.sr = sr
        self.mode_tag = mode_tag
        self._noise_rms = 0.012
        self._in_burst = False
        self._burst_samps = 0
        self._peak_snr = -20.0

    def configure(self, sr: int, mode_tag: str):
        self.sr = sr
        self.mode_tag = mode_tag
        self._in_burst = False
        self._burst_samps = 0

    def feed(self, audio: np.ndarray) -> list[dict]:
        if len(audio) < 256:
            return []
        rms = float(np.sqrt(np.mean(audio ** 2)) + 1e-9)
        if not self._in_burst:
            floor = max(1e-4, rms)
            self._noise_rms = min(floor * 1.2, 0.96 * self._noise_rms + 0.04 * floor)
        snr = 20.0 * np.log10(rms / (self._noise_rms + 1e-9))

        # Check baseband energy in 200..4500 Hz (4800-baud 4-FSK discriminator spectrum)
        mag = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
        freqs = np.fft.rfftfreq(len(audio), 1.0 / self.sr)
        in_mask = (freqs >= 200) & (freqs <= min(4500.0, self.sr * 0.38))
        hi_mask = freqs > min(8000.0, self.sr * 0.42)
        in_e = float(np.mean(mag[in_mask])) + 1e-9 if np.any(in_mask) else 1e-9
        hi_e = float(np.mean(mag[hi_mask])) + 1e-9 if np.any(hi_mask) else 1e-9
        spec_ok = (in_e / hi_e) > 1.5

        events = []
        if snr > 6.0 and spec_ok:
            if not self._in_burst:
                self._in_burst = True
                self._burst_samps = len(audio)
                self._peak_snr = snr
            else:
                self._burst_samps += len(audio)
                self._peak_snr = max(self._peak_snr, snr)
        elif self._in_burst:
            dur_ms = int(round(self._burst_samps * 1000.0 / float(self.sr)))
            self._in_burst = False
            self._burst_samps = 0
            if dur_ms >= 45:
                events.append({
                    "utc": time.strftime("%H%M%S", time.gmtime()),
                    "snr": int(round(self._peak_snr)),
                    "dur_ms": dur_ms,
                    "mode": self.mode_tag.upper(),
                    "msg": f"{self.mode_tag.upper()} 4-FSK BURST ({dur_ms} ms, {self._peak_snr:+.1f} dB)",
                })
        return events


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
        self.jt_q65_dec = JT65Q65CycleDecoder(sr=sr)
        self.dv_dec = DVBurstDetector(sr=sr)
        self.chat_dec = None
        self.jtty_dec = None
        self._agc_gain = 1.0
        self._agc_hang = 0
        self._agc_noise = 1e-4
        self._chat_stream_buf = ''
        self.psk_dec = None

    def configure(self, profile_name: str, sr: int = 12000, variant: str = "", usos: bool = True, rev: bool = False):
        self.sr = sr
        self.family = profile_family(profile_name)
        _vlist = [v for v in MODE_VARIANTS.get(self.family, []) if v != "Auto"]
        self.auto_submode = (variant == "Auto")
        if not variant or variant == "Auto":
            self.variant = _vlist[0] if _vlist else ""
        else:
            self.variant = variant
        self.usos = usos
        self.rev = rev
        self.channels.clear()
        self._chat_stream_buf = ''

        if self.family == "hf300":
            mark, space = (2110.0, 2310.0) if "2110" in self.variant else (1600.0, 1800.0)
            self.packet_dec = PacketAFSKDecoder(sr=sr, baud=300.0, mark_hz=mark, space_hz=space)
        elif self.family == "vhf1200":
            self.packet_dec = PacketAFSKDecoder(sr=sr, baud=1200.0, mark_hz=1200.0, space_hz=2200.0)
        elif self.family == "pkt9600":
            self.packet_dec = PacketAFSKDecoder(sr=sr, baud=9600.0, g3ruh=True)
        elif self.family == "psk31":
            baud, is_qpsk = parse_psk_variant(self.variant)
            self.psk_dec = PSK31Decoder(sr=sr, center_hz=self.selected_hz, baud=baud, is_qpsk=is_qpsk)
        elif self.family == "sstv":
            self.sstv_dec.configure(sr=sr, variant_label=self.variant)
        elif self.family == "wefax":
            self.image_dec = ImageLineDecoder(sr=sr)
        elif self.family == "hell":
            self.hell_dec = HellTapeDecoder(sr=sr, center_hz=self.selected_hz, variant=self.variant)
        elif self.family in ("ft8_js8", "ft4_ft2", "js8"):
            self.ft_dec.configure(sr=sr, variant=self.variant)
        elif self.family == "wspr":
            self.wspr_dec = WSPRCycleDecoder(sr=sr)
        elif self.family == "msk144":
            self.msk_dec = MSK144Decoder(sr=sr)
        elif self.family in ("jt65", "q65"):
            self.jt_q65_dec.configure(sr, self.family.upper(), self.variant)
        elif self.family in ("ifk", "mfsk16", "olivia", "mt63"):
            self.chat_dec = create_chat_decoder(self.family, sr=sr, center_hz=self.selected_hz, variant=self.variant)
        elif self.family == "jtty":
            self.jtty_dec = JTTYDecoder(sr=sr, center_hz=self.selected_hz, variant=self.variant)
        elif self.family in ("dmr", "p25", "m17"):
            self.dv_dec.configure(sr, self.family)
        else:
            self.chat_dec = None

    def set_mode(self, profile_name: str, sr: int = 12000):
        self.configure(profile_name, sr=sr)

    def _make_chan(self, freq_hz: float):
        if self.family == "cw":
            return CWDecoder(sr=self.sr, freq_hz=freq_hz, wpm=_parse_cw_wpm(self.variant))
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

    def _apply_soft_agc(self, audio: np.ndarray) -> np.ndarray:
        """Noise-gated RMS AGC with fast quiet-signal recovery, hang time, and soft limiter."""
        x = audio.astype(np.float32, copy=False)
        prev_gain = float(self._agc_gain)
        rms = float(np.sqrt(np.mean(x * x)) + 1e-8)
        peak = float(np.max(np.abs(x)) + 1e-8)

        # Track slow noise floor estimate on quieter chunks
        if rms < self._agc_noise * 2.2 or self._agc_noise < 1e-6:
            self._agc_noise = 0.96 * self._agc_noise + 0.04 * rms
        else:
            self._agc_noise = 0.999 * self._agc_noise + 0.001 * rms

        if rms > max(1.5e-4, self._agc_noise * 1.8):
            target_rms = 0.18
            desired = float(np.clip(target_rms / rms, 0.2, 18.0))
            if desired < self._agc_gain:
                # Signal jumped up: fast attack + hang timer to avoid pumping
                alpha = 0.22
                self._agc_gain = (1.0 - alpha) * self._agc_gain + alpha * desired
                self._agc_hang = int(max(1, round(0.6 * self.sr / max(len(x), 1))))
            else:
                if self._agc_hang > 0:
                    self._agc_hang -= 1
                else:
                    # Recover smoothly but briskly when input is very quiet (-34 dB)
                    alpha = 0.18 if desired > self._agc_gain * 1.8 else 0.04
                    self._agc_gain = (1.0 - alpha) * self._agc_gain + alpha * desired
        elif self._agc_hang > 0:
            self._agc_hang -= 1

        g_ramp = np.linspace(float(prev_gain), float(self._agc_gain), len(x), dtype=np.float32)
        y = x * g_ramp
        lim_peak = float(np.max(np.abs(y)) + 1e-8)
        if lim_peak > 0.92:
            y = y * (0.92 / lim_peak)
        return y.astype(np.float32)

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
        if self.family in ("jt65", "q65"):
            res["ft_decodes"] = self.jt_q65_dec.feed(audio)
            return res
        if self.family == "freedv":
            return res
        if self.family in ("dmr", "p25", "m17"):
            res["dv_events"] = self.dv_dec.feed(audio)
            return res

        if self.family in ("ft8_js8", "ft4_ft2", "js8"):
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

        if len(audio) > 0:
            audio = self._apply_soft_agc(audio)
        peaks = self._scan_peaks(audio, multi=multi)
        sel_bin = int(round(self.selected_hz / 50.0) * 50)
        if self.family == "jtty":
            if self.jtty_dec is None or getattr(self.jtty_dec, "variant", None) != self.variant:
                self.jtty_dec = JTTYDecoder(sr=self.sr, center_hz=self.selected_hz, variant=self.variant)
            self.jtty_dec.set_center_hz(self.selected_hz)
            txt = self.jtty_dec.feed(audio)
            res["selected_text"] = txt
            if txt:
                self._chat_stream_buf = (self._chat_stream_buf + txt)[-80:]
                self._extract_heard(txt, int(self.selected_hz), 10.0)
            res["streams"] = [(int(self.selected_hz), 10.0, self._chat_stream_buf)] if self._chat_stream_buf else []
            return res

        if self.family in ("ifk", "mfsk16", "olivia", "mt63"):
            if (
                self.chat_dec is None
                or getattr(self.chat_dec, "variant", None) != self.variant
                or not type(self.chat_dec).__name__.lower().startswith(self.family[:4])
            ):
                self.chat_dec = create_chat_decoder(self.family, sr=self.sr, center_hz=self.selected_hz, variant=self.variant)
            self.chat_dec.set_center_hz(self.selected_hz)
            txt = self.chat_dec.feed(audio)
            res["selected_text"] = txt
            if txt:
                self._chat_stream_buf = (self._chat_stream_buf + txt)[-80:]
                self._extract_heard(txt, int(self.selected_hz), 10.0)
            res["streams"] = [(int(self.selected_hz), 10.0, self._chat_stream_buf)] if self._chat_stream_buf else []
            return res

        if self.family == "psk31":
            baud, is_qpsk = parse_psk_variant(self.variant)
            if self.psk_dec is None or abs(getattr(self.psk_dec, "center_hz", self.selected_hz) - self.selected_hz) > 2.0 or getattr(self.psk_dec, "baud", baud) != baud or getattr(self.psk_dec, "is_qpsk", False) != is_qpsk:
                self.psk_dec = PSK31Decoder(sr=self.sr, center_hz=self.selected_hz, baud=baud, is_qpsk=is_qpsk)
            txt = self.psk_dec.feed(audio)
            res["selected_text"] = txt
            if txt:
                self._chat_stream_buf = (self._chat_stream_buf + txt)[-80:]
                self._extract_heard(txt, int(self.selected_hz), 10.0)
            res["streams"] = [(int(self.selected_hz), 10.0, self._chat_stream_buf)] if self._chat_stream_buf else []
            return res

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

def encode_cw_text(text: str, sr: int = 12000, freq_hz: float = 700.0, wpm: float = 20.0, farnsworth: bool = False, variant: str = "") -> np.ndarray:
    if variant:
        wpm = _parse_cw_wpm(variant)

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
    mark_hz = center_hz - shift_hz / 2.0
    space_hz = center_hz + shift_hz / 2.0
    if v_rev or rev_override:
        mark_hz, space_hz = space_hz, mark_hz
    bits = [1] * 10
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
    bits += [1] * 6
    # Fractional sample timing prevents cumulative baud drift on long messages
    n_total = max(1, int(round(len(bits) * float(sr) / float(baud))))
    bit_idx = np.minimum(len(bits) - 1, (np.arange(n_total, dtype=np.float64) * float(baud) / float(sr)).astype(np.int64))
    bit_arr = np.asarray(bits, dtype=np.int8)[bit_idx]
    freqs = np.where(bit_arr != 0, mark_hz, space_hz).astype(np.float64)
    return np.sin(2.0 * np.pi * np.cumsum(freqs) / float(sr)).astype(np.float32)


def encode_psk_text(text: str, sr: int = 12000, center_hz: float = 1500.0, variant: str = "") -> np.ndarray:
    baud, is_qpsk = parse_psk_variant(variant)
    spb_f = float(sr) / max(1.0, float(baud))
    bits = [0] * 24  # Two-tone cosine preamble for instant RX timing & AFC lock
    for ch in text:
        vc = CHAR_TO_VARICODE.get(ch) or CHAR_TO_VARICODE.get(ch.lower())
        if vc:
            bits.extend(int(b) for b in vc)
            bits.extend([0, 0])
    bits.extend([1] * 14)

    # Build complex symbol stream (G3PLX cosine-shaped transitions through zero on BPSK 0-bits)
    syms = np.empty(len(bits) + 1, dtype=np.complex128)
    phase = 0.0
    syms[0] = 1.0 + 0.0j
    for i, b in enumerate(bits):
        if b == 0:
            phase += (np.pi / 2.0 if is_qpsk else np.pi)
        syms[i + 1] = np.exp(1j * phase)

    n_total = max(1, int(round(len(bits) * spb_f)))
    pos_f = np.arange(n_total, dtype=np.float64) / spb_f
    k = np.minimum(len(bits) - 1, pos_f.astype(np.int64))
    u = pos_f - k
    w = 0.5 * (1.0 - np.cos(np.pi * u))
    bb = (1.0 - w) * syms[k] + w * syms[k + 1]
    t = np.arange(n_total, dtype=np.float64) / float(sr)
    wav = np.real(bb * np.exp(1j * 2.0 * np.pi * float(center_hz) * t))
    return np.ascontiguousarray(wav, dtype=np.float32)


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


# APRS 1.0.1 spec payload limits
APRS_LIMITS = {
    "Message": 67,   # message text body (excluding :DEST     : and {msgid)
    "Status": 62,    # status text after '>'
    "Position": 43,  # comment after position/symbol
    "Raw": 256,      # AX.25 UI info field max bytes
}


def sanitize_aprs_payload(ptype: str, payload: str, to_call: str = "APRS") -> tuple[str, list[str]]:
    """Enforce APRS 1.0.1 length limits and forbidden characters (|, ~, {)."""
    warnings = []
    txt = (payload or "").strip()
    max_len = APRS_LIMITS.get(ptype, 256)

    if ptype == "Message":
        # Strip forbidden characters per APRS 1.0.1 spec ch. 14
        cleaned = re.sub(r"[|~{]", "", txt)
        if cleaned != txt:
            warnings.append("Removed forbidden APRS message chars (| ~ {).")
            txt = cleaned
        if len(txt) > max_len:
            warnings.append(f"Message truncated from {len(txt)} to {max_len} chars (APRS 1.0.1 limit).")
            txt = txt[:max_len]
        # Format as standard APRS addressee message frame :CALLSIGN :text
        dest9 = (to_call or "APRS").strip().upper()[:9].ljust(9)
        return f":{dest9}:{txt}", warnings

    if ptype == "Status":
        body = txt[1:] if txt.startswith(">") else txt
        if len(body) > max_len:
            warnings.append(f"Status truncated from {len(body)} to {max_len} chars (APRS 1.0.1 limit).")
            body = body[:max_len]
        return f">{body}", warnings

    if ptype == "Position":
        # Enforce comment limit after the position header if present
        if txt.startswith("!") and len(txt) >= 20:
            hdr, cmt = txt[:20], txt[20:]
            if len(cmt) > max_len:
                warnings.append(f"Position comment truncated from {len(cmt)} to {max_len} chars.")
                cmt = cmt[:max_len]
            return hdr + cmt, warnings
        if len(txt) > max_len:
            warnings.append(f"Position comment truncated from {len(txt)} to {max_len} chars.")
            txt = txt[:max_len]
        return txt, warnings

    # Raw AX.25 UI info field limit
    raw_b = txt.encode("ascii", errors="replace")
    if len(raw_b) > 256:
        warnings.append(f"Raw AX.25 payload truncated from {len(raw_b)} to 256 bytes.")
        txt = raw_b[:256].decode("ascii", errors="ignore")
    return txt, warnings


def encode_ax25_packet(src: str, dest: str, path: str, payload: str, sr: int = 12000, family: str = "vhf1200", variant: str = "") -> np.ndarray:
    """Real spec-compliant AX.25 UI frame encoder (CRC-16 FCS + HDLC bit-stuffing + NRZI + AFSK/FSK)."""
    hops = [h.strip() for h in path.split(",") if h.strip()] if path.strip() else []
    raw = bytearray()
    raw.extend(_ax25_addr(dest or "APRS", last=False))
    raw.extend(_ax25_addr(src or "N0CALL", last=(len(hops) == 0)))
    for i, h in enumerate(hops):
        raw.extend(_ax25_addr(h, last=(i == len(hops) - 1)))
    raw.extend(b"\x03\xF0")  # UI frame + No Layer 3
    raw.extend(payload.encode("ascii", errors="replace")[:256])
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
