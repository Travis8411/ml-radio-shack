import datetime
import threading
import time
import numpy as np

# --- CW Cut Numbers (standard contesting abbreviations) ---
CW_CUT_TABLE = str.maketrans({"0": "T", "9": "N", "1": "A"})


def format_cw_serial(num: int, use_cut: bool = False, min_digits: int = 3) -> str:
    s = str(max(1, int(num))).zfill(min_digits)
    return s.translate(CW_CUT_TABLE) if use_cut else s


def format_cw_rst(rst: str, use_cut: bool = False) -> str:
    s = (rst or "599").strip()
    return s.translate({"9": "N", "0": "T"}) if use_cut else s


# --- Clean-Room RS(15,3) over GF(2^4) Reed-Solomon ID (TxRSID) Preamble ---
_GF_EXP = [0] * 32
_GF_LOG = [0] * 16
_v = 1
for _i in range(15):
    _GF_EXP[_i] = _v
    _GF_EXP[_i + 15] = _v
    _GF_LOG[_v] = _i
    _v <<= 1
    if _v & 0x10:
        _v ^= 0x13  # x^4 + x + 1


def _gf_mul(a: int, b: int) -> int:
    return 0 if (a == 0 or b == 0) else _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs15_3_encode(code_12bit: int) -> list[int]:
    """Encode a 12-bit mode identifier into a 15-nibble systematic RS(15,3) codeword."""
    data = [(code_12bit >> 8) & 0xF, (code_12bit >> 4) & 0xF, code_12bit & 0xF]
    # Generator g(x) = prod_{i=1..12} (x - alpha^i)
    g = [1]
    for root_i in range(1, 13):
        alpha_i = _GF_EXP[root_i]
        new_g = [0] * (len(g) + 1)
        for j, c in enumerate(g):
            new_g[j] ^= c
            new_g[j + 1] ^= _gf_mul(c, alpha_i)
        g = new_g
    rem = list(data) + [0] * 12
    for i in range(3):
        coef = rem[i]
        if coef != 0:
            for j in range(1, len(g)):
                rem[i + j] ^= _gf_mul(g[j], coef)
    return data + rem[3:]


# Mode ID table for RSID burst tagging (public standard identifier mapping)
RSID_CODES = {
    "BPSK31": 1, "BPSK63": 2, "BPSK125": 4, "QPSK31": 8, "QPSK63": 9,
    "MFSK16": 57, "MFSK8": 58, "MFSK32": 60, "MFSK64": 62,
    "Olivia 8/250": 161, "Olivia 8/500": 162, "Olivia 16/500": 163, "Olivia 16/1000": 164, "Olivia 32/1000": 165,
    "Contestia 8/250": 170, "Contestia 8/500": 171, "Contestia 16/500": 172,
    "MT63-2000L": 203, "MT63-1000L": 202, "MT63-500L": 201,
    "DominoEX 11": 85, "DominoEX 16": 86, "THOR 11": 120, "THOR 16": 121,
}


def lookup_rsid_code(variant: str) -> int:
    for k, code in RSID_CODES.items():
        if k.lower() in (variant or "").lower():
            return code
    return 1


def make_rsid_preamble(mode_code: int, sr: int = 12000, center_hz: float = 1500.0) -> np.ndarray:
    """Synthesize a 15-symbol 16-FSK RS(15,3) ID tone burst (~1.39s, 10.7666 Hz spacing)."""
    nibbles = _rs15_3_encode(int(mode_code) & 0xFFF)
    spacing = 11025.0 / 1024.0  # 10.7666 Hz
    sym_s = 1024.0 / 11025.0    # ~92.88 ms
    sps = max(16, int(round(sr * sym_s)))
    base_hz = max(300.0, center_hz - 7.5 * spacing)
    freqs = np.repeat([base_hz + n * spacing for n in nibbles], sps)
    phase = 2.0 * np.pi * np.cumsum(freqs) / float(sr)
    wav = (0.75 * np.sin(phase)).astype(np.float32)
    ramp = min(sps // 4, max(8, int(sr * 0.008)))
    wav[:ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)
    wav[-ramp:] *= np.linspace(1.0, 0.0, ramp, dtype=np.float32)
    return wav


# --- Last-N-Seconds Pre-Allocated Audio Replay Buffer (Ctrl+R) ---
class ReplayRingBuffer:
    """Thread-safe circular audio buffer for instant 'What did they say?' contest playback."""

    def __init__(self, max_sec: float = 12.0, sr: int = 12000):
        self._lock = threading.Lock()
        self.max_sec = float(max_sec)
        self.sr = int(sr)
        self._buf = np.zeros(int(max_sec * sr), dtype=np.float32)
        self._pos = 0
        self._filled = 0

    def ensure_sr(self, sr: int):
        with self._lock:
            if int(sr) != self.sr:
                self.sr = int(sr)
                self._buf = np.zeros(int(self.max_sec * self.sr), dtype=np.float32)
                self._pos = 0
                self._filled = 0

    def write(self, chunk: np.ndarray):
        if len(chunk) == 0:
            return
        with self._lock:
            n = len(self._buf)
            c = chunk[-n:]
            k = len(c)
            end = self._pos + k
            if end <= n:
                self._buf[self._pos:end] = c
            else:
                first = n - self._pos
                self._buf[self._pos:] = c[:first]
                self._buf[:k - first] = c[first:]
            self._pos = end % n
            self._filled = min(n, self._filled + k)

    def read_last(self, seconds: float = 10.0) -> tuple[np.ndarray, int]:
        with self._lock:
            want = min(self._filled, int(round(seconds * self.sr)))
            if want <= 0:
                return np.zeros(0, dtype=np.float32), self.sr
            n = len(self._buf)
            start = (self._pos - want) % n
            if start < self._pos:
                out = self._buf[start:self._pos].copy()
            else:
                out = np.concatenate([self._buf[start:], self._buf[:self._pos]]).copy()
            return out, self.sr


# --- Live Contest Rates, Multipliers & Callsign History Lookup ---
class QSOStatsTracker:
    def compute(self, records: list[dict]) -> dict:
        now = datetime.datetime.now(datetime.timezone.utc)
        c10 = 0
        c60 = 0
        calls = set()
        grids = set()
        history: dict[str, dict] = {}
        for r in records:
            c = r.get("CALL", "").strip().upper()
            if not c:
                continue
            calls.add(c)
            g = r.get("GRIDSQUARE", "").strip().upper()[:4]
            if g:
                grids.add(g)
            b = r.get("BAND", "").lower()
            m = r.get("MODE", "").upper()
            h = history.setdefault(c, {"name": "", "grid": "", "bands": set(), "modes": set()})
            if r.get("NAME"):
                h["name"] = r["NAME"]
            if r.get("GRIDSQUARE"):
                h["grid"] = r["GRIDSQUARE"]
            if b:
                h["bands"].add(b)
            if m:
                h["modes"].add(m)
            ds = r.get("QSO_DATE", "")
            ts = r.get("TIME_ON", "")
            if len(ds) == 8 and len(ts) >= 4:
                try:
                    dt = datetime.datetime(
                        int(ds[0:4]), int(ds[4:6]), int(ds[6:8]),
                        int(ts[0:2]), int(ts[2:4]), int(ts[4:6]) if len(ts) >= 6 else 0,
                        tzinfo=datetime.timezone.utc,
                    )
                    age_s = (now - dt).total_seconds()
                    if 0 <= age_s <= 600:
                        c10 += 1
                    if 0 <= age_s <= 3600:
                        c60 += 1
                except Exception:
                    pass
        return {
            "total": len(records),
            "rate_10m": int(round(c10 * 6.0)),
            "rate_60m": c60,
            "unique_calls": len(calls),
            "unique_grids": len(grids),
            "history": history,
        }


def classify_ft_message(msg: str, my_call: str, cur_band: str, records: list[dict]) -> str:
    """Return UI highlight tag for FT8/FT4/FT2 Band Activity rows."""
    up = (msg or "").upper()
    me = (my_call or "").strip().upper()
    if me and me in up and not up.startswith(f"CQ {me}"):
        return "CALLING_ME"
    toks = up.split()
    call = next((t for t in toks if len(t) >= 3 and any(ch.isdigit() for ch in t) and t not in ("CQ", "RR73", "RRR", "73", me) and not t.startswith("R-") and not t.startswith("-")), "")
    grid = toks[-1][:4] if (toks and len(toks[-1]) == 4 and toks[-1][:2].isalpha() and toks[-1][2:].isdigit()) else ""
    if call:
        worked_here = any(
            r.get("CALL", "").upper() == call and r.get("BAND", "").lower() == cur_band.lower()
            for r in records
        )
        if worked_here:
            return "DUPE"
    if grid:
        worked_grid = any(r.get("GRIDSQUARE", "").upper()[:4] == grid for r in records)
        if not worked_grid:
            return "NEW_GRID"
    if up.startswith("CQ"):
        return "CQ"
    return "NORMAL"


# --- Cabrillo 3.0 Contest Exporter ---
CONTEST_IDS = ["ARRL-FD", "WFD", "ARRL-RTTY", "ARRL-SS-CW", "ARRL-SS-SSB", "CQ-WW-CW", "CQ-WW-SSB", "CQ-WPX-RTTY", "GENERAL"]


def export_cabrillo(
    records: list[dict],
    out_path: str,
    contest_id: str = "ARRL-FD",
    my_call: str = "N0CALL",
    my_class: str = "1D",
    my_sect: str = "NFL",
    my_grid: str = "FN31",
    operator_name: str = "",
    soapbox: str = "Exported by ML Radio Shack Console",
) -> int:
    def _cab_mode(m: str) -> str:
        mu = (m or "").upper()
        if mu == "CW":
            return "CW"
        if mu in ("SSB", "AM"):
            return "PH"
        if mu == "FM":
            return "FM"
        if mu == "RTTY":
            return "RY"
        return "DG"

    lines = [
        "START-OF-LOG: 3.0",
        f"CONTEST: {contest_id}",
        f"CALLSIGN: {my_call.upper()}",
        f"OPERATORS: {my_call.upper()}",
        f"ARRL-SECTION: {my_sect.upper()}",
        f"GRID-LOCATOR: {my_grid.upper()}",
        f"NAME: {operator_name}",
        f"SOAPBOX: {soapbox}",
    ]
    count = 0
    for r in records:
        try:
            f_khz = int(round(float(r.get("FREQ", "14.074")) * 1000.0))
        except Exception:
            f_khz = 14074
        ds = r.get("QSO_DATE", "")
        date_fmt = f"{ds[0:4]}-{ds[4:6]}-{ds[6:8]}" if len(ds) == 8 else "2026-01-01"
        t_fmt = (r.get("TIME_ON", "0000") + "0000")[:4]
        mode_c = _cab_mode(r.get("MODE", ""))
        rst_s = (r.get("RST_SENT", "599") or "599")[:3]
        rst_r = (r.get("RST_RCVD", "599") or "599")[:3]
        call_r = (r.get("CALL", "") or "N0CALL").upper()
        ex_r = (r.get("COMMENT", "") or r.get("GRIDSQUARE", "") or rst_r).strip()[:12]
        ex_s = f"{my_class} {my_sect}".strip() if contest_id in ("ARRL-FD", "WFD") else rst_s
        lines.append(
            f"QSO: {f_khz:5d} {mode_c} {date_fmt} {t_fmt} {my_call.upper():<13s} {ex_s:<10s} {call_r:<13s} {ex_r:<10s}"
        )
        count += 1
    lines.append("END-OF-LOG:")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return count


# --- Mode-Specific Reference Tables & Templates ---
APRS_SYMBOLS = {
    "House / Home (/-)": ("/", "-"),
    "Car / Mobile (/>)": ("/", ">"),
    "Portable / Tent (/;)": ("/", ";"),
    "Digipeater (/#)": ("/", "#"),
    "Weather Stn (/_)": ("/", "_"),
    "Handheld / HT (/$)": ("/", "$"),
    "EOC / EmComm (/E)": ("/", "E"),
    "Sailboat (/Y)": ("/", "Y"),
}

WINLINK_TEMPLATES = {
    "Blank Email": "",
    "Winlink Check-In": (
        "WINLINK CHECK-IN\n"
        "Callsign: <MYCALL>\n"
        "Date/Time: <UTC>Z\n"
        "Location / Grid: <GRID>\n"
        "Band / Mode: <FREQ> MHz\n"
        "Status: Operational — Normal"
    ),
    "ICS-213 General Message": (
        "=== ICS-213 GENERAL MESSAGE ===\n"
        "Incident: \n"
        "To: \n"
        "From: <MYCALL>\n"
        "Date/Time: <UTC>Z\n"
        "Subject: \n"
        "Message:\n\n"
        "Signature / Position: "
    ),
    "Weather Observation": (
        "WEATHER REPORT de <MYCALL>\n"
        "UTC: <UTC>Z | Grid: <GRID>\n"
        "Sky: \n"
        "Temp (F/C): \n"
        "Wind (dir/kts): \n"
        "Baro (mb/inHg): \n"
        "Precip / Notes: "
    ),
    "Position / Status Report": (
        "POSITION REPORT de <MYCALL>\n"
        "Grid: <GRID> | UTC: <UTC>Z\n"
        "Freq: <FREQ> MHz\n"
        "Battery / Power: \n"
        "Notes: "
    ),
}

# Standard US NWS/NOAA HF marine WEFAX USB dial frequencies (carrier - 1.9 kHz); verify against current NWS broadcast chart
WEFAX_NOAA_CHANNELS = [
    ("Pt. Reyes CA 4.3441 MHz", 4_344_100),
    ("Pt. Reyes CA 8.6801 MHz", 8_680_100),
    ("Pt. Reyes CA 12.7841 MHz", 12_784_100),
    ("Boston MA 6.3386 MHz", 6_338_600),
    ("Boston MA 9.1081 MHz", 9_108_100),
    ("Boston MA 12.7481 MHz", 12_748_100),
    ("New Orleans 4.3160 MHz", 4_316_000),
    ("New Orleans 8.5020 MHz", 8_502_000),
    ("New Orleans 12.7880 MHz", 12_788_000),
]

METEOR_SHOWERS = [
    ("Quadrantids", "Jan 3–4", "~80–120 ZHR"),
    ("Lyrids", "Apr 21–22", "~15–20 ZHR"),
    ("Eta Aquariids", "May 5–6", "~30–50 ZHR"),
    ("Perseids", "Aug 12–13", "~60–100 ZHR"),
    ("Orionids", "Oct 21–22", "~15–20 ZHR"),
    ("Leonids", "Nov 17–18", "~10–15 ZHR"),
    ("Geminids", "Dec 13–14", "~100–120 ZHR"),
]

WSPR_TX_POWERS_DBM = ["0", "3", "7", "10", "13", "17", "20", "23", "27", "30", "33", "37", "40", "43"]
