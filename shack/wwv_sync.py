import os
import datetime
import math
import shutil
import subprocess
import time
import numpy as np
from shack.rig_rotor import grid_to_latlon

# Standard NIST WWV / WWVH and NRC CHU calling dial frequencies (Hz)
TIME_STATION_FREQS = [
    ("WWV/H 2.5 MHz",  2_500_000,  "AM"),
    ("WWV/H 5 MHz",    5_000_000,  "AM"),
    ("WWV/H 10 MHz",   10_000_000, "AM"),
    ("WWV/H 15 MHz",   15_000_000, "AM"),
    ("WWV/H 20 MHz",   20_000_000, "AM"),
    ("WWV/H 25 MHz",   25_000_000, "AM"),
    ("CHU 3.33 MHz",   3_330_000,  "USB"),
    ("CHU 7.85 MHz",   7_850_000,  "USB"),
    ("CHU 14.67 MHz",  14_670_000, "USB"),
]

# Fort Collins, CO (WWV) & Kekaha, HI (WWVH) coordinates
WWV_COORDS = (40.6780, -105.0402)
WWVH_COORDS = (21.9886, -159.7634)


def estimate_prop_delay_ms(my_grid: str, station: str = "WWV") -> float:
    """Estimate HF 1-hop/2-hop skywave propagation delay (ms) from WWV/WWVH to QTH grid."""
    ll = grid_to_latlon(my_grid)
    if ll is None:
        return 8.0
    lat1, lon1 = map(math.radians, ll)
    lat2, lon2 = map(math.radians, WWVH_COORDS if station == "WWVH" else WWV_COORDS)
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    ground_km = 6371.0 * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    # Approximate F2 virtual reflection height (~300 km) geometric slant path
    hops = max(1, int(math.ceil(ground_km / 3200.0)))
    hop_d = ground_km / hops
    slant_km = hops * 2.0 * math.hypot(hop_d / 2.0, 300.0)
    return round(slant_km / 299.792458, 2)


def _goertzel(x: np.ndarray, sr: int, freq_hz: float) -> float:
    n = len(x)
    if n == 0:
        return 0.0
    t = np.arange(n, dtype=np.float64) / float(sr)
    ph = 2.0 * np.pi * freq_hz * t
    return float(np.hypot(float(np.dot(x, np.cos(ph))), float(np.dot(x, np.sin(ph)))) / n)


def _bcd_decode(bits: list[int], weights: list[int]) -> int:
    return sum(b * w for b, w in zip(bits, weights))


class WWVDecoder:
    """Clean-room NIST SP 432 WWV/WWVH 100 Hz BCD time-code + 1000/1200 Hz second-tick decoder."""

    def __init__(self, sr: int = 12000):
        self.sr = sr
        self.reset()

    def reset(self):
        self._buf_100 = np.zeros(0, dtype=np.float32)
        self._buf_tick = np.zeros(0, dtype=np.float32)
        self._sample_cursor = 0
        self._tick_cursor = 0

        # 100 Hz BCD pulse state (20 ms steps = exact 2 cycles of 100 Hz)
        self._step_100 = max(60, int(round(self.sr * 0.020)))
        self._env_peak = 0.05
        self._env_floor = 0.005
        self._in_pulse = False
        self._pulse_start_s = 0.0
        self._pulse_ms = 0.0
        self._last_pulse_start_s = None
        self._gap_ms = 0.0

        # Rolling 60-second symbol slot buffer ('0', '1', 'P', '_')
        self._slots: list[tuple[float, str]] = []

        # 1000/1200 Hz tick state (5 ms steps)
        self._step_tick = max(24, int(round(self.sr * 0.005)))
        self._tick_peak_w = 0.05
        self._tick_peak_h = 0.05
        self._last_tick_s = -10.0
        self._tick_offsets_ms: list[float] = []

        # Public telemetry
        self.station = "SCAN"
        self.last_symbol = ""
        self.recent_symbols = ""
        self.tick_offset_ms: float | None = None
        self.decoded_utc: datetime.datetime | None = None
        self.decoded_wall_ts: float | None = None
        self.total_offset_sec: float | None = None
        self.dst_flag = False
        self.leap_warn = False

    def set_sr(self, sr: int):
        if sr != self.sr:
            self.sr = sr
            self.reset()

    def feed(self, audio: np.ndarray, wall_time_end: float | None = None) -> dict:
        """Process audio chunk and return live WWV/WWVH tick & BCD decode telemetry."""
        if len(audio) == 0:
            return self.snapshot()
        now_wall = wall_time_end if wall_time_end is not None else time.time()
        chunk_start_wall = now_wall - (len(audio) / float(self.sr))

        # 1. 1000/1200 Hz top-of-second tick edge detector (5 ms resolution)
        self._buf_tick = np.concatenate([self._buf_tick, audio.astype(np.float32)])
        pos = 0
        while pos + self._step_tick <= len(self._buf_tick):
            seg = self._buf_tick[pos:pos + self._step_tick]
            e_wwv = _goertzel(seg, self.sr, 1000.0)
            e_wwvh = _goertzel(seg, self.sr, 1200.0)
            self._tick_peak_w = max(0.02, 0.995 * self._tick_peak_w, e_wwv)
            self._tick_peak_h = max(0.02, 0.995 * self._tick_peak_h, e_wwvh)
            s_time = self._tick_cursor / float(self.sr)

            hit_w = e_wwv > max(0.04, 0.55 * self._tick_peak_w)
            hit_h = e_wwvh > max(0.04, 0.55 * self._tick_peak_h)
            if (hit_w or hit_h) and (s_time - self._last_tick_s) >= 0.85:
                self._last_tick_s = s_time
                self.station = "WWV" if e_wwv >= e_wwvh else "WWVH"
                # Sub-second phase offset vs system clock
                edge_wall = chunk_start_wall + (pos / float(self.sr))
                frac = edge_wall % 1.0
                err_ms = (-frac * 1000.0) if frac < 0.5 else ((1.0 - frac) * 1000.0)
                self._tick_offsets_ms.append(err_ms)
                if len(self._tick_offsets_ms) > 15:
                    self._tick_offsets_ms.pop(0)
                self.tick_offset_ms = float(np.median(self._tick_offsets_ms))

            pos += self._step_tick
            self._tick_cursor += self._step_tick
        self._buf_tick = self._buf_tick[pos:]

        # 2. 100 Hz BCD subcarrier pulse-width demodulator (20 ms windows)
        self._buf_100 = np.concatenate([self._buf_100, audio.astype(np.float32)])
        pos = 0
        while pos + self._step_100 <= len(self._buf_100):
            seg = self._buf_100[pos:pos + self._step_100]
            e100 = _goertzel(seg, self.sr, 100.0)
            if e100 > self._env_peak:
                self._env_peak = 0.7 * self._env_peak + 0.3 * e100
            else:
                self._env_peak = max(0.015, 0.996 * self._env_peak + 0.004 * e100)
            self._env_floor = min(self._env_peak * 0.5, 0.98 * self._env_floor + 0.02 * e100)
            thresh = max(0.012, self._env_floor + 0.38 * (self._env_peak - self._env_floor))
            is_high = e100 > thresh
            cur_s = self._sample_cursor / float(self.sr)

            if is_high:
                if not self._in_pulse:
                    self._in_pulse = True
                    edge_wall = chunk_start_wall + (pos / float(self.sr))
                    if self._last_pulse_start_s is None and cur_s >= 0.85:
                        # Capture started on blank second 00 (minute marker with no 100 Hz pulse)
                        self._push_symbol(max(0.0, cur_s - 1.0), "_", edge_wall)
                    elif self._last_pulse_start_s is not None and (cur_s - self._last_pulse_start_s) >= 1.65:
                        n_blanks = min(3, int(round(cur_s - self._last_pulse_start_s)) - 1)
                        for b_i in range(n_blanks):
                            self._push_symbol(self._last_pulse_start_s + (b_i + 1.0), "_", edge_wall)
                    self._pulse_start_s = cur_s
                    self._last_pulse_start_s = cur_s
                    self._pulse_ms = 20.0
                else:
                    self._pulse_ms += 20.0
            else:
                if self._in_pulse:
                    self._in_pulse = False
                    end_wall = chunk_start_wall + (pos / float(self.sr))
                    if 100.0 <= self._pulse_ms < 320.0:
                        self._push_symbol(self._pulse_start_s, "0", end_wall)
                    elif 320.0 <= self._pulse_ms < 620.0:
                        self._push_symbol(self._pulse_start_s, "1", end_wall)
                    elif 620.0 <= self._pulse_ms <= 960.0:
                        self._push_symbol(self._pulse_start_s, "P", end_wall)
                    self._pulse_ms = 0.0

            pos += self._step_100
            self._sample_cursor += self._step_100
        self._buf_100 = self._buf_100[pos:]
        return self.snapshot()

    def _push_symbol(self, s_time: float, sym: str, wall_now: float):
        self.last_symbol = sym
        self._slots.append((s_time, sym))
        if len(self._slots) > 70:
            self._slots = self._slots[-70:]
        self.recent_symbols = "".join(s for _, s in self._slots[-40:])
        if sym == "P" and len(self._slots) >= 60:
            self._try_decode_frame(wall_now)

    def _try_decode_frame(self, wall_now: float):
        """Decode 60-slot NIST WWV BCD minute frame ending at P0 (second 59)."""
        window = [s for _, s in self._slots[-60:]]
        # Verify position markers P1..P5 & P0 at indices 9, 19, 29, 39, 49, 59 and blank sec 0
        marker_hits = sum(1 for idx in (9, 19, 29, 39, 49, 59) if window[idx] == "P")
        if marker_hits < 5 or window[0] != "_":
            return

        def b(idx: int) -> int:
            return 1 if window[idx] == "1" else 0

        minute = _bcd_decode([b(10), b(11), b(12), b(13), b(15), b(16), b(17)], [1, 2, 4, 8, 10, 20, 40])
        hour = _bcd_decode([b(20), b(21), b(22), b(23), b(25), b(26)], [1, 2, 4, 8, 10, 20])
        doy = _bcd_decode(
            [b(30), b(31), b(32), b(33), b(35), b(36), b(37), b(38), b(40), b(41)],
            [1, 2, 4, 8, 10, 20, 40, 80, 100, 200],
        )
        year_2d = _bcd_decode(
            [b(4), b(5), b(6), b(7), b(51), b(52), b(53), b(54)],
            [1, 2, 4, 8, 10, 20, 40, 80],
        )
        if not (0 <= minute <= 59 and 0 <= hour <= 23 and 1 <= doy <= 366):
            return

        year = 2000 + year_2d
        base_dt = datetime.datetime(year, 1, 1, hour, minute, 0, tzinfo=datetime.timezone.utc) + datetime.timedelta(days=doy - 1)
        # P0 ends at ~59.8s of the decoded minute -> top of next minute is +60s
        decoded_now = base_dt + datetime.timedelta(seconds=59.8)
        self.decoded_utc = decoded_now
        self.decoded_wall_ts = wall_now
        self.dst_flag = bool(b(2) or b(55))
        self.leap_warn = bool(b(3))
        self.total_offset_sec = decoded_now.timestamp() - wall_now

    def snapshot(self) -> dict:
        return {
            "station": self.station,
            "last_symbol": self.last_symbol,
            "recent_symbols": self.recent_symbols,
            "tick_offset_ms": self.tick_offset_ms,
            "decoded_utc": self.decoded_utc,
            "total_offset_sec": self.total_offset_sec,
            "dst": self.dst_flag,
            "leap": self.leap_warn,
        }


def synthesize_wwv_minute(utc_dt: datetime.datetime | None = None, sr: int = 12000, station: str = "WWV") -> np.ndarray:
    """Synthesize a spec-compliant 60-second NIST SP 432 WWV/WWVH signal (1000/1200 Hz ticks + 100 Hz BCD)."""
    dt = utc_dt or datetime.datetime.now(datetime.timezone.utc).replace(second=0, microsecond=0)
    doy = dt.timetuple().tm_yday
    yr = dt.year % 100
    bits = ["0"] * 60
    bits[0] = "_"
    for idx in (9, 19, 29, 39, 49, 59):
        bits[idx] = "P"

    def set_bcd(val: int, slots: list[tuple[int, int]]):
        for idx, w in slots:
            if val >= w:
                bits[idx] = "1"
                val -= w

    set_bcd(yr % 10, [(7, 8), (6, 4), (5, 2), (4, 1)])
    set_bcd(yr // 10, [(54, 8), (53, 4), (52, 2), (51, 1)])
    set_bcd(dt.minute % 10, [(13, 8), (12, 4), (11, 2), (10, 1)])
    set_bcd(dt.minute // 10, [(17, 4), (16, 2), (15, 1)])
    set_bcd(dt.hour % 10, [(23, 8), (22, 4), (21, 2), (20, 1)])
    set_bcd(dt.hour // 10, [(26, 2), (25, 1)])
    set_bcd(doy % 10, [(33, 8), (32, 4), (31, 2), (30, 1)])
    set_bcd((doy // 10) % 10, [(38, 8), (37, 4), (36, 2), (35, 1)])
    set_bcd(doy // 100, [(41, 2), (40, 1)])

    tick_hz = 1200.0 if station == "WWVH" else 1000.0
    out = np.zeros(sr * 61, dtype=np.float32)  # 60s frame + sec 00 marker of next minute
    for sec in range(61):
        s0 = sec * sr
        t = np.arange(sr, dtype=np.float64) / float(sr)
        # 1. Tick / minute marker
        if sec in (0, 60):
            n_m = int(sr * 0.800)
            out[s0:s0 + n_m] += 0.55 * np.sin(2.0 * np.pi * tick_hz * t[:n_m]).astype(np.float32)
        elif sec not in (29, 59):
            n_t = int(sr * 0.005)
            out[s0:s0 + n_t] += 0.65 * np.sin(2.0 * np.pi * tick_hz * t[:n_t]).astype(np.float32)
        # 2. 100 Hz BCD subcarrier (starts 30 ms after top of second)
        if sec < 60 and bits[sec] != "_":
            dur = 0.770 if bits[sec] == "P" else (0.470 if bits[sec] == "1" else 0.170)
            b0 = s0 + int(sr * 0.030)
            nb = int(sr * dur)
            tb = np.arange(nb, dtype=np.float64) / float(sr)
            out[b0:b0 + nb] += 0.35 * np.sin(2.0 * np.pi * 100.0 * tb).astype(np.float32)
    return out


def set_linux_system_clock(target_utc: datetime.datetime, pause_ntp: bool = False) -> tuple[bool, str]:
    """Set Linux system UTC clock using PolicyKit (pkexec) without blocking on a terminal password prompt."""
    epoch_str = f"@{target_utc.timestamp():.3f}"
    iso_str = target_utc.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " UTC"
    cmd_parts = []
    if pause_ntp and shutil.which("timedatectl"):
        cmd_parts.append("timedatectl set-ntp false")
    cmd_parts.append(f"date -u -s '{epoch_str}'")
    shell_cmd = " && ".join(cmd_parts)

    if os.name == "nt":
        ps_date = target_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        ps_cmd = f"Set-Date -Date ([DateTime]::Parse('{ps_date}').ToLocalTime())"
        try:
            import ctypes
            rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", "powershell.exe", f'-NoProfile -Command "{ps_cmd}"', None, 1)
            if rc > 32:
                return True, f"Requested Windows elevated clock sync to {iso_str}"
            return False, f"Windows UAC prompt cancelled or denied (code {rc})."
        except Exception as e:
            return False, f"Windows clock sync error (run PowerShell as Admin): {ps_cmd} ({e})"
    if shutil.which("pkexec"):
        try:
            r = subprocess.run(["pkexec", "sh", "-c", shell_cmd], capture_output=True, text=True, timeout=30.0)
            if r.returncode == 0:
                return True, f"System clock synced to {iso_str}"
            return False, f"pkexec cancelled or failed: {(r.stderr or '').strip()[:100]}"
        except Exception as e:
            return False, f"pkexec error: {e}"
    return False, f"pkexec not found. Run manually: sudo {shell_cmd}"


def set_system_clock(target_utc: datetime.datetime, pause_ntp: bool = False) -> tuple[bool, str]:
    """Cross-platform OS UTC clock sync (Linux pkexec or Windows elevated PowerShell Set-Date)."""
    import sys
    if sys.platform.startswith("win"):
        iso = target_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        ps_inner = f"Set-Date -Date ([datetime]::Parse('{iso}').ToLocalTime())"
        try:
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command", f"Start-Process powershell -Verb RunAs -Wait -ArgumentList '-NoProfile -Command \"{ps_inner}\"'"],
                capture_output=True, text=True, timeout=30.0,
            )
            if r.returncode == 0:
                return True, f"Windows clock sync launched for {iso}"
            return False, f"UAC cancelled or failed: {(r.stderr or '').strip()[:100]}"
        except Exception as e:
            return False, f"Windows clock sync error: {e}"
    return set_linux_system_clock(target_utc, pause_ntp=pause_ntp)

