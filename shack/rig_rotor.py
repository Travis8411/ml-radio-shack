import atexit
import glob
import math
import shutil
import socket
import subprocess
import time
import xmlrpc.client

BAND_PLAN = [
    ("160m", 1_800_000,   2_000_000,   1_840_000),
    ("80m",  3_500_000,   4_000_000,   3_573_000),
    ("60m",  5_330_000,   5_406_000,   5_357_000),
    ("40m",  7_000_000,   7_300_000,   7_074_000),
    ("30m",  10_100_000,  10_150_000,  10_136_000),
    ("20m",  14_000_000,  14_350_000,  14_074_000),
    ("17m",  18_068_000,  18_168_000,  18_100_000),
    ("15m",  21_000_000,  21_450_000,  21_074_000),
    ("12m",  24_890_000,  24_990_000,  24_915_000),
    ("10m",  28_000_000,  29_700_000,  28_074_000),
    ("6m",   50_000_000,  54_000_000,  50_313_000),
    ("2m",   144_000_000, 148_000_000, 144_390_000),
    ("70cm", 420_000_000, 450_000_000, 432_100_000),
]

FALLBACK_HAMLIB_MODELS = [
    (1, "1: Hamlib Dummy (Test Rig)"),
    (3073, "3073: Icom IC-7300"),
    (3085, "3085: Icom IC-705"),
    (3081, "3081: Icom IC-9700"),
    (3070, "3070: Icom IC-7100"),
    (1035, "1035: Yaesu FT-991A"),
    (1036, "1036: Yaesu FT-891"),
    (1042, "1042: Yaesu FTDX10"),
    (1020, "1020: Yaesu FT-817/818"),
    (2037, "2037: Kenwood TS-590SG"),
    (2029, "2029: Elecraft K3/KX3"),
    (3087, "3087: Xiegu G90 / X6100"),
]


def list_hamlib_models() -> list[tuple[int, str]]:
    """Query installed Hamlib rigctld/rigctl for the full list of supported radio models."""
    exe = shutil.which("rigctld") or shutil.which("rigctl")
    if not exe:
        return list(FALLBACK_HAMLIB_MODELS)
    try:
        out = subprocess.check_output([exe, "-l"], text=True, stderr=subprocess.DEVNULL, timeout=4.0)
        models = []
        for line in out.splitlines():
            parts = line.strip().split()
            if len(parts) >= 3 and parts[0].isdigit():
                mid = int(parts[0])
                mfg = parts[1]
                model = " ".join(parts[2:4])
                models.append((mid, f"{mid}: {mfg} {model}"))
        return models if models else list(FALLBACK_HAMLIB_MODELS)
    except Exception:
        return list(FALLBACK_HAMLIB_MODELS)


def list_serial_ports() -> list[str]:
    ports = []
    for pat in ("/dev/serial/by-id/*", "/dev/ttyUSB*", "/dev/ttyACM*", "/dev/rfcomm*"):
        ports.extend(sorted(glob.glob(pat)))
    return ports if ports else ["/dev/ttyUSB0", "/dev/ttyACM0"]


def freq_to_band(freq_hz: float) -> str:
    for name, lo, hi, _ in BAND_PLAN:
        if lo <= freq_hz <= hi:
            return name
    return "OOB"


def grid_to_latlon(grid: str) -> tuple[float, float] | None:
    g = grid.strip().upper()
    if len(g) < 4:
        return None
    try:
        lon = (ord(g[0]) - ord("A")) * 20.0 - 180.0
        lat = (ord(g[1]) - ord("A")) * 10.0 - 90.0
        lon += int(g[2]) * 2.0
        lat += int(g[3]) * 1.0
        if len(g) >= 6:
            lon += (ord(g[4]) - ord("A") + 0.5) * (2.0 / 24.0)
            lat += (ord(g[5]) - ord("A") + 0.5) * (1.0 / 24.0)
        else:
            lon += 1.0
            lat += 0.5
        return lat, lon
    except Exception:
        return None


def bearing_and_distance(my_grid: str, target_grid: str) -> tuple[float, float, float] | None:
    p1 = grid_to_latlon(my_grid)
    p2 = grid_to_latlon(target_grid)
    if p1 is None or p2 is None:
        return None
    lat1, lon1 = map(math.radians, p1)
    lat2, lon2 = map(math.radians, p2)
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    km = 6371.0 * c
    y = math.sin(dlon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    az = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    return az, km, km * 0.621371


class RigController:
    """Unified CAT controller: Direct Hamlib (managed rigctld), external rigctld, and Flrig XML-RPC."""

    def __init__(self):
        self.backend = "offline"  # offline | hamlib | rigctld | flrig
        self.host = "127.0.0.1"
        self.port = 4532
        self.connected = False
        self.freq_hz = 14_074_000.0
        self.mode = "USB"
        self.passband = 2400
        self.ptt = False
        self.s_meter_db = -54.0
        self._xml = None
        self._proc: subprocess.Popen | None = None
        atexit.register(self._stop_managed_proc)

    def _stop_managed_proc(self):
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def connect_hamlib_direct(
        self,
        model_id: int,
        rig_file: str,
        serial_speed: int = 19200,
        ptt_type: str = "RIG",
        dcd_type: str = "NONE",
        civ_addr: str = "",
        extra_conf: str = "",
        local_port: int = 4534,
    ) -> tuple[bool, str]:
        """Launch a managed local Hamlib rigctld daemon for the chosen radio and connect."""
        self.disconnect()
        exe = shutil.which("rigctld")
        if not exe:
            return False, "Hamlib 'rigctld' not found. Install via: sudo apt install libhamlib-utils"

        cmd = [exe, "-m", str(int(model_id)), "-t", str(int(local_port)), "-T", "127.0.0.1"]
        if int(model_id) != 1 and rig_file.strip():
            cmd += ["-r", rig_file.strip()]
            if serial_speed:
                cmd += ["-s", str(int(serial_speed))]
        if ptt_type and ptt_type != "DEFAULT":
            cmd += ["-P", ptt_type]
        if dcd_type and dcd_type != "DEFAULT":
            cmd += ["-D", dcd_type]
        if civ_addr.strip():
            cmd += ["-c", civ_addr.strip()]
        if extra_conf.strip():
            cmd += ["-C", extra_conf.strip()]

        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except Exception as e:
            return False, f"Failed to start Hamlib rigctld: {e}"

        # Wait up to 2s for managed rigctld TCP listener
        self.host = "127.0.0.1"
        self.port = int(local_port)
        self.backend = "hamlib"
        for _ in range(16):
            if self._proc.poll() is not None:
                err = (self._proc.stderr.read() or "").strip() if self._proc.stderr else ""
                self._proc = None
                return False, f"Hamlib exited: {err[:120] or 'check serial port/model'}"
            resp = self._rigctld_cmd("f")
            if resp:
                try:
                    self.freq_hz = float(resp.splitlines()[0])
                    self.connected = True
                    return True, f"Hamlib Direct connected (model {model_id} on {rig_file or 'dummy'})"
                except Exception:
                    pass
            time.sleep(0.12)

        self._stop_managed_proc()
        return False, "Hamlib rigctld started but did not respond on TCP."

    def connect(self, backend: str, host: str, port: int) -> tuple[bool, str]:
        self.disconnect()
        self.backend = backend
        self.host = host.strip()
        self.port = int(port)

        if backend == "offline":
            return True, "Offline / Manual CAT"
        if backend == "flrig":
            try:
                url = f"http://{self.host}:{self.port}"
                self._xml = xmlrpc.client.ServerProxy(url, allow_none=True)
                self.freq_hz = float(self._xml.rig.get_vfo())
                self.connected = True
                return True, f"Flrig connected ({url})"
            except Exception as e:
                return False, f"Flrig failed: {e}"
        if backend == "rigctld":
            resp = self._rigctld_cmd("f")
            if resp is not None:
                try:
                    self.freq_hz = float(resp.splitlines()[0])
                    self.connected = True
                    return True, f"rigctld connected ({self.host}:{self.port})"
                except Exception as e:
                    return False, f"rigctld parse error: {e}"
            return False, f"rigctld unreachable at {self.host}:{self.port}"
        return False, f"Unknown backend: {backend}"

    def disconnect(self):
        self.connected = False
        self.backend = "offline"
        self._xml = None
        self._stop_managed_proc()

    def _rigctld_cmd(self, cmd: str) -> str | None:
        try:
            with socket.create_connection((self.host, self.port), timeout=0.35) as s:
                s.sendall((cmd.strip() + "\n").encode("ascii"))
                return s.recv(1024).decode("ascii", errors="ignore").strip()
        except Exception:
            return None

    def poll(self):
        if not self.connected:
            return
        if self.backend in ("rigctld", "hamlib"):
            r = self._rigctld_cmd("f")
            if r:
                try:
                    self.freq_hz = float(r.splitlines()[0])
                except Exception:
                    pass
            m = self._rigctld_cmd("m")
            if m:
                lines = m.splitlines()
                if lines:
                    self.mode = lines[0].strip()
                if len(lines) > 1:
                    try:
                        self.passband = int(lines[1].strip())
                    except Exception:
                        pass
            s = self._rigctld_cmd("l STRENGTH")
            if s:
                try:
                    self.s_meter_db = float(s.splitlines()[0])
                except Exception:
                    pass
        elif self.backend == "flrig" and self._xml is not None:
            try:
                self.freq_hz = float(self._xml.rig.get_vfo())
                self.mode = str(self._xml.rig.get_mode())
                self.s_meter_db = float(self._xml.rig.get_smeter()) - 54.0
            except Exception:
                pass

    def set_freq(self, freq_hz: float):
        self.freq_hz = float(freq_hz)
        if not self.connected:
            return
        if self.backend in ("rigctld", "hamlib"):
            self._rigctld_cmd(f"F {int(round(self.freq_hz))}")
        elif self.backend == "flrig" and self._xml is not None:
            try:
                self._xml.rig.set_vfo(float(self.freq_hz))
            except Exception:
                pass

    def set_mode(self, mode: str, passband: int = 2400):
        self.mode = mode
        self.passband = passband
        if not self.connected:
            return
        if self.backend in ("rigctld", "hamlib"):
            self._rigctld_cmd(f"M {mode} {passband}")
        elif self.backend == "flrig" and self._xml is not None:
            try:
                self._xml.rig.set_mode(mode)
            except Exception:
                pass

    def set_ptt(self, on: bool):
        self.ptt = bool(on)
        if not self.connected:
            return
        if self.backend in ("rigctld", "hamlib"):
            self._rigctld_cmd(f"T {1 if on else 0}")
        elif self.backend == "flrig" and self._xml is not None:
            try:
                self._xml.rig.set_ptt(1 if on else 0)
            except Exception:
                pass


class RotorController:
    def __init__(self):
        self.host = "127.0.0.1"
        self.port = 4533
        self.connected = False
        self.az = 0.0
        self.el = 0.0

    def _cmd(self, cmd: str) -> str | None:
        try:
            with socket.create_connection((self.host, self.port), timeout=0.35) as s:
                s.sendall((cmd.strip() + "\n").encode("ascii"))
                return s.recv(1024).decode("ascii", errors="ignore").strip()
        except Exception:
            return None

    def connect(self, host: str, port: int) -> tuple[bool, str]:
        self.host, self.port = host.strip(), int(port)
        r = self._cmd("p")
        if r and len(r.splitlines()) >= 2:
            try:
                self.az, self.el = float(r.splitlines()[0]), float(r.splitlines()[1])
                self.connected = True
                return True, f"rotctld connected ({self.host}:{self.port})"
            except Exception:
                pass
        self.connected = False
        return False, f"rotctld unreachable at {self.host}:{self.port}"

    def disconnect(self):
        self.connected = False

    def poll(self):
        if not self.connected:
            return
        r = self._cmd("p")
        if r and len(r.splitlines()) >= 2:
            try:
                self.az, self.el = float(r.splitlines()[0]), float(r.splitlines()[1])
            except Exception:
                pass

    def set_position(self, az: float, el: float = 0.0):
        az, el = float(az) % 360.0, max(0.0, min(90.0, float(el)))
        if self.connected:
            self._cmd(f"P {az:.1f} {el:.1f}")
        else:
            self.az, self.el = az, el

    def stop(self):
        if self.connected:
            self._cmd("S")


# Mode-aware calling frequencies across all 13 amateur bands (Hz)
MODE_BAND_FREQS = {
    "ft8": {
        "160m": 1_840_000, "80m": 3_573_000, "60m": 5_357_000, "40m": 7_074_000,
        "30m": 10_136_000, "20m": 14_074_000, "17m": 18_100_000, "15m": 21_074_000,
        "12m": 24_915_000, "10m": 28_074_000, "6m": 50_313_000, "2m": 144_174_000, "70cm": 432_174_000,
    },
    "ft4": {
        "160m": 1_840_000, "80m": 3_575_500, "60m": 5_357_000, "40m": 7_047_500,
        "30m": 10_140_000, "20m": 14_080_000, "17m": 18_104_000, "15m": 21_140_000,
        "12m": 24_919_000, "10m": 28_180_000, "6m": 50_318_000, "2m": 144_170_000, "70cm": 432_170_000,
    },
    "ft2": {
        "160m": 1_843_000, "80m": 3_578_000, "60m": 5_360_000, "40m": 7_052_000,
        "30m": 10_144_000, "20m": 14_084_000, "17m": 18_108_000, "15m": 21_144_000,
        "12m": 24_922_000, "10m": 28_184_000, "6m": 50_322_000, "2m": 144_178_000, "70cm": 432_178_000,
    },
    "js8": {
        "160m": 1_842_000, "80m": 3_578_000, "60m": 5_357_000, "40m": 7_078_000,
        "30m": 10_130_000, "20m": 14_078_000, "17m": 18_104_000, "15m": 21_078_000,
        "12m": 24_922_000, "10m": 28_078_000, "6m": 50_318_000, "2m": 144_178_000, "70cm": 432_178_000,
    },
    "sstv": {
        "160m": 1_840_000, "80m": 3_845_000, "60m": 5_357_000, "40m": 7_171_000,
        "30m": 10_132_000, "20m": 14_230_000, "17m": 18_162_000, "15m": 21_340_000,
        "12m": 24_975_000, "10m": 28_680_000, "6m": 50_950_000, "2m": 145_500_000, "70cm": 433_400_000,
    },
    "hell": {
        "160m": 1_838_000, "80m": 3_584_000, "60m": 5_357_000, "40m": 7_084_000,
        "30m": 10_139_000, "20m": 14_063_000, "17m": 18_106_000, "15m": 21_063_000,
        "12m": 24_920_000, "10m": 28_063_000, "6m": 50_290_000, "2m": 144_150_000, "70cm": 432_150_000,
    },
    "packet": {
        "160m": 1_840_000, "80m": 3_598_000, "60m": 5_357_000, "40m": 7_104_000,
        "30m": 10_147_600, "20m": 14_105_000, "17m": 18_105_000, "15m": 21_105_000,
        "12m": 24_925_000, "10m": 28_120_000, "6m": 50_620_000, "2m": 144_390_000, "70cm": 432_500_000,
    },
    "cw": {
        "160m": 1_820_000, "80m": 3_550_000, "60m": 5_357_000, "40m": 7_030_000,
        "30m": 10_116_000, "20m": 14_060_000, "17m": 18_085_000, "15m": 21_060_000,
        "12m": 24_906_000, "10m": 28_060_000, "6m": 50_090_000, "2m": 144_050_000, "70cm": 432_050_000,
    },
    "rtty": {
        "160m": 1_840_000, "80m": 3_585_000, "60m": 5_357_000, "40m": 7_080_000,
        "30m": 10_142_000, "20m": 14_085_000, "17m": 18_105_000, "15m": 21_085_000,
        "12m": 24_920_000, "10m": 28_085_000, "6m": 50_310_000, "2m": 144_160_000, "70cm": 432_160_000,
    },
}


def get_mode_band_freq(band_name: str, family: str, variant: str = "") -> float:
    v = (variant or "").upper()
    key = family
    if "FT2" in v:
        key = "ft2"
    elif "FT4" in v:
        key = "ft4"
    elif "JS8" in v:
        key = "js8"
    elif family == "ft8_js8":
        key = "ft8"
    elif family == "ft4_ft2":
        key = "ft4"
    elif family in ("vhf1200", "hf300", "pkt9600"):
        key = "packet"
    if key in MODE_BAND_FREQS and band_name in MODE_BAND_FREQS[key]:
        return float(MODE_BAND_FREQS[key][band_name])
    for name, _, _, default_hz in BAND_PLAN:
        if name == band_name:
            return float(default_hz)
    return 14_074_000.0


def get_ntp_offset_ms() -> float | None:
    """Query chronyc or timedatectl for current Linux NTP clock offset in milliseconds."""
    import re
    for cmd in (["chronyc", "tracking"], ["timedatectl", "timesync-status"]):
        if not shutil.which(cmd[0]):
            continue
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=1.0)
            if cmd[0] == "chronyc":
                m = re.search(r"System time\s*:\s*([0-9.]+)\s+seconds\s+(fast|slow)", out)
                if m:
                    val = float(m.group(1)) * 1000.0
                    return val if m.group(2) == "fast" else -val
            else:
                m = re.search(r"Offset:\s*([+-]?[0-9.]+)(ms|us|s)", out)
                if m:
                    val = float(m.group(1))
                    unit = m.group(2)
                    return val if unit == "ms" else (val / 1000.0 if unit == "us" else val * 1000.0)
        except Exception:
            pass
    return None

