import json
import socket
import threading
import time
import urllib.parse
import urllib.request


def latlon_to_grid(lat: float, lon: float, precision: int = 6) -> str:
    """Convert decimal (lat, lon) to 4-, 6-, or 8-char Maidenhead grid locator."""
    lat = max(-89.99999, min(89.99999, float(lat)))
    lon = ((float(lon) + 180.0) % 360.0) - 180.0
    adj_lon = lon + 180.0
    adj_lat = lat + 90.0

    f_lon = chr(ord("A") + max(0, min(17, int(adj_lon // 20.0))))
    f_lat = chr(ord("A") + max(0, min(17, int(adj_lat // 10.0))))
    s_lon = str(max(0, min(9, int((adj_lon % 20.0) // 2.0))))
    s_lat = str(max(0, min(9, int((adj_lat % 10.0) // 1.0))))
    if precision < 6:
        return f"{f_lon}{f_lat}{s_lon}{s_lat}"

    rem_lon = adj_lon % 2.0
    rem_lat = adj_lat % 1.0
    ss_lon_f = (rem_lon / 2.0) * 24.0
    ss_lat_f = rem_lat * 24.0
    ss_lon_i = max(0, min(23, int(ss_lon_f)))
    ss_lat_i = max(0, min(23, int(ss_lat_f)))
    base = f"{f_lon}{f_lat}{s_lon}{s_lat}{chr(ord('A') + ss_lon_i)}{chr(ord('A') + ss_lat_i)}"
    if precision < 8:
        return base

    ex_lon = max(0, min(9, int((ss_lon_f - ss_lon_i) * 10.0)))
    ex_lat = max(0, min(9, int((ss_lat_f - ss_lat_i) * 10.0)))
    return f"{base}{ex_lon}{ex_lat}"


def geocode_place_nominatim(query: str) -> tuple[float, float, str] | None:
    q = query.strip()
    if not q:
        return None
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode({"q": q, "format": "json", "limit": 1})
    req = urllib.request.Request(url, headers={"User-Agent": "MLRadioShackConsole/1.1"})
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        if data:
            return float(data[0]["lat"]), float(data[0]["lon"]), str(data[0].get("display_name", q))
    except Exception:
        pass
    return None


def poll_gpsd_once(host: str = "127.0.0.1", port: int = 2947, timeout: float = 2.5) -> dict | None:
    try:
        with socket.create_connection((host.strip(), int(port)), timeout=timeout) as s:
            s.settimeout(timeout)
            s.sendall(b'?WATCH={"enable":true,"json":true};\n')
            deadline = time.time() + timeout
            buf = ""
            while time.time() < deadline:
                chunk = s.recv(4096)
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="ignore")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if obj.get("class") == "TPV" and int(obj.get("mode", 0)) >= 2 and "lat" in obj and "lon" in obj:
                        lat = float(obj["lat"])
                        lon = float(obj["lon"])
                        return {
                            "lat": lat,
                            "lon": lon,
                            "alt_m": float(obj.get("altMSL", obj.get("alt", 0.0)) or 0.0),
                            "mode": int(obj.get("mode", 2)),
                            "grid": latlon_to_grid(lat, lon, 6),
                            "time": str(obj.get("time", "")),
                        }
    except Exception:
        return None
    return None


class GPSDPoller:
    def __init__(self, on_fix, on_status=None):
        self.on_fix = on_fix
        self.on_status = on_status or (lambda _m: None)
        self.enabled = False
        self.host = "127.0.0.1"
        self.port = 2947
        self.interval_s = 10.0
        self.last_fix: dict | None = None
        self._stop = threading.Event()

    def configure(self, enabled: bool, host: str = "127.0.0.1", port: int = 2947, interval_s: float = 10.0):
        self.host = host.strip() or "127.0.0.1"
        self.port = int(port)
        self.interval_s = max(2.0, float(interval_s))
        if enabled and not self.enabled:
            self.enabled = True
            self._stop.clear()
            threading.Thread(target=self._loop, daemon=True).start()
        elif not enabled and self.enabled:
            self.stop()

    def stop(self):
        self.enabled = False
        self._stop.set()

    def _loop(self):
        while self.enabled and not self._stop.is_set():
            fix = poll_gpsd_once(self.host, self.port, timeout=2.5)
            if fix is not None:
                self.last_fix = fix
                self.on_fix(fix)
            else:
                self.on_status(f"gpsd waiting ({self.host}:{self.port})")
            self._stop.wait(self.interval_s)
