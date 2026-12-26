import re
import socket
import threading

DX_SPOT_RE = re.compile(
    r"^DX\s+de\s+([A-Z0-9/-]+):\s+([0-9.]+)\s+([A-Z0-9/-]+)\s+(.*?)\s+(\d{4})Z",
    re.IGNORECASE,
)


def parse_dx_spot(line: str) -> dict | None:
    m = DX_SPOT_RE.match(line.strip())
    if not m:
        return None
    try:
        freq_hz = float(m.group(2)) * 1000.0
    except Exception:
        return None
    return {
        "spotter": m.group(1).upper(),
        "freq_hz": freq_hz,
        "call": m.group(3).upper(),
        "comment": m.group(4).strip(),
        "utc": m.group(5),
    }


class DXClusterClient:
    """Non-blocking Telnet DX Cluster client feeding live spots into the Band Map."""

    def __init__(self, on_spot, on_status):
        self.on_spot = on_spot
        self.on_status = on_status
        self.connected = False
        self._stop = threading.Event()
        self._sock: socket.socket | None = None

    def connect(self, host: str, port: int, callsign: str):
        self.disconnect()
        self._stop.clear()
        threading.Thread(target=self._run, args=(host.strip(), int(port), callsign.strip().upper()), daemon=True).start()

    def disconnect(self):
        self._stop.set()
        self.connected = False
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def _run(self, host: str, port: int, callsign: str):
        try:
            self.on_status(f"Connecting DX Cluster {host}:{port}...")
            sock = socket.create_connection((host, port), timeout=6.0)
            sock.settimeout(1.0)
            self._sock = sock
            self.connected = True
            self.on_status(f"DX Cluster connected ({host}:{port})")
            sent_login = False
            buf = ""
            while not self._stop.is_set():
                try:
                    data = sock.recv(2048)
                    if not data:
                        break
                    txt = data.decode("ascii", errors="ignore")
                    buf += txt
                    if not sent_login and ("login" in buf.lower() or "call" in buf.lower() or ">" in buf):
                        sock.sendall((callsign + "\r\n").encode("ascii"))
                        sent_login = True
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        spot = parse_dx_spot(line)
                        if spot:
                            self.on_spot(spot)
                except socket.timeout:
                    if not sent_login:
                        sock.sendall((callsign + "\r\n").encode("ascii"))
                        sent_login = True
        except Exception as e:
            self.on_status(f"DX Cluster error: {e}")
        finally:
            self.disconnect()
            self.on_status("DX Cluster disconnected.")
