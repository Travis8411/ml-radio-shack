import socket
import threading
import time


class XaraVaraClient:
    """TCP TNC client compatible with XARA (xara-streisand / opennmsmodem) and VARA HF/FM.

    Command port (default 8300): CR-terminated control commands & link status lines.
    Data port    (default 8301): Raw bidirectional link payload bytes.
    """

    def __init__(self, on_status, on_data):
        self.on_status = on_status
        self.on_data = on_data
        self.host = "127.0.0.1"
        self.cmd_port = 8300
        self.data_port = 8301
        self.connected_tnc = False
        self.link_state = "DISCONNECTED"
        self.modem_version = ""
        self._cmd_sock: socket.socket | None = None
        self._data_sock: socket.socket | None = None
        self._stop = threading.Event()

    def connect_tnc(self, host: str = "127.0.0.1", cmd_port: int = 8300, my_call: str = "N0CALL", bw: str = "2300") -> tuple[bool, str]:
        self.disconnect_tnc()
        self.host = host.strip() or "127.0.0.1"
        self.cmd_port = int(cmd_port)
        self.data_port = self.cmd_port + 1
        self._stop.clear()
        try:
            cs = socket.create_connection((self.host, self.cmd_port), timeout=2.5)
            cs.settimeout(0.5)
            ds = socket.create_connection((self.host, self.data_port), timeout=2.5)
            ds.settimeout(0.5)
            self._cmd_sock = cs
            self._data_sock = ds
            self.connected_tnc = True
        except Exception as e:
            self.disconnect_tnc()
            return False, f"XARA/VARA TNC unreachable at {self.host}:{self.cmd_port}/{self.data_port} ({e})"

        threading.Thread(target=self._cmd_reader, daemon=True).start()
        threading.Thread(target=self._data_reader, daemon=True).start()

        self.send_cmd("VERSION")
        self.send_cmd(f"MYCALL {my_call.strip().upper()}")
        if bw in ("500", "2300", "2750"):
            self.send_cmd(f"BW{bw}")
        self.send_cmd("COMPRESSION TEXT")
        self.send_cmd("LISTEN ON")
        return True, f"Connected to XARA/VARA TNC ({self.host}:{self.cmd_port}/{self.data_port})"

    def disconnect_tnc(self):
        self._stop.set()
        self.connected_tnc = False
        self.link_state = "DISCONNECTED"
        for s in (self._cmd_sock, self._data_sock):
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
        self._cmd_sock = None
        self._data_sock = None

    def send_cmd(self, cmd: str):
        if self._cmd_sock is None or not self.connected_tnc:
            return
        try:
            self._cmd_sock.sendall((cmd.strip() + "\r").encode("ascii", errors="ignore"))
        except Exception as e:
            self.on_status(f"TNC cmd error: {e}")

    def send_bytes(self, payload: bytes):
        if self._data_sock is None or not self.connected_tnc:
            return
        try:
            self._data_sock.sendall(payload)
        except Exception as e:
            self.on_status(f"TNC data TX error: {e}")

    def ping(self, target_call: str):
        self.send_cmd(f"PING {target_call.strip().upper()}")

    def dial(self, my_call: str, target_call: str):
        self.link_state = "CALLING"
        self.send_cmd(f"CONNECT {my_call.strip().upper()} {target_call.strip().upper()}")

    def hangup(self):
        self.send_cmd("DISCONNECT")

    def abort(self):
        self.send_cmd("ABORT")

    def _cmd_reader(self):
        buf = ""
        while not self._stop.is_set() and self._cmd_sock is not None:
            try:
                raw = self._cmd_sock.recv(2048)
                if not raw:
                    break
                buf += raw.decode("ascii", errors="ignore").replace("\n", "\r")
                while "\r" in buf:
                    line, buf = buf.split("\r", 1)
                    line = line.strip()
                    if not line:
                        continue
                    up = line.upper()
                    if up.startswith("VERSION "):
                        self.modem_version = line[8:].strip()
                    elif up.startswith("CONNECTED "):
                        self.link_state = "CONNECTED"
                    elif up.startswith("DISCONNECTED"):
                        self.link_state = "DISCONNECTED"
                    elif up.startswith("IAMALIVE"):
                        continue
                    self.on_status(f"[TNC] {line}")
            except socket.timeout:
                continue
            except Exception:
                break
        self.connected_tnc = False
        self.link_state = "DISCONNECTED"

    def _data_reader(self):
        while not self._stop.is_set() and self._data_sock is not None:
            try:
                raw = self._data_sock.recv(4096)
                if not raw:
                    break
                self.on_data(raw)
            except socket.timeout:
                continue
            except Exception:
                break
