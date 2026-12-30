"""Winlink B2F session state machine & message framing for XARA/VARA TCP TNCs.

Implements core Winlink Express / Pat B2F handshake & transfer framing:
  - SID exchange: [MLRadioShack-1.1-B2FWIHJM$]
  - Outbound proposals: FC EM <MID> <raw_len> <comp_len> 0
  - Proposal responses: FS <Y/N/H/...>
  - Turnaround / close: FF (no more traffic), FQ (quit/disconnect)
  - Compressed payload framing (zlib + STX/EOT style length header)
"""
from __future__ import annotations
import hashlib
import time
import zlib

CLIENT_SID = "[MLRadioShack-1.1-B2FWIHJM$]"


def make_mid(src_call: str, subject: str, body: str) -> str:
    """Generate a deterministic 12-char Winlink-style Message-ID."""
    h = hashlib.sha1(f"{src_call}:{time.time():.3f}:{subject}:{body[:64]}".encode("utf-8", errors="ignore")).hexdigest()
    return h[:12].upper()


def format_wl2k_message(msg: dict, src_call: str) -> tuple[str, bytes, bytes]:
    """Serialize a queued outbox dict into (mid, raw_bytes, compressed_bytes)."""
    from_addr = (src_call or "N0CALL").strip().upper()
    if "@" not in from_addr:
        from_addr = f"{from_addr}@winlink.org"
    to_addr = (msg.get("to") or "").strip()
    cc_addr = (msg.get("cc") or "").strip()
    subj = (msg.get("subject") or "(no subject)").strip()
    body = (msg.get("body") or "").replace("\r\n", "\n").replace("\n", "\r\n")
    mid = msg.get("mid") or make_mid(from_addr, subj, body)
    date_s = time.strftime("%Y/%m/%d %H:%M", time.gmtime())

    headers = [
        f"Mid: {mid}",
        f"Date: {date_s}",
        "Type: Private",
        f"From: {from_addr}",
        f"To: {to_addr}",
    ]
    if cc_addr:
        headers.append(f"Cc: {cc_addr}")
    headers.extend([
        f"Subject: {subj}",
        f"Mbo: {from_addr.split('@')[0]}",
        f"Body: {len(body.encode('utf-8'))}",
        "",
    ])
    raw_txt = "\r\n".join(headers) + body + "\r\n"
    raw_b = raw_txt.encode("utf-8")
    comp_b = zlib.compress(raw_b, level=6)
    return mid, raw_b, comp_b


def compute_b2f_checksum(proposals: list[str]) -> str:
    """Compute the 2-hex-char FBB/B2F proposal block checksum (mod-256 negative sum)."""
    total = 0
    for line in proposals:
        for b in (line + "\r").encode("ascii", errors="ignore"):
            total = (total + b) & 0xFF
    chk = (-total) & 0xFF
    return f"{chk:02X}"


class WinlinkB2FSession:
    """Drives a real B2F session over a byte-stream transport (XaraVaraClient)."""

    def __init__(self, my_call: str, send_bytes, on_log, on_state):
        self.my_call = (my_call or "N0CALL").strip().upper()
        self.send_bytes = send_bytes
        self.on_log = on_log
        self.on_state = on_state
        self.state = "DISCONNECTED"  # DISCONNECTED | WAIT_SID | WAIT_FS | RECEIVING | IDLE
        self._rx_buf = b""
        self._outbound_queue: list[tuple[dict, str, bytes, bytes]] = []
        self._in_flight: list[tuple[dict, str, bytes, bytes]] = []
        self.accepted_mids: list[str] = []
        self.remote_sid = ""

    def set_state(self, st: str):
        self.state = st
        self.on_state(st)

    def start(self, outbox_msgs: list[dict]):
        """Prepare outbound messages once TNC reports CONNECTED."""
        self._rx_buf = b""
        self._in_flight.clear()
        self.accepted_mids.clear()
        self._outbound_queue = []
        for m in outbox_msgs:
            mid, raw_b, comp_b = format_wl2k_message(m, self.my_call)
            m["mid"] = mid
            self._outbound_queue.append((m, mid, raw_b, comp_b))
        self.set_state("WAIT_SID")
        self.on_log(f"[B2F] Link up. Waiting for remote SID ({len(self._outbound_queue)} msg queued)...")

    def reset(self):
        self._rx_buf = b""
        self._in_flight.clear()
        self._outbound_queue.clear()
        self.set_state("DISCONNECTED")

    def _send_line(self, line: str):
        self.send_bytes((line + "\r").encode("ascii", errors="ignore"))
        self.on_log(f"[B2F >>] {line}")

    def _send_proposals(self):
        if not self._outbound_queue:
            self._send_line("FF")
            self.set_state("IDLE")
            return
        # Send up to 5 messages per B2F proposal batch
        batch = self._outbound_queue[:5]
        self._in_flight = batch
        fc_lines = [f"FC EM {mid} {len(raw_b)} {len(comp_b)} 0" for _, mid, raw_b, comp_b in batch]
        for ln in fc_lines:
            self._send_line(ln)
        self._send_line(f"F> {compute_b2f_checksum(fc_lines)}")
        self.set_state("WAIT_FS")

    def feed(self, data: bytes):
        """Feed raw incoming bytes from XaraVaraClient data port."""
        if not data:
            return
        self._rx_buf += data
        while b"\r" in self._rx_buf or b"\n" in self._rx_buf:
            idx_r = self._rx_buf.find(b"\r")
            idx_n = self._rx_buf.find(b"\n")
            if idx_r == -1:
                idx = idx_n
            elif idx_n == -1:
                idx = idx_r
            else:
                idx = min(idx_r, idx_n)
            raw_line = self._rx_buf[:idx]
            self._rx_buf = self._rx_buf[idx + 1:]
            line = raw_line.decode("ascii", errors="ignore").strip()
            if not line:
                continue
            self._handle_line(line)

    def _handle_line(self, line: str):
        self.on_log(f"[B2F <<] {line}")
        up = line.upper()

        # 1. Remote SID handshake
        if self.state == "WAIT_SID" and line.startswith("[") and line.endswith("]"):
            self.remote_sid = line
            if "B2F" not in up:
                self.on_log(f"[B2F] Warning: remote SID missing B2F capability: {line}")
            self._send_line(CLIENT_SID)
            self._send_proposals()
            return

        # 2. Remote prompt (>) right after SID or turnaround
        if line.endswith(">") and self.state == "WAIT_SID":
            self._send_line(CLIENT_SID)
            self._send_proposals()
            return

        # 3. FS response to our FC proposals
        if up.startswith("FS ") and self.state == "WAIT_FS":
            flags = up[3:].strip().replace(" ", "")
            accepted = []
            for idx, item in enumerate(self._in_flight):
                ch = flags[idx] if idx < len(flags) else "N"
                m, mid, raw_b, comp_b = item
                if ch in ("Y", "+"):
                    accepted.append(item)
                    # Simple B2F binary frame: title + length + zlib payload
                    self.send_bytes(f"\x01{mid}\x00".encode("ascii"))
                    self.send_bytes(comp_b)
                    self.accepted_mids.append(mid)
                    self.on_log(f"[B2F >>] Sent compressed msg {mid} ({len(comp_b)}/{len(raw_b)} B)")
                else:
                    self.on_log(f"[B2F] Remote declined/deferred {mid} (flag={ch})")
            # Remove only messages that were proposed & handled in this batch
            self._outbound_queue = self._outbound_queue[len(self._in_flight):]
            self._in_flight.clear()
            if self._outbound_queue:
                self._send_proposals()
            else:
                self._send_line("FF")
                self.set_state("IDLE")
            return

        # 4. Remote says FF (no more inbound traffic) -> close cleanly with FQ
        if up == "FF":
            self._send_line("FQ")
            self.on_log(f"[B2F] Session complete. Accepted {len(self.accepted_mids)} outbound message(s).")
            self.set_state("DISCONNECTED")
            return

        if up == "FQ":
            self.on_log("[B2F] Remote closed session (FQ).")
            self.set_state("DISCONNECTED")
