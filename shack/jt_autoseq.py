"""WSJT-X-style Auto-Seq state machine for FT8, FT4, FT2, JT65, Q65, and MSK144."""
from __future__ import annotations
import re

STAGES = ("CQ", "REPLY", "RPT", "RRPT", "RR73", "73")
_RPT_RE = re.compile(r"(?<!\S)(R?[+-]\d{2})(?!\S)")
_GRID_RE = re.compile(r"\b([A-R]{2}[0-9]{2})\b", re.IGNORECASE)


class JTAutoSeq:
    """Tracks a single weak-signal QSO through TX1..TX6 with exact slot parity."""

    def __init__(self, my_call: str = "N0CALL", my_grid: str = "EL96"):
        self.my_call = (my_call or "N0CALL").strip().upper()
        self.my_grid = (my_grid or "EL96").strip().upper()[:4]
        self.dx_call = ""
        self.dx_grid = ""
        self.dx_rpt_rx = "-08"   # SNR we heard DX at
        self.dx_rpt_tx = ""      # SNR DX gave us
        self.stage = "CQ"        # TX6=CQ, TX1=REPLY, TX2=RPT, TX3=RRPT, TX4=RR73, TX5=73
        self.tx_even = True
        self.enable_tx = False
        self.auto_seq = True
        self.qso_complete = False
        self.last_tx_slot: int | None = None

    def set_identity(self, my_call: str, my_grid: str):
        self.my_call = (my_call or "N0CALL").strip().upper()
        self.my_grid = (my_grid or "EL96").strip().upper()[:4]

    def reset_cq(self):
        self.dx_call = ""
        self.dx_grid = ""
        self.dx_rpt_tx = ""
        self.stage = "CQ"
        self.qso_complete = False

    def call_station(self, dx_call: str, dx_grid: str = "", rx_snr: int = -8, rx_was_even: bool | None = None):
        """Initiate a QSO with a decoded station and automatically pick opposite slot parity."""
        self.dx_call = (dx_call or "").strip().upper()
        self.dx_grid = (dx_grid or "").strip().upper()[:4]
        self.dx_rpt_rx = f"{int(rx_snr):+03d}"
        self.dx_rpt_tx = ""
        self.qso_complete = False
        self.stage = "REPLY"
        if rx_was_even is not None:
            self.tx_even = not bool(rx_was_even)

    def build_message(self, mode_prefix: str = "", exchange_override: str = "") -> str:
        me = self.my_call or "N0CALL"
        ex = (exchange_override or self.my_grid or "EL96").strip().upper()
        st = self.stage.upper()
        if st == "CQ":
            pfx = f"{mode_prefix.strip()} " if mode_prefix.strip() else ""
            return f"CQ {pfx}{me} {ex}"
        dx = self.dx_call or "<DXCALL>"
        if st == "REPLY":
            return f"{dx} {me} {ex}"
        if st == "RPT":
            return f"{dx} {me} {self.dx_rpt_rx}"
        if st == "RRPT":
            return f"{dx} {me} R{self.dx_rpt_rx}"
        if st == "RR73":
            return f"{dx} {me} RR73"
        return f"{dx} {me} 73"

    def process_rx(self, msg: str, snr: int = -8, rx_was_even: bool | None = None) -> tuple[bool, str | None]:
        """Process a decoded weak-signal message.

        Returns (log_qso_now, next_tx_stage_or_None).
        """
        if not self.auto_seq:
            return False, None
        toks = (msg or "").strip().upper().split()
        if len(toks) < 2:
            return False, None

        # Only react to messages addressed to us (or from our active DX partner)
        to_call = toks[0]
        from_call = toks[1]
        if to_call != self.my_call:
            return False, None

        # If calling CQ and someone answers us, lock onto them on the opposite slot
        if not self.dx_call or self.stage == "CQ":
            self.dx_call = from_call
            self.dx_rpt_rx = f"{int(snr):+03d}"
            self.qso_complete = False
            if rx_was_even is not None:
                self.tx_even = not bool(rx_was_even)
        elif from_call != self.dx_call:
            return False, None

        payload = " ".join(toks[2:])
        if "RR73" in payload or "RRR" in payload:
            self.stage = "73"
            self.qso_complete = True
            self.enable_tx = False
            return True, "73"

        if "73" in toks[2:]:
            self.qso_complete = True
            self.enable_tx = False
            return True, None

        m_rpt = _RPT_RE.search(payload)
        if m_rpt:
            tok = m_rpt.group(1)
            if tok.startswith("R"):
                # They sent R-xx -> reply with RR73
                self.dx_rpt_tx = tok[1:]
                self.stage = "RR73"
                return False, "RR73"
            else:
                # They sent -xx -> reply with R+our_rx_snr
                self.dx_rpt_tx = tok
                self.dx_rpt_rx = f"{int(snr):+03d}"
                self.stage = "RRPT"
                return False, "RRPT"

        m_grid = _GRID_RE.search(payload)
        if m_grid:
            self.dx_grid = m_grid.group(1).upper()
            self.dx_rpt_rx = f"{int(snr):+03d}"
            self.stage = "RPT"
            return False, "RPT"

        return False, None

    def should_tx_now(self, utc_now: float, cycle_sec: float, max_late_sec: float = 0.65) -> tuple[bool, int]:
        """Strict UTC boundary gate: returns (fire_now, current_slot_index)."""
        if not self.enable_tx or cycle_sec <= 0.0:
            return False, -1
        slot = int(utc_now // cycle_sec)
        rem = utc_now % cycle_sec
        if (slot % 2 == 0) != bool(self.tx_even):
            return False, slot
        if rem > max_late_sec:
            return False, slot
        if self.last_tx_slot == slot:
            return False, slot
        self.last_tx_slot = slot
        return True, slot
