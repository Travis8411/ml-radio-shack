import csv
import datetime
import os
import re
from shack.rig_rotor import freq_to_band


def _adif_field(tag: str, val: str) -> str:
    val = str(val).strip()
    if not val:
        return ""
    return f"<{tag.upper()}:{len(val)}>{val} "


def map_adif_mode(profile_name: str, variant: str = "") -> tuple[str, str]:
    """Return (ADIF_MODE, ADIF_SUBMODE) checking explicit variant before profile name."""
    v = (variant or "").lower()
    p = (profile_name or "").lower()

    if "ft2" in v:
        return "MFSK", "FT2"
    if "ft4" in v:
        return "MFSK", "FT4"
    if "js8" in v:
        return "MFSK", "JS8"
    if "ft8" in v:
        return "FT8", ""
    if "wspr" in v:
        return "MFSK", "WSPR"
    if "msk144" in v:
        return "MSK144", ""
    if "jt65" in v:
        return "JT65", ""
    if "q65" in v:
        return "MFSK", "Q65"
    if "freedv" in v or "rade" in v:
        return "FREEDV", ""
    if "dmr" in v:
        return "DIGITALVOICE", "DMR"
    if "p25" in v:
        return "DIGITALVOICE", "P25"
    if "m17" in v:
        return "DIGITALVOICE", "M17"
    if "hell" in v:
        return "HELL", ""
    if "vara fm" in v:
        return "DYNAMIC", "VARA FM 1200"
    if "vara" in v:
        return "DYNAMIC", "VARA HF"
    if "ardop" in v:
        return "ARDOP", ""
    if any(t in v for t in ("packet", "aprs", "ax.25", "fx.25", "g3ruh", "il2p")):
        return "PKT", ""
    if "contestia" in v:
        return "CONTESTI", ""
    if "fsq" in v:
        return "MFSK", "FSQCALL"
    if "thor" in v:
        return "THOR", ""
    if "domino" in v:
        return "DOMINO", "DOMINOEX"
    if "qpsk" in v:
        return "PSK", "QPSK31" if "31" in v else "QPSK63"
    if "bpsk63" in v:
        return "PSK", "PSK63"
    if "bpsk125" in v:
        return "PSK", "PSK125"
    if "bpsk31" in v:
        return "PSK", "PSK31"
    if "rtty" in p:
        return "RTTY", ""
    if re.search(r"\bfm\b", v):
        return "FM", ""
    if re.search(r"\bam\b", v):
        return "AM", ""
    if "lsb" in v:
        return "SSB", "LSB"
    if "usb" in v or "essb" in v:
        return "SSB", "USB"

    if "ft4" in p:
        return "MFSK", "FT4"
    if "ft8" in p:
        return "FT8", ""
    if "js8" in p:
        return "MFSK", "JS8"
    if "wspr" in p:
        return "MFSK", "WSPR"
    if "msk144" in p:
        return "MSK144", ""
    if "jt65" in p:
        return "JT65", ""
    if "q65" in p:
        return "MFSK", "Q65"
    if "freedv" in p:
        return "FREEDV", ""
    if p == "dmr" or "dmr" in p:
        return "DIGITALVOICE", "DMR"
    if p == "p25" or "p25" in p:
        return "DIGITALVOICE", "P25"
    if p == "m17" or "m17" in p:
        return "DIGITALVOICE", "M17"
    if "hell" in p:
        return "HELL", ""
    if "cw" in p:
        return "CW", ""
    if "rtty" in p:
        return "RTTY", ""
    if "psk" in p:
        return "PSK", "PSK31"
    if "olivia" in p:
        return "OLIVIA", ""
    if "mt63" in p:
        return "MT63", ""
    if "mfsk" in p:
        return "MFSK", "MFSK16"
    if "domino" in p or "thor" in p or "ifk" in p:
        return "DOMINO", "DOMINOEX"
    if "sstv" in p:
        return "SSTV", ""
    if "wefax" in p:
        return "FAX", ""
    if "winlink" in p:
        return "DYNAMIC", "VARA HF"
    if any(t in p for t in ("packet", "1200", "300", "9600")):
        return "PKT", ""
    if "ssb" in p or "voice" in p:
        return "SSB", "USB"
    return "DATA", ""


class ADIFLogger:
    """QLog/WSJT-X compatible ADIF 3.1.4 logbook with dupe detection & CSV export."""

    FIELD_RE = re.compile(r"<([A-Za-z0-9_]+):(\d+)(?::[A-Za-z])?>", re.IGNORECASE)

    def __init__(self, path: str = "shack_log.adi"):
        self.path = path
        self.records: list[dict[str, str]] = []
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            with open(self.path, "w", encoding="utf-8") as f:
                f.write("ADIF Export from ML Radio Shack Console\n<ADIF_VER:5>3.1.4\n<PROGRAMID:19>MLRadioShackConsole\n<EOH>\n")
            return
        with open(self.path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
        body = raw.split("<EOH>", 1)[-1] if "<EOH>" in raw.upper() else raw
        for chunk in re.split(r"<EOR>", body, flags=re.IGNORECASE):
            rec = {}
            idx = 0
            for m in self.FIELD_RE.finditer(chunk):
                tag = m.group(1).upper()
                length = int(m.group(2))
                start = m.end()
                rec[tag] = chunk[start:start + length].strip()
                idx = start + length
            if "CALL" in rec:
                self.records.append(rec)

    def is_dupe(self, call: str, band: str, mode: str) -> bool:
        c = call.strip().upper()
        b = band.strip().lower()
        m = mode.strip().upper()
        for r in self.records:
            if r.get("CALL", "").upper() == c and r.get("BAND", "").lower() == b and r.get("MODE", "").upper() == m:
                return True
        return False

    def log_qso(
        self,
        call: str,
        freq_hz: float,
        profile_name: str,
        variant: str = "",
        rst_sent: str = "599",
        rst_rcvd: str = "599",
        grid: str = "",
        name: str = "",
        notes: str = "",
        my_call: str = "N0CALL",
        my_grid: str = "EL96",
        tx_pwr: str = "50",
        sig: str = "",
        sig_info: str = "",
        my_sig: str = "",
        my_sig_info: str = "",
        utc_override: datetime.datetime | None = None,
    ) -> dict[str, str]:
        now = utc_override or datetime.datetime.now(datetime.timezone.utc)
        adif_mode, adif_sub = map_adif_mode(profile_name, variant)
        band = freq_to_band(freq_hz)
        rec = {
            "CALL": call.strip().upper(),
            "QSO_DATE": now.strftime("%Y%m%d"),
            "TIME_ON": now.strftime("%H%M%S"),
            "FREQ": f"{freq_hz / 1e6:.6f}",
            "BAND": band,
            "MODE": adif_mode,
            "SUBMODE": adif_sub,
            "RST_SENT": rst_sent.strip(),
            "RST_RCVD": rst_rcvd.strip(),
            "GRIDSQUARE": grid.strip().upper(),
            "NAME": name.strip(),
            "COMMENT": notes.strip(),
            "STATION_CALLSIGN": my_call.strip().upper(),
            "MY_GRIDSQUARE": my_grid.strip().upper(),
            "TX_PWR": tx_pwr.strip(),
            "SIG": sig.strip().upper(),
            "SIG_INFO": sig_info.strip().upper(),
            "MY_SIG": my_sig.strip().upper(),
            "MY_SIG_INFO": my_sig_info.strip().upper(),
        }
        line = "".join(_adif_field(k, v) for k, v in rec.items()) + "<EOR>\n"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line)
        self.records.append(rec)
        return rec

    def export_csv(self, csv_path: str = "shack_log.csv") -> str:
        cols = ["QSO_DATE", "TIME_ON", "CALL", "BAND", "FREQ", "MODE", "SUBMODE", "RST_SENT", "RST_RCVD", "GRIDSQUARE", "NAME", "COMMENT"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in self.records:
                w.writerow(r)
        return csv_path
