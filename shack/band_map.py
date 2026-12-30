import tkinter as tk
from tkinter import ttk
from shack.theme import PALETTE
from shack.rig_rotor import BAND_PLAN, freq_to_band

# US FCC Amateur Band Sub-Segments: (start_hz, end_hz, kind, label)
BAND_SEGMENTS = {
    "160m": [(1_800_000, 1_845_000, "DATA", "CW/Data"), (1_845_000, 2_000_000, "PHONE", "CW/Phone")],
    "80m":  [(3_500_000, 3_600_000, "DATA", "CW/Data"), (3_600_000, 4_000_000, "PHONE", "Phone/Image")],
    "60m":  [(5_330_500, 5_405_000, "PHONE", "5 Channels (USB/CW/Data)")],
    "40m":  [(7_000_000, 7_125_000, "DATA", "CW/Data"), (7_125_000, 7_300_000, "PHONE", "Phone/Image")],
    "30m":  [(10_100_000, 10_150_000, "DATA", "CW/Data Only (200W)")],
    "20m":  [(14_000_000, 14_150_000, "DATA", "CW/Data"), (14_150_000, 14_350_000, "PHONE", "Phone/Image")],
    "17m":  [(18_068_000, 18_110_000, "DATA", "CW/Data"), (18_110_000, 18_168_000, "PHONE", "Phone/Image")],
    "15m":  [(21_000_000, 21_200_000, "DATA", "CW/Data"), (21_200_000, 21_450_000, "PHONE", "Phone/Image")],
    "12m":  [(24_890_000, 24_930_000, "DATA", "CW/Data"), (24_930_000, 24_990_000, "PHONE", "Phone/Image")],
    "10m":  [(28_000_000, 28_300_000, "DATA", "CW/Data"), (28_300_000, 29_000_000, "PHONE", "SSB/Image"), (29_000_000, 29_700_000, "FM", "AM/FM/Sat")],
    "6m":   [(50_000_000, 50_100_000, "CW", "CW"), (50_100_000, 50_350_000, "DATA", "SSB/Weak-Sig"), (50_350_000, 54_000_000, "FM", "FM/Rpt/Digital")],
    "2m":   [(144_000_000, 144_275_000, "DATA", "Weak-Sig/CW/SSB"), (144_275_000, 144_500_000, "FM", "APRS/Pkt/Beacons"), (144_500_000, 148_000_000, "FM", "FM Simplex/Rpt/Sat")],
    "70cm": [(420_000_000, 432_000_000, "FM", "ATV/Links"), (432_000_000, 433_000_000, "DATA", "Weak-Sig/CW/SSB"), (433_000_000, 450_000_000, "FM", "Sat/FM/Rpt")],
}

SEG_COLORS = {
    "CW": "#2b4a6f",
    "DATA": "#224a42",
    "PHONE": "#4e3c24",
    "FM": "#3b2c4e",
}

# Standard calling dial frequencies (Hz) per mode key and band
CALLING_FREQS: dict[str, dict[str, int]] = {
    "ft8": {
        "160m": 1_840_000, "80m": 3_573_000, "60m": 5_357_000, "40m": 7_074_000,
        "30m": 10_136_000, "20m": 14_074_000, "17m": 18_100_000, "15m": 21_074_000,
        "12m": 24_915_000, "10m": 28_074_000, "6m": 50_313_000, "2m": 144_174_000, "70cm": 432_174_000,
    },
    "ft4": {
        "80m": 3_575_500, "40m": 7_047_500, "30m": 10_140_000, "20m": 14_080_000,
        "17m": 18_104_000, "15m": 21_140_000, "12m": 24_919_000, "10m": 28_180_000,
        "6m": 50_318_000, "2m": 144_170_000, "70cm": 432_170_000,
    },
    "ft2": {
        "160m": 1_843_000, "80m": 3_578_000, "60m": 5_360_000, "40m": 7_052_000,
        "30m": 10_144_000, "20m": 14_084_000, "17m": 18_108_000, "15m": 21_144_000,
        "12m": 24_922_000, "10m": 28_184_000, "6m": 50_322_000, "2m": 144_178_000, "70cm": 432_178_000,
    },
    "js8": {
        "160m": 1_842_000, "80m": 3_578_000, "60m": 5_357_000, "40m": 7_078_000,
        "30m": 10_130_000, "20m": 14_078_000, "17m": 18_104_000, "15m": 21_078_000,
        "12m": 24_922_000, "10m": 28_078_000, "6m": 50_318_000, "2m": 144_178_000,
    },
    "wspr": {
        "160m": 1_836_600, "80m": 3_568_600, "60m": 5_287_200, "40m": 7_038_600,
        "30m": 10_138_700, "20m": 14_095_600, "17m": 18_104_600, "15m": 21_094_600,
        "12m": 24_924_600, "10m": 28_124_600, "6m": 50_293_000, "2m": 144_489_000, "70cm": 432_300_000,
    },
    "jt65": {
        "160m": 1_838_000, "80m": 3_576_000, "40m": 7_076_000, "30m": 10_139_000,
        "20m": 14_076_000, "17m": 18_102_000, "15m": 21_076_000, "12m": 24_917_000,
        "10m": 28_076_000, "6m": 50_276_000, "2m": 144_120_000, "70cm": 432_065_000,
    },
    "q65": {
        "6m": 50_275_000, "2m": 144_170_000, "70cm": 432_065_000, "10m": 28_078_000,
    },
    # Common US digital-voice simplex presets; verify local band plan & repeater pairs.
    "dmr": {
        "6m": 51_500_000, "2m": 145_790_000, "70cm": 441_000_000,
    },
    "p25": {
        "6m": 52_540_000, "2m": 146_580_000, "70cm": 446_075_000,
    },
    "m17": {
        "6m": 52_550_000, "2m": 145_687_500, "70cm": 433_475_000,
    },
    "freedv": {
        "80m": 3_803_000, "40m": 7_197_000, "20m": 14_236_000, "17m": 18_136_000,
        "15m": 21_313_000, "12m": 24_950_000, "10m": 28_330_000, "6m": 50_135_000, "2m": 144_215_000,
    },
    "msk144": {
        "10m": 28_145_000, "6m": 50_260_000, "2m": 144_150_000, "70cm": 432_150_000,
    },
    "cw": {
        "160m": 1_820_000, "80m": 3_550_000, "60m": 5_357_000, "40m": 7_030_000,
        "30m": 10_116_000, "20m": 14_060_000, "17m": 18_085_000, "15m": 21_060_000,
        "12m": 24_906_000, "10m": 28_060_000, "6m": 50_090_000, "2m": 144_100_000, "70cm": 432_100_000,
    },
    "rtty": {
        "160m": 1_838_000, "80m": 3_590_000, "40m": 7_080_000, "30m": 10_142_000,
        "20m": 14_083_000, "17m": 18_106_000, "15m": 21_080_000, "12m": 24_920_000,
        "10m": 28_080_000, "6m": 50_305_000,
    },
    "psk31": {
        "160m": 1_838_000, "80m": 3_580_000, "60m": 5_357_000, "40m": 7_070_000,
        "30m": 10_141_000, "20m": 14_070_000, "17m": 18_103_000, "15m": 21_070_000,
        "12m": 24_920_000, "10m": 28_120_000, "6m": 50_290_000, "2m": 144_144_000,
    },
    "olivia": {
        "80m": 3_583_000, "40m": 7_072_000, "30m": 10_142_500, "20m": 14_072_500,
        "17m": 18_102_500, "15m": 21_072_500, "12m": 24_922_500, "10m": 28_122_500,
    },
    "contestia": {
        "80m": 3_583_500, "40m": 7_073_000, "30m": 10_143_000, "20m": 14_073_000,
        "15m": 21_073_000, "10m": 28_123_000,
    },
    "mt63": {
        "80m": 3_582_000, "40m": 7_068_000, "20m": 14_068_000, "15m": 21_068_000,
        "10m": 28_068_000, "2m": 145_050_000, "70cm": 446_050_000,
    },
    "ifk": {
        "80m": 3_583_000, "40m": 7_070_000, "30m": 10_142_000, "20m": 14_070_000,
        "17m": 18_102_000, "15m": 21_070_000, "10m": 28_120_000,
    },
    "fsq": {
        "80m": 3_594_000, "40m": 7_104_000, "30m": 10_144_000, "20m": 14_104_000,
        "15m": 21_104_000, "10m": 28_104_000,
    },
    "mfsk16": {
        "80m": 3_580_000, "40m": 7_070_000, "30m": 10_141_000, "20m": 14_080_000,
        "17m": 18_105_000, "15m": 21_080_000, "10m": 28_080_000,
    },
    "hell": {
        "160m": 1_838_000, "80m": 3_584_000, "40m": 7_084_000, "30m": 10_139_000,
        "20m": 14_063_000, "17m": 18_106_000, "15m": 21_063_000, "12m": 24_920_000,
        "10m": 28_063_000, "6m": 50_290_000,
    },
    "winlink": {
        "80m": 3_595_000, "40m": 7_102_000, "30m": 10_145_000, "20m": 14_109_000,
        "17m": 18_108_000, "15m": 21_109_000, "10m": 28_109_000, "2m": 145_050_000, "70cm": 432_500_000,
    },
    "sstv": {
        "80m": 3_845_000, "40m": 7_171_000, "20m": 14_230_000, "15m": 21_340_000,
        "10m": 28_680_000, "6m": 50_950_000, "2m": 145_500_000, "70cm": 433_400_000,
    },
    "wefax": {
        # Standard HF Marine WEFAX RX channels (USB dial = carrier - 1.9 kHz)
        "80m": 4_233_100, "40m": 6_338_600, "30m": 9_108_100, "20m": 12_784_100, "17m": 17_144_500,
    },
    "hf300": {
        "80m": 3_598_000, "40m": 7_104_000, "30m": 10_147_600, "20m": 14_105_000,
        "17m": 18_105_000, "15m": 21_105_000, "10m": 28_120_000,
    },
    "vhf1200": {
        "10m": 29_250_000, "6m": 50_620_000, "2m": 144_390_000, "70cm": 445_925_000,
    },
    "pkt9600": {
        "2m": 145_070_000, "70cm": 440_800_000,
    },
    "ssb_voice": {
        "160m": 1_900_000, "80m": 3_900_000, "60m": 5_357_000, "40m": 7_200_000,
        "20m": 14_300_000, "17m": 18_130_000, "15m": 21_300_000, "12m": 24_950_000,
        "10m": 28_400_000, "6m": 50_125_000, "2m": 144_200_000, "70cm": 432_100_000,
    },
    "fm_voice": {
        "10m": 29_600_000, "6m": 52_525_000, "2m": 146_520_000, "70cm": 446_000_000,
    },
    "am_voice": {
        "160m": 1_885_000, "80m": 3_885_000, "40m": 7_290_000, "20m": 14_286_000, "10m": 29_000_000,
    },
}

DEFAULT_BAND_FOR_MODE = {
    "vhf1200": "2m",
    "pkt9600": "70cm",
    "msk144": "6m",
    "q65": "6m",
    "freedv": "20m",
    "dmr": "70cm",
    "p25": "2m",
    "m17": "70cm",
    "jt65": "20m",
    "fm_voice": "2m",
    "hf300": "30m",
    "wefax": "20m",
}


def resolve_calling_key(family: str, variant: str = "") -> str:
    v = (variant or "").upper()
    if "JT65" in v or family == "jt65":
        return "jt65"
    if "Q65" in v or family == "q65":
        return "q65"
    if "FREEDV" in v or "RADE" in v or family == "freedv":
        return "freedv"
    if "DMR" in v or family == "dmr":
        return "dmr"
    if "P25" in v or family == "p25":
        return "p25"
    if "M17" in v or family == "m17":
        return "m17"
    if "FT2" in v:
        return "ft2"
    if "FT4" in v:
        return "ft4"
    if "JS8" in v:
        return "js8"
    if family == "ft8_js8":
        return "ft8"
    if family == "ft4_ft2":
        return "ft4"
    if "CONTESTIA" in v:
        return "contestia"
    if "FSQ" in v:
        return "fsq"
    if family == "ssb_voice":
        if "FM" in v:
            return "fm_voice"
        if "AM" in v:
            return "am_voice"
        return "ssb_voice"
    return family


def get_calling_freq(band_name: str, family: str, variant: str = "", fallback_any_band: bool = False) -> float | None:
    """Return the exact calling frequency in Hz for (band, mode), or None if no calling freq exists on that band."""
    key = resolve_calling_key(family, variant)
    tbl = CALLING_FREQS.get(key, {})
    if band_name in tbl:
        return float(tbl[band_name])
    if fallback_any_band and tbl:
        pref = DEFAULT_BAND_FOR_MODE.get(key)
        if pref and pref in tbl:
            return float(tbl[pref])
        if "20m" in tbl:
            return float(tbl["20m"])
        return float(next(iter(tbl.values())))
    return None


def recommended_rig_mode(freq_hz: float, family: str, variant: str = "") -> str:
    key = resolve_calling_key(family, variant)
    v = (variant or "").upper()
    if key == "cw":
        return "CW"
    if key in ("fm_voice", "vhf1200", "pkt9600", "dmr", "p25", "m17") or ("VARA FM" in v):
        return "FM"
    if key == "am_voice":
        return "AM"
    if key == "ssb_voice":
        if "LSB" in v:
            return "LSB"
        if "USB" in v:
            return "USB"
        return "LSB" if freq_hz < 10_000_000 and not (5_300_000 <= freq_hz <= 5_410_000) else "USB"
    if key == "sstv" and freq_hz < 10_000_000:
        return "LSB"
    return "USB"


def get_band_calling_directory(band_name: str) -> list[tuple[str, float, str]]:
    """Return sorted list of (mode_label, freq_hz, rig_mode) for all modes active on band_name."""
    labels = {
        "cw": "CW", "rtty": "RTTY", "psk31": "PSK31", "olivia": "Olivia", "contestia": "Contestia",
        "mt63": "MT63", "ifk": "DominoEX/THOR", "fsq": "FSQ", "mfsk16": "MFSK16", "hell": "Hellschreiber",
        "winlink": "Winlink", "sstv": "SSTV", "wefax": "WEFAX (RX)", "hf300": "HF Packet 300",
        "vhf1200": "VHF APRS/Pkt 1200", "pkt9600": "UHF Packet 9600", "ft8": "FT8", "ft4": "FT4",
        "ft2": "FT2", "js8": "JS8Call", "wspr": "WSPR", "msk144": "MSK144",
        "ssb_voice": "SSB Voice", "fm_voice": "FM Simplex", "am_voice": "AM Voice",
    }
    rows = []
    for key, tbl in CALLING_FREQS.items():
        if band_name in tbl:
            hz = float(tbl[band_name])
            rows.append((labels.get(key, key.upper()), hz, recommended_rig_mode(hz, key)))
    rows.sort(key=lambda r: r[1])
    return rows


class BandMapWidget(ttk.Frame):
    """Interactive visual Band Plan + live VFO & heard-spot Band Map."""

    def __init__(self, parent, on_qsy_cb):
        super().__init__(parent, style="Card.TFrame", padding=6)
        self.on_qsy_cb = on_qsy_cb
        self.band = "20m"
        self.vfo_hz = 14_074_000.0
        self.spots: list[tuple[float, str]] = []

        top = ttk.Frame(self, style="Card.TFrame")
        top.pack(fill="x", pady=(0, 4))
        self.band_lbl = ttk.Label(top, text="Band Plan: 20m (14.000 – 14.350 MHz)", style="Card.TLabel", foreground=PALETTE["amber"], font=("Monospace", 9, "bold"))
        self.band_lbl.pack(side="left")

        self.canvas = tk.Canvas(self, height=104, bg=PALETTE["input"], highlightthickness=1, highlightbackground=PALETTE["border"], cursor="hand2")
        self.canvas.pack(fill="x", pady=(0, 6))
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        ttk.Label(self, text="Band Calling Frequencies (double-click to QSY):", style="Muted.TLabel").pack(anchor="w", pady=(0, 3))
        self.tree = ttk.Treeview(self, columns=("freq", "mode", "rig"), show="headings", height=13)
        self.tree.heading("freq", text="Dial MHz")
        self.tree.heading("mode", text="Mode / Activity")
        self.tree.heading("rig", text="Sideband")
        self.tree.column("freq", width=92, anchor="center")
        self.tree.column("mode", width=165, anchor="w")
        self.tree.column("rig", width=68, anchor="center")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<Double-1>", self._on_tree_qsy)
        self.update_state(self.vfo_hz)

    def _band_bounds(self, band_name: str) -> tuple[float, float]:
        for name, lo, hi, _ in BAND_PLAN:
            if name == band_name:
                return float(lo), float(hi)
        return 14_000_000.0, 14_350_000.0

    def update_state(self, freq_hz: float, spots: list[tuple[float, str]] | None = None):
        self.vfo_hz = float(freq_hz)
        if spots is not None:
            self.spots = list(spots)
        b = freq_to_band(self.vfo_hz)
        band_changed = (b != "OOB" and b != self.band)
        if b != "OOB":
            self.band = b
        lo, hi = self._band_bounds(self.band)
        self.band_lbl.config(text=f"Band Plan: {self.band} ({lo/1e6:.3f} – {hi/1e6:.3f} MHz)")
        if band_changed or not self.tree.get_children():
            self._populate_tree()
        self.redraw()

    def _populate_tree(self):
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        for label, hz, rmode in get_band_calling_directory(self.band):
            self.tree.insert("", "end", values=(f"{hz / 1e6:.4f}", label, rmode))

    def _on_tree_qsy(self, _e=None):
        sel = self.tree.selection()
        if not sel:
            return
        vals = self.tree.item(sel[0], "values")
        if len(vals) >= 3:
            try:
                hz = float(vals[0]) * 1e6
                self.on_qsy_cb(hz, vals[2], vals[1])
            except Exception:
                pass

    def _on_canvas_click(self, event):
        w = max(1, self.canvas.winfo_width() - 16)
        lo, hi = self._band_bounds(self.band)
        frac = max(0.0, min(1.0, (event.x - 8) / float(w)))
        hz = round((lo + frac * (hi - lo)) / 100.0) * 100.0
        self.on_qsy_cb(hz, None, f"{self.band} Band Map")

    def redraw(self):
        if not self.canvas.winfo_exists():
            return
        self.canvas.delete("all")
        cw = max(240, self.canvas.winfo_width())
        pad = 8
        bw = cw - 2 * pad
        lo, hi = self._band_bounds(self.band)
        span = max(1.0, hi - lo)

        def fx(hz: float) -> float:
            return pad + ((hz - lo) / span) * bw

        # 1. Draw FCC sub-band allocation blocks
        for s_lo, s_hi, kind, lbl in BAND_SEGMENTS.get(self.band, []):
            x0, x1 = max(pad, fx(s_lo)), min(cw - pad, fx(s_hi))
            if x1 > x0:
                self.canvas.create_rectangle(x0, 22, x1, 56, fill=SEG_COLORS.get(kind, "#243040"), outline=PALETTE["border"])
                if (x1 - x0) > 42:
                    self.canvas.create_text((x0 + x1) / 2.0, 39, text=lbl, fill="#d8e1eb", font=("TkDefaultFont", 7, "bold"))

        # 2. Calling frequency ticks along bottom strip
        for idx, (label, hz, _) in enumerate(get_band_calling_directory(self.band)):
            if lo <= hz <= hi:
                x = fx(hz)
                self.canvas.create_line(x, 56, x, 68, fill=PALETTE["accent"], width=1)
                if idx % 2 == 0 or len(get_band_calling_directory(self.band)) <= 6:
                    self.canvas.create_text(x, 76, text=label.split()[0][:6], fill=PALETTE["muted"], font=("Monospace", 6))

        # 3. Live heard station spots on top strip
        for shz, scall in self.spots[-16:]:
            if lo <= shz <= hi:
                x = fx(shz)
                self.canvas.create_oval(x - 3, 7, x + 3, 13, fill=PALETTE["sage"], outline="")
                self.canvas.create_text(x, 17, text=scall[:6], fill=PALETTE["sage"], font=("Monospace", 6))

        # 4. Live VFO needle
        if lo <= self.vfo_hz <= hi:
            vx = fx(self.vfo_hz)
            self.canvas.create_line(vx, 4, vx, 96, fill=PALETTE["amber"], width=2)
            self.canvas.create_polygon(vx - 5, 4, vx + 5, 4, vx, 11, fill=PALETTE["amber"])

        # Frequency scale bounds
        self.canvas.create_text(pad + 2, 94, text=f"{lo/1e6:.3f}", fill=PALETTE["muted"], font=("Monospace", 7), anchor="w")
        self.canvas.create_text(cw - pad - 2, 94, text=f"{hi/1e6:.3f}", fill=PALETTE["muted"], font=("Monospace", 7), anchor="e")
