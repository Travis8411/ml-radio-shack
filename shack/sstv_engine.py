import numpy as np
from scipy.signal import hilbert

# Complete SSTV mode specification table (N7CXI / QSSTV standard timings)
# color_mode: 'GBR' (Martin), 'SCOTTIE' (GBR w/ sync before R), 'RGB', 'ROBOT36', 'ROBOT72', 'PD'
SSTV_MODES = {
    "Martin M1":     {"vis": 44,  "w": 320, "h": 256, "sync_ms": 4.862,  "line_ms": 446.446,  "color": "GBR"},
    "Martin M2":     {"vis": 40,  "w": 320, "h": 256, "sync_ms": 4.862,  "line_ms": 226.798,  "color": "GBR"},
    "Martin M3":     {"vis": 36,  "w": 320, "h": 128, "sync_ms": 4.862,  "line_ms": 446.446,  "color": "GBR"},
    "Martin M4":     {"vis": 32,  "w": 320, "h": 128, "sync_ms": 4.862,  "line_ms": 226.798,  "color": "GBR"},
    "Scottie S1":    {"vis": 60,  "w": 320, "h": 256, "sync_ms": 9.0,    "line_ms": 428.22,   "color": "SCOTTIE"},
    "Scottie S2":    {"vis": 56,  "w": 320, "h": 256, "sync_ms": 9.0,    "line_ms": 277.692,  "color": "SCOTTIE"},
    "Scottie S3":    {"vis": 52,  "w": 320, "h": 128, "sync_ms": 9.0,    "line_ms": 428.22,   "color": "SCOTTIE"},
    "Scottie S4":    {"vis": 48,  "w": 320, "h": 128, "sync_ms": 9.0,    "line_ms": 277.692,  "color": "SCOTTIE"},
    "Scottie DX":    {"vis": 76,  "w": 320, "h": 256, "sync_ms": 9.0,    "line_ms": 1050.3,   "color": "SCOTTIE"},
    "Robot 36":      {"vis": 8,   "w": 320, "h": 240, "sync_ms": 9.0,    "line_ms": 150.0,    "color": "ROBOT36"},
    "Robot 72":      {"vis": 12,  "w": 320, "h": 240, "sync_ms": 9.0,    "line_ms": 300.0,    "color": "ROBOT72"},
    "PD 50":         {"vis": 93,  "w": 320, "h": 256, "sync_ms": 20.0,   "line_ms": 388.16,   "color": "PD"},
    "PD 90":         {"vis": 99,  "w": 320, "h": 256, "sync_ms": 20.0,   "line_ms": 703.04,   "color": "PD"},
    "PD 120":        {"vis": 95,  "w": 640, "h": 496, "sync_ms": 20.0,   "line_ms": 508.48,   "color": "PD"},
    "PD 160":        {"vis": 98,  "w": 512, "h": 400, "sync_ms": 20.0,   "line_ms": 804.416,  "color": "PD"},
    "PD 180":        {"vis": 96,  "w": 640, "h": 496, "sync_ms": 20.0,   "line_ms": 754.24,   "color": "PD"},
    "PD 240":        {"vis": 97,  "w": 640, "h": 496, "sync_ms": 20.0,   "line_ms": 1000.0,   "color": "PD"},
    "PD 290":        {"vis": 94,  "w": 800, "h": 616, "sync_ms": 20.0,   "line_ms": 937.28,   "color": "PD"},
    "Wraase SC2-180":{"vis": 55,  "w": 320, "h": 256, "sync_ms": 5.523,  "line_ms": 711.023,  "color": "RGB"},
    "Pasokon P3":    {"vis": 113, "w": 640, "h": 496, "sync_ms": 5.208,  "line_ms": 409.375,  "color": "RGB"},
    "Pasokon P5":    {"vis": 114, "w": 640, "h": 496, "sync_ms": 7.813,  "line_ms": 614.063,  "color": "RGB"},
    "Pasokon P7":    {"vis": 115, "w": 640, "h": 496, "sync_ms": 10.417, "line_ms": 818.75,   "color": "RGB"},
}

VIS_TO_MODE = {spec["vis"]: name for name, spec in SSTV_MODES.items()}
SSTV_VARIANT_LABELS = ["Auto (VIS Detect)"] + [f"{name} (VIS {spec['vis']})" for name, spec in SSTV_MODES.items()]


def variant_label_to_sstv_mode(label: str) -> str | None:
    if not label or label.startswith("Auto"):
        return None
    for name in SSTV_MODES:
        if label.startswith(name):
            return name
    return "Martin M1"


def _freq_to_u8(f: np.ndarray) -> np.ndarray:
    return np.clip((f - 1500.0) * (255.0 / 800.0), 0.0, 255.0).astype(np.uint8)


def _resample_1d(arr: np.ndarray, n_out: int) -> np.ndarray:
    if len(arr) == 0:
        return np.zeros(n_out, dtype=np.float32)
    idx = np.linspace(0, len(arr) - 1, n_out)
    return np.interp(idx, np.arange(len(arr)), arr).astype(np.float32)


def _ycrcb_to_rgb(y: np.ndarray, cr: np.ndarray, cb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 studio-swing YCrCb -> RGB [W, 3] uint8."""
    yf = y.astype(np.float32)
    crf = cr.astype(np.float32) - 128.0
    cbf = cb.astype(np.float32) - 128.0
    r = np.clip(yf + 1.402 * crf, 0.0, 255.0)
    g = np.clip(yf - 0.344136 * cbf - 0.714136 * crf, 0.0, 255.0)
    b = np.clip(yf + 1.772 * cbf, 0.0, 255.0)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


class SSTVAutoDecoder:
    """QSSTV-style real-time VIS auto-detector & full-color multi-mode SSTV raster decoder."""

    def __init__(self, sr: int = 12000, disp_w: int = 320, disp_h: int = 256):
        self.sr = sr
        self.disp_w = disp_w
        self.disp_h = disp_h
        self.auto_mode = True
        self.active_mode = "Martin M1"
        self.state = "SCANNING"  # SCANNING | RECEIVING
        self.detected_vis: int | None = None
        self.last_detected_mode: str | None = None

        self.rgb_frame = np.zeros((disp_h, disp_w, 3), dtype=np.uint8)
        self.cur_line = 0
        self.line_buf = np.zeros(0, dtype=np.float32)
        self.ms_buf = np.zeros(0, dtype=np.float32)
        self._r36_cr = np.full(disp_w, 128, dtype=np.uint8)
        self._r36_cb = np.full(disp_w, 128, dtype=np.uint8)
        self._vis_cooldown = 0

    def configure(self, sr: int, variant_label: str):
        self.sr = sr
        explicit = variant_label_to_sstv_mode(variant_label)
        if explicit is None:
            self.auto_mode = True
        else:
            self.auto_mode = False
            self.active_mode = explicit
            self.state = "RECEIVING"

    def reset_frame(self):
        self.rgb_frame.fill(0)
        self.cur_line = 0
        self.line_buf = np.zeros(0, dtype=np.float32)

    def _detect_vis(self) -> tuple[int, int] | None:
        """Slide across 1-ms median frequency buffer to detect 1900 Hz leader -> 1200 Hz VIS header."""
        n = len(self.ms_buf)
        if n < 430:
            return None
        buf = self.ms_buf
        # Scan for leader (~1900 Hz) -> start bit (~1200 Hz) falling edge with full 300 ms VIS following
        for t0 in range(120, n - 295):
            if not (buf[t0 - 1] > 1550.0 and buf[t0] <= 1550.0):
                continue
            lead_med = float(np.median(buf[t0 - 120:t0 - 5]))
            if not (1750.0 <= lead_med <= 2050.0):
                continue
            start_med = float(np.median(buf[t0 + 5:t0 + 25]))
            if not (1080.0 <= start_med <= 1320.0):
                continue
            stop_med = float(np.median(buf[t0 + 275:t0 + 295]))
            if not (1080.0 <= stop_med <= 1320.0):
                continue

            bits = []
            valid = True
            for b_i in range(8):
                s = t0 + 30 + b_i * 30 + 7
                f_bit = float(np.median(buf[s:s + 16]))
                if not (1000.0 <= f_bit <= 1420.0):
                    valid = False
                    break
                bits.append(1 if f_bit < 1200.0 else 0)
            if not valid:
                continue

            vis = 0
            parity = 0
            for i in range(7):
                vis |= (bits[i] << i)
                parity ^= bits[i]
            if parity == bits[7] and vis in VIS_TO_MODE:
                ms_after_stop = max(0, n - (t0 + 300))
                return vis, ms_after_stop
        return None

    def _decode_one_line(self, line_f: np.ndarray, spec: dict) -> list[np.ndarray]:
        """Decode one line (or 2 lines for PD modes) of instantaneous frequency -> list of [disp_w, 3] RGB rows."""
        sync_n = max(1, int(round(len(line_f) * (spec["sync_ms"] / spec["line_ms"]))))
        body = line_f[sync_n:]
        if len(body) < 12:
            return []
        cm = spec["color"]

        if cm in ("GBR", "SCOTTIE", "RGB"):
            third = len(body) // 3
            c0 = _freq_to_u8(_resample_1d(body[:third], self.disp_w))
            c1 = _freq_to_u8(_resample_1d(body[third:2 * third], self.disp_w))
            c2 = _freq_to_u8(_resample_1d(body[2 * third:], self.disp_w))
            if cm == "RGB":
                return [np.stack([c0, c1, c2], axis=-1)]
            # Martin / Scottie send Green, Blue, Red
            return [np.stack([c2, c0, c1], axis=-1)]

        if cm == "ROBOT36":
            # 88 ms Y, ~4.5 ms separator (1500=R-Y even, 2300=B-Y odd), 44 ms chroma
            y_end = int(len(body) * 0.62)
            sep_end = int(len(body) * 0.66)
            y = _freq_to_u8(_resample_1d(body[:y_end], self.disp_w))
            sep_hz = float(np.median(body[y_end:sep_end])) if sep_end > y_end else 1500.0
            chroma = _freq_to_u8(_resample_1d(body[sep_end:], self.disp_w))
            if sep_hz < 1900.0:
                self._r36_cr = chroma
            else:
                self._r36_cb = chroma
            return [_ycrcb_to_rgb(y, self._r36_cr, self._r36_cb)]

        if cm == "ROBOT72":
            y_end = int(len(body) * 0.48)
            cr_end = int(len(body) * 0.74)
            y = _freq_to_u8(_resample_1d(body[:y_end], self.disp_w))
            cr = _freq_to_u8(_resample_1d(body[y_end:cr_end], self.disp_w))
            cb = _freq_to_u8(_resample_1d(body[cr_end:], self.disp_w))
            return [_ycrcb_to_rgb(y, cr, cb)]

        if cm == "PD":
            # PD sends 4 equal segments: Y0, R-Y, B-Y, Y1 -> 2 RGB rows per sync
            q = len(body) // 4
            y0 = _freq_to_u8(_resample_1d(body[:q], self.disp_w))
            cr = _freq_to_u8(_resample_1d(body[q:2 * q], self.disp_w))
            cb = _freq_to_u8(_resample_1d(body[2 * q:3 * q], self.disp_w))
            y1 = _freq_to_u8(_resample_1d(body[3 * q:], self.disp_w))
            return [_ycrcb_to_rgb(y0, cr, cb), _ycrcb_to_rgb(y1, cr, cb)]

        g = _freq_to_u8(_resample_1d(body, self.disp_w))
        return [np.stack([g, g, g], axis=-1)]

    def feed(self, audio: np.ndarray) -> dict:
        if len(audio) < 64:
            return {"updated": False, "vis_mode": None, "sync": False, "progress": 0.0, "mode": self.active_mode}

        analytic = hilbert(audio.astype(np.float64))
        inst_f = (np.diff(np.unwrap(np.angle(analytic))) * (self.sr / (2.0 * np.pi))).astype(np.float32)
        inst_f = np.clip(inst_f, 900.0, 2600.0)
        has_sync = bool(np.mean(inst_f < 1290.0) > 0.03)

        # Downsample instantaneous frequency to 1-ms median bins for robust VIS detection
        spms = max(1, int(round(self.sr / 1000.0)))
        n_ms = len(inst_f) // spms
        if n_ms > 0:
            ms_chunk = np.median(inst_f[:n_ms * spms].reshape(n_ms, spms), axis=1).astype(np.float32)
            self.ms_buf = np.concatenate([self.ms_buf, ms_chunk])[-1000:]

        newly_detected = None
        if self._vis_cooldown > 0:
            self._vis_cooldown -= 1
        elif self.auto_mode:
            det = self._detect_vis()
            if det is not None:
                vis, ms_after_stop = det
                self.detected_vis = vis
                self.active_mode = VIS_TO_MODE[vis]
                self.last_detected_mode = self.active_mode
                newly_detected = self.active_mode
                self.state = "RECEIVING"
                self.reset_frame()
                self.ms_buf = np.zeros(0, dtype=np.float32)
                # Align scanline 0 right after the VIS stop bit
                keep_samp = min(len(inst_f), int(round(ms_after_stop * self.sr / 1000.0)))
                self.line_buf = inst_f[-keep_samp:].copy() if keep_samp > 0 else np.zeros(0, dtype=np.float32)
                self._vis_cooldown = 18

        spec = SSTV_MODES[self.active_mode]
        if newly_detected is None:
            self.line_buf = np.concatenate([self.line_buf, inst_f])
        line_samples = max(64, int(round(self.sr * (spec["line_ms"] / 1000.0))))

        updated = False
        # In SCANNING mode with sync pulses present, still lock and paint live lines
        if self.state == "SCANNING" and has_sync:
            self.state = "RECEIVING"

        while len(self.line_buf) >= line_samples:
            seg = self.line_buf[:line_samples]
            self.line_buf = self.line_buf[line_samples:]
            rows = self._decode_one_line(seg, spec)
            for r in rows:
                target_h = spec["h"]
                y_disp = int((self.cur_line / max(1, target_h)) * self.disp_h)
                if 0 <= y_disp < self.disp_h:
                    self.rgb_frame[y_disp] = r
                    # Fill doubled lines for 128-line modes (Martin M3/M4, Scottie S3/S4)
                    if target_h <= 128 and y_disp + 1 < self.disp_h:
                        self.rgb_frame[y_disp + 1] = r
                self.cur_line = (self.cur_line + 1) % max(1, target_h)
                updated = True

        prog = min(1.0, self.cur_line / max(1, spec["h"]))
        return {
            "updated": updated,
            "vis_mode": newly_detected,
            "sync": has_sync,
            "progress": prog,
            "mode": self.active_mode,
        }


def encode_sstv_mode_test_card(sr: int = 12000, variant_label: str = "Martin M1 (VIS 44)", n_lines: int = 32) -> np.ndarray:
    """Encode an authentic VIS header + full-color SMPTE-style bar scanlines for any of the 22 SSTV modes."""
    mode_name = variant_label_to_sstv_mode(variant_label) or "Martin M1"
    spec = SSTV_MODES[mode_name]
    vis = spec["vis"]

    # Standard SSTV Calibration Header (1900/1200/1900 + VIS Start + 7 bits LSB-first + Even Parity + Stop)
    segs = [(1900.0, 300.0), (1200.0, 10.0), (1900.0, 300.0), (1200.0, 30.0)]
    parity = 0
    for i in range(7):
        bit = (vis >> i) & 1
        parity ^= bit
        segs.append((1100.0 if bit else 1300.0, 30.0))
    segs.append((1100.0 if parity else 1300.0, 30.0))
    segs.append((1200.0, 30.0))

    # 8 color bars (White, Yellow, Cyan, Green, Magenta, Red, Blue, Black) in [0..1] RGB
    bars_rgb = [
        (1.0, 1.0, 1.0), (1.0, 1.0, 0.0), (0.0, 1.0, 1.0), (0.0, 1.0, 0.0),
        (1.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0),
    ]
    body_ms = max(20.0, spec["line_ms"] - spec["sync_ms"])
    cm = spec["color"]

    for line_i in range(n_lines):
        segs.append((1200.0, spec["sync_ms"]))
        if cm in ("GBR", "SCOTTIE", "RGB"):
            chan_ms = body_ms / 3.0
            bar_ms = chan_ms / len(bars_rgb)
            order = (0, 1, 2) if cm == "RGB" else (1, 2, 0)
            for c_idx in order:
                for rgb in bars_rgb:
                    segs.append((1500.0 + 800.0 * rgb[c_idx], bar_ms))
        elif cm in ("ROBOT36", "ROBOT72", "PD"):
            # Encode Y, Cr, Cb bars
            ys, crs, cbs = [], [], []
            for r, g, b in bars_rgb:
                y = 0.299 * r + 0.587 * g + 0.114 * b
                cr = 0.5 + 0.5 * (r - y) / 0.701
                cb = 0.5 + 0.5 * (b - y) / 0.886
                ys.append(1500.0 + 800.0 * np.clip(y, 0.0, 1.0))
                crs.append(1500.0 + 800.0 * np.clip(cr, 0.0, 1.0))
                cbs.append(1500.0 + 800.0 * np.clip(cb, 0.0, 1.0))
            if cm == "ROBOT36":
                y_ms, c_ms = body_ms * 0.62 / 8.0, body_ms * 0.34 / 8.0
                for f in ys:
                    segs.append((f, y_ms))
                is_even = (line_i % 2 == 0)
                segs.append((1500.0 if is_even else 2300.0, body_ms * 0.04))
                for f in (crs if is_even else cbs):
                    segs.append((f, c_ms))
            elif cm == "ROBOT72":
                y_ms, c_ms = body_ms * 0.48 / 8.0, body_ms * 0.26 / 8.0
                for f in ys:
                    segs.append((f, y_ms))
                for f in crs:
                    segs.append((f, c_ms))
                for f in cbs:
                    segs.append((f, c_ms))
            else:  # PD (Y0, Cr, Cb, Y1)
                q_ms = body_ms * 0.25 / 8.0
                for grp in (ys, crs, cbs, ys):
                    for f in grp:
                        segs.append((f, q_ms))

    f_arr = np.concatenate([np.full(max(1, int(round(sr * ms / 1000.0))), hz, dtype=np.float64) for hz, ms in segs])
    return np.sin(2.0 * np.pi * np.cumsum(f_arr) / float(sr)).astype(np.float32)


# --- QSSTV-Style Custom Image & Template Composition + Full-Image TX Encoder ---

DEFAULT_SSTV_TEMPLATES = {
    "None (Raw Image)": {"top_text": "", "bottom_text": "", "bar_bg": None, "fg": "#ffffff", "outline": "#000000"},
    "CQ SSTV": {
        "top_text": "CQ SSTV  de  <MYCALL>",
        "bottom_text": "QTH: <GRID>  •  <MODE>  •  <UTC>Z",
        "bar_bg": (16, 22, 32, 185),
        "fg": "#f6c967",
        "outline": "#000000",
    },
    "QSO Reply / RST": {
        "top_text": "<CALL>  de  <MYCALL>",
        "bottom_text": "UR RSV: <RST>  •  <GRID>  •  <UTC>Z",
        "bar_bg": (18, 36, 28, 185),
        "fg": "#9ae6b4",
        "outline": "#000000",
    },
    "73 / QSL Card": {
        "top_text": "TU <CALL>  —  73 de <MYCALL>",
        "bottom_text": "<FREQ> MHz  •  <GRID>  •  <UTC>Z",
        "bar_bg": (28, 22, 42, 185),
        "fg": "#90cdf4",
        "outline": "#000000",
    },
}


def ensure_default_sstv_assets(img_dir: str = "sstv_images", tmpl_dir: str = "sstv_templates"):
    import json
    import os
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(tmpl_dir, exist_ok=True)

    # Save starter templates as editable JSON files
    for name, cfg in DEFAULT_SSTV_TEMPLATES.items():
        slug = name.lower().replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")
        tp = os.path.join(tmpl_dir, f"{slug}.json")
        if not os.path.exists(tp):
            with open(tp, "w", encoding="utf-8") as f:
                json.dump({"name": name, **cfg}, f, indent=2)

    # Create a starter SMPTE color card + shack card if folder is empty
    existing = [f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
    if not existing:
        try:
            from PIL import Image, ImageDraw
            # 1. Color Bars
            im = Image.new("RGB", (320, 256), (18, 22, 30))
            dr = ImageDraw.Draw(im)
            colors = [(235,235,235),(235,235,16),(16,235,235),(16,235,16),(235,16,235),(235,16,16),(16,16,235),(16,16,16)]
            bw = 320 // len(colors)
            for i, c in enumerate(colors):
                dr.rectangle([i * bw, 0, (i + 1) * bw, 200], fill=c)
            dr.rectangle([0, 200, 320, 256], fill=(18, 24, 34))
            dr.text((16, 218), "ML RADIO SHACK CONSOLE - TEST CARD", fill=(230, 180, 90))
            im.save(os.path.join(img_dir, "01_test_bars.png"))

            # 2. Dark Space/RF QSL backdrop
            im2 = Image.new("RGB", (320, 256), (14, 20, 32))
            dr2 = ImageDraw.Draw(im2)
            for y in range(256):
                dr2.line([(0, y), (320, y)], fill=(14 + y // 12, 24 + y // 10, 44 + y // 8))
            dr2.ellipse([90, 58, 230, 198], outline=(90, 166, 255), width=2)
            dr2.ellipse([115, 83, 205, 173], outline=(104, 182, 132), width=2)
            dr2.line([(20, 128), (300, 128)], fill=(60, 82, 110), width=1)
            dr2.line([(160, 24), (160, 232)], fill=(60, 82, 110), width=1)
            im2.save(os.path.join(img_dir, "02_shack_qsl.png"))
        except Exception:
            pass


def render_sstv_composite(
    img_path: str | None,
    top_text: str,
    bottom_text: str,
    tokens: dict[str, str],
    size: tuple[int, int] = (320, 256),
    fg_hex: str = "#f6c967",
    bar_rgba: tuple[int, int, int, int] | None = (16, 22, 32, 185),
) -> np.ndarray:
    """Load custom image, resize cleanly to SSTV mode dimensions, and apply QSSTV-style template overlay."""
    w, h = size
    def _exp(s: str) -> str:
        for k, v in tokens.items():
            s = s.replace(f"<{k}>", str(v))
        return s

    top_str = _exp(top_text).strip()
    bot_str = _exp(bottom_text).strip()

    try:
        from PIL import Image, ImageDraw, ImageFont
        if img_path and len(img_path) > 0:
            im = Image.open(img_path).convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
        else:
            im = Image.new("RGBA", (w, h), (18, 24, 34, 255))

        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(overlay)
        font_sz = max(12, int(h * 0.072))
        font = None
        for fp in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ):
            try:
                font = ImageFont.truetype(fp, font_sz)
                break
            except Exception:
                pass
        if font is None:
            font = ImageFont.load_default()

        bar_h = max(24, int(h * 0.14))
        if top_str:
            if bar_rgba:
                dr.rectangle([0, 0, w, bar_h], fill=bar_rgba)
            for ox, oy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                dr.text((8 + ox, 5 + oy), top_str, fill=(0, 0, 0, 230), font=font)
            dr.text((8, 5), top_str, fill=fg_hex, font=font)

        if bot_str:
            y0 = h - bar_h
            if bar_rgba:
                dr.rectangle([0, y0, w, h], fill=bar_rgba)
            for ox, oy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                dr.text((8 + ox, y0 + 5 + oy), bot_str, fill=(0, 0, 0, 230), font=font)
            dr.text((8, y0 + 5), bot_str, fill="#e5e9f0", font=font)

        comp = Image.alpha_composite(im, overlay).convert("RGB")
        return np.asarray(comp, dtype=np.uint8)
    except Exception:
        # Fallback solid gradient if Pillow missing
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[:, :, 0] = np.linspace(20, 180, w, dtype=np.uint8)[None, :]
        arr[:, :, 2] = np.linspace(40, 160, h, dtype=np.uint8)[:, None]
        return arr


def encode_sstv_rgb_image(rgb: np.ndarray, sr: int = 12000, variant_label: str = "Martin M1 (VIS 44)") -> np.ndarray:
    """Encode a complete RGB image array into full-resolution SSTV audio (VIS + all scanlines)."""
    mode_name = variant_label_to_sstv_mode(variant_label) or "Martin M1"
    spec = SSTV_MODES[mode_name]
    vis = spec["vis"]
    tw, th = spec["w"], spec["h"]

    # Resize RGB array to exact mode resolution
    if rgb.shape[0] != th or rgb.shape[1] != tw:
        try:
            from PIL import Image
            rgb = np.asarray(Image.fromarray(rgb).resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)
        except Exception:
            yi = np.linspace(0, rgb.shape[0] - 1, th).astype(np.int32)
            xi = np.linspace(0, rgb.shape[1] - 1, tw).astype(np.int32)
            rgb = rgb[np.ix_(yi, xi)]

    # 1. VIS Calibration Header
    hdr = [(1900.0, 300.0), (1200.0, 10.0), (1900.0, 300.0), (1200.0, 30.0)]
    parity = 0
    for i in range(7):
        bit = (vis >> i) & 1
        parity ^= bit
        hdr.append((1100.0 if bit else 1300.0, 30.0))
    hdr.append((1100.0 if parity else 1300.0, 30.0))
    hdr.append((1200.0, 30.0))
    chunks = [np.full(max(1, int(round(sr * ms / 1000.0))), hz, dtype=np.float64) for hz, ms in hdr]

    sync_n = max(1, int(round(sr * spec["sync_ms"] / 1000.0)))
    sync_arr = np.full(sync_n, 1200.0, dtype=np.float64)
    body_n = max(24, int(round(sr * (spec["line_ms"] - spec["sync_ms"]) / 1000.0)))
    cm = spec["color"]
    rf = rgb.astype(np.float64) / 255.0

    def _row_to_freqs(vals_01: np.ndarray, n_samp: int) -> np.ndarray:
        xp = np.linspace(0.0, 1.0, len(vals_01))
        xq = np.linspace(0.0, 1.0, n_samp)
        return 1500.0 + 800.0 * np.interp(xq, xp, vals_01)

    if cm in ("GBR", "SCOTTIE", "RGB"):
        ch_n = max(8, body_n // 3)
        order = (0, 1, 2) if cm == "RGB" else (1, 2, 0)
        for y in range(th):
            chunks.append(sync_arr)
            for c_i in order:
                chunks.append(_row_to_freqs(rf[y, :, c_i], ch_n))
    elif cm == "ROBOT36":
        y_n = int(body_n * 0.62)
        sep_n = max(2, int(body_n * 0.04))
        c_n = max(8, body_n - y_n - sep_n)
        for y in range(th):
            r, g, b = rf[y, :, 0], rf[y, :, 1], rf[y, :, 2]
            yv = 0.299 * r + 0.587 * g + 0.114 * b
            cr = np.clip(0.5 + 0.5 * (r - yv) / 0.701, 0.0, 1.0)
            cb = np.clip(0.5 + 0.5 * (b - yv) / 0.886, 0.0, 1.0)
            chunks.append(sync_arr)
            chunks.append(_row_to_freqs(yv, y_n))
            is_even = (y % 2 == 0)
            chunks.append(np.full(sep_n, 1500.0 if is_even else 2300.0, dtype=np.float64))
            chunks.append(_row_to_freqs(cr if is_even else cb, c_n))
    elif cm == "ROBOT72":
        y_n = int(body_n * 0.48)
        c_n = max(8, (body_n - y_n) // 2)
        for y in range(th):
            r, g, b = rf[y, :, 0], rf[y, :, 1], rf[y, :, 2]
            yv = 0.299 * r + 0.587 * g + 0.114 * b
            cr = np.clip(0.5 + 0.5 * (r - yv) / 0.701, 0.0, 1.0)
            cb = np.clip(0.5 + 0.5 * (b - yv) / 0.886, 0.0, 1.0)
            chunks.append(sync_arr)
            chunks.append(_row_to_freqs(yv, y_n))
            chunks.append(_row_to_freqs(cr, c_n))
            chunks.append(_row_to_freqs(cb, c_n))
    else:  # PD modes (2 rows per line: Y0, Cr, Cb, Y1)
        q_n = max(8, body_n // 4)
        for y in range(0, th, 2):
            y1_i = min(th - 1, y + 1)
            r0, g0, b0 = rf[y, :, 0], rf[y, :, 1], rf[y, :, 2]
            r1, g1, b1 = rf[y1_i, :, 0], rf[y1_i, :, 1], rf[y1_i, :, 2]
            yv0 = 0.299 * r0 + 0.587 * g0 + 0.114 * b0
            yv1 = 0.299 * r1 + 0.587 * g1 + 0.114 * b1
            ra, ga, ba = 0.5 * (r0 + r1), 0.5 * (g0 + g1), 0.5 * (b0 + b1)
            ya = 0.5 * (yv0 + yv1)
            cr = np.clip(0.5 + 0.5 * (ra - ya) / 0.701, 0.0, 1.0)
            cb = np.clip(0.5 + 0.5 * (ba - ya) / 0.886, 0.0, 1.0)
            chunks.append(sync_arr)
            chunks.append(_row_to_freqs(yv0, q_n))
            chunks.append(_row_to_freqs(cr, q_n))
            chunks.append(_row_to_freqs(cb, q_n))
            chunks.append(_row_to_freqs(yv1, q_n))

    f_all = np.concatenate(chunks)
    return np.ascontiguousarray(np.sin(2.0 * np.pi * np.cumsum(f_all) / float(sr)), dtype=np.float32)

