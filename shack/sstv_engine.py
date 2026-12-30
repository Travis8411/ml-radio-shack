import numpy as np
from scipy.signal import butter, lfilter, sosfilt, sosfiltfilt

# Complete SSTV mode specification table (N7CXI / Dayton Paper / QSSTV standard timings)
# color_mode: 'GBR' (Martin), 'SCOTTIE' (sync before R), 'RGB', 'ROBOT36', 'ROBOT72', 'PD'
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


def get_sstv_line_layout(mode_name: str) -> dict:
    """Return exact Dayton/N7CXI per-segment (kind, t0_ms, dur_ms) timing relative to sync start."""
    spec = SSTV_MODES[mode_name]
    cm = spec["color"]
    line_ms = float(spec["line_ms"])
    sync_ms = float(spec["sync_ms"])

    if cm == "GBR":
        # Martin: sync -> porch -> G -> sep -> B -> sep -> R -> sep
        p = 0.572
        c = (line_ms - sync_ms - 4.0 * p) / 3.0
        t = sync_ms
        return {
            "line_ms": line_ms, "sync_ms": sync_ms, "porch_ms": p, "sep_ms": p, "ch_ms": c,
            "segs": {"G": (t + p, c), "B": (t + 2.0 * p + c, c), "R": (t + 3.0 * p + 2.0 * c, c)},
        }
    if cm == "SCOTTIE":
        # Scottie repeating line anchored at 9.0 ms sync: sync -> porch -> R -> sep -> G -> sep -> B
        p = 1.5
        c = (line_ms - sync_ms - 3.0 * p) / 3.0
        t = sync_ms
        return {
            "line_ms": line_ms, "sync_ms": sync_ms, "porch_ms": p, "sep_ms": p, "ch_ms": c,
            "stub_ms": sync_ms + 2.0 * p + 2.0 * c,
            "stub_segs": {"G": (sync_ms + p, c), "B": (sync_ms + 2.0 * p + c, c)},
            "segs": {"R": (t + p, c), "G": (t + 2.0 * p + c, c), "B": (t + 3.0 * p + 2.0 * c, c)},
        }
    if cm == "ROBOT36":
        # Robot 36: sync 9 -> porch 3 -> Y 88 -> sep(1500/2300) 4.5 -> porch 1.5 -> C 44
        return {
            "line_ms": line_ms, "sync_ms": 9.0, "porch_ms": 3.0, "sep_ms": 4.5, "c_porch_ms": 1.5,
            "segs": {"Y": (12.0, 88.0), "SEP": (100.0, 4.5), "C": (106.0, 44.0)},
        }
    if cm == "ROBOT72":
        # Robot 72: sync 9 -> porch 3 -> Y 138 -> sep 4.5 -> porch 1.5 -> Cr 69 -> sep 4.5 -> porch 1.5 -> Cb 69
        return {
            "line_ms": line_ms, "sync_ms": 9.0, "porch_ms": 3.0, "sep_ms": 4.5, "c_porch_ms": 1.5,
            "segs": {"Y": (12.0, 138.0), "Cr": (156.0, 69.0), "Cb": (231.0, 69.0)},
        }
    if cm == "PD":
        # PD: sync 20 -> porch 2.08 -> Y0, Cr, Cb, Y1 (4 equal scans)
        p = 2.08
        c = (line_ms - sync_ms - p) / 4.0
        t = sync_ms + p
        return {
            "line_ms": line_ms, "sync_ms": sync_ms, "porch_ms": p, "ch_ms": c,
            "segs": {"Y0": (t, c), "Cr": (t + c, c), "Cb": (t + 2.0 * c, c), "Y1": (t + 3.0 * c, c)},
        }
    if mode_name.startswith("Pasokon"):
        # Pasokon P3/P5/P7: sync -> porch -> R -> sep -> G -> sep -> B -> sep
        p_map = {"Pasokon P3": (5.208333, 1.041667), "Pasokon P5": (7.8125, 1.5625), "Pasokon P7": (10.416667, 2.083333)}
        s, p = p_map.get(mode_name, (sync_ms, sync_ms / 5.0))
        c = (line_ms - s - 4.0 * p) / 3.0
        return {
            "line_ms": line_ms, "sync_ms": s, "porch_ms": p, "sep_ms": p, "ch_ms": c,
            "segs": {"R": (s + p, c), "G": (s + 2.0 * p + c, c), "B": (s + 3.0 * p + 2.0 * c, c)},
        }
    # Wraase SC2-180: sync 5.523 -> porch 0.5 -> R 235 -> G 235 -> B 235
    p = 0.5
    c = (line_ms - sync_ms - p) / 3.0
    t = sync_ms + p
    return {
        "line_ms": line_ms, "sync_ms": sync_ms, "porch_ms": p, "sep_ms": 0.0, "ch_ms": c,
        "segs": {"R": (t, c), "G": (t + c, c), "B": (t + 2.0 * c, c)},
    }


def variant_label_to_sstv_mode(label: str) -> str | None:
    if not label or label.startswith("Auto"):
        return None
    for name in SSTV_MODES:
        if label.startswith(name):
            return name
    return "Martin M1"


def _freq_to_u8(f: np.ndarray) -> np.ndarray:
    return np.clip((f - 1500.0) * (255.0 / 800.0), 0.0, 255.0).astype(np.uint8)


def _sample_seg_ms(
    line_f: np.ndarray,
    t0_ms: float,
    dur_ms: float,
    line_ms: float,
    n_out: int,
    video_lpf: bool = False,
) -> np.ndarray:
    """Sub-sample fractional pixel-center sampler with optional zero-phase FM video LPF."""
    n_in = len(line_f)
    if n_in == 0:
        return np.zeros(n_out, dtype=np.float32)
    if n_in == 1:
        return np.full(n_out, float(line_f[0]), dtype=np.float32)
    scale = float(n_in) / max(1e-6, float(line_ms))
    i0 = t0_ms * scale
    i1 = (t0_ms + dur_ms) * scale
    # Pixel center coordinates mapped onto sample centers (sample k sits at k + 0.5)
    xq = i0 + (np.arange(n_out, dtype=np.float64) + 0.5) * ((i1 - i0) / float(n_out)) - 0.5
    xq = np.clip(xq, 0.0, float(n_in - 1))
    if video_lpf:
        s0 = max(0, int(np.floor(i0)) - 2)
        s1 = min(n_in, int(np.ceil(i1)) + 3)
        sub = line_f[s0:s1].astype(np.float64, copy=False)
        nyq = 0.5 * (scale * 1000.0)
        px_rate = float(n_out) * 1000.0 / max(1e-6, float(dur_ms))
        fc = float(np.clip(0.75 * px_rate, 650.0, min(2200.0, nyq * 0.80)))
        if len(sub) >= 24 and 0.0 < fc < nyq * 0.95:
            sos = butter(2, fc / nyq, btype="lowpass", output="sos")
            sub = sosfiltfilt(sos, sub)
        sub_xq = np.clip(xq - float(s0), 0.0, float(len(sub) - 1))
        return np.interp(sub_xq, np.arange(len(sub), dtype=np.float64), sub).astype(np.float32)
    return np.interp(xq, np.arange(n_in, dtype=np.float64), line_f).astype(np.float32)


def _ycrcb_to_rgb(y: np.ndarray, cr: np.ndarray, cb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 studio-swing YCrCb -> RGB [W, 3] uint8."""
    yf = y.astype(np.float32)
    crf = cr.astype(np.float32) - 128.0
    cbf = cb.astype(np.float32) - 128.0
    r = np.clip(yf + 1.402 * crf, 0.0, 255.0)
    g = np.clip(yf - 0.344136 * cbf - 0.714136 * crf, 0.0, 255.0)
    b = np.clip(yf + 1.772 * cbf, 0.0, 255.0)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _build_hilbert_fir(sr: int) -> tuple[np.ndarray, int]:
    """Odd-length linear-phase Kaiser Hilbert FIR matching scipy.signal.hilbert sign."""
    half = max(32, min(96, int(round(sr * 0.00267))))
    k = np.arange(-half, half + 1, dtype=np.float64)
    h = np.zeros_like(k)
    odd = (k != 0) & ((np.abs(k).astype(np.int64) % 2) == 1)
    h[odd] = 2.0 / (np.pi * k[odd])
    h *= np.kaiser(len(k), 7.0)
    return h, half


def _emit_segs_f(segs: list[tuple[np.ndarray | float, float]], sr: int) -> np.ndarray:
    """Emit (freq_or_array, dur_ms) segments with zero cumulative rounding drift."""
    out = []
    cur_ms = 0.0
    prev_n = 0
    for val, ms in segs:
        cur_ms += float(ms)
        end_n = int(round(sr * cur_ms / 1000.0))
        n = max(1, end_n - prev_n)
        prev_n += n
        if np.isscalar(val):
            out.append(np.full(n, float(val), dtype=np.float64))
        else:
            arr = np.asarray(val, dtype=np.float64)
            xp = (np.arange(len(arr), dtype=np.float64) + 0.5) / float(len(arr))
            xq = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
            out.append(np.interp(xq, xp, arr))
    return np.concatenate(out)


def _find_sync_edge(
    buf: np.ndarray,
    lo: int,
    hi: int,
    sync_n: int,
    expected: int | None = None,
    min_frac: float = 0.68,
) -> int | None:
    """Locate falling edge of a 1200 Hz sync pulse inside [lo, hi] via matched boxcar score."""
    pre_n = max(3, sync_n // 3)
    lo = max(pre_n, int(lo))
    hi = min(len(buf) - sync_n, int(hi))
    if hi < lo or sync_n < 2:
        return None
    k_sm = max(3, min(11, sync_n // 6))
    if len(buf) > k_sm:
        ker = np.ones(k_sm, dtype=np.float32) / float(k_sm)
        buf_s = np.convolve(buf, ker, mode="same")
    else:
        buf_s = buf
    is_sync = (buf_s < 1350.0).astype(np.int32)
    cs = np.empty(len(is_sync) + 1, dtype=np.int32)
    cs[0] = 0
    np.cumsum(is_sync, out=cs[1:])
    ps = np.arange(lo, hi + 1, dtype=np.int32)
    in_cnt = cs[ps + sync_n] - cs[ps]
    pre_cnt = cs[ps] - cs[ps - pre_n]
    score = in_cnt.astype(np.float64) - 0.5 * pre_cnt.astype(np.float64)
    if expected is not None:
        score -= 1e-4 * np.abs(ps.astype(np.float64) - float(expected))
    bi = int(np.argmax(score))
    if int(in_cnt[bi]) < max(2, int(min_frac * sync_n)):
        return None
    if int(pre_cnt[bi]) > int(0.70 * pre_n):
        return None
    return int(ps[bi])


def _match_mode_by_period(med_ms: float) -> str | None:
    """Match repeating sync cadence (ms) to the closest primary SSTV mode (+-2.5%)."""
    preferred = (
        "Robot 36", "Martin M2", "Scottie S2", "Robot 72", "PD 50",
        "Pasokon P3", "Scottie S1", "Martin M1", "PD 120", "Pasokon P5",
        "PD 90", "Wraase SC2-180", "PD 180", "PD 160", "Pasokon P7",
        "PD 290", "PD 240", "Scottie DX",
    )
    best_name, best_err = None, 0.025
    for name in preferred:
        ref = float(SSTV_MODES[name]["line_ms"])
        err = abs(med_ms - ref) / ref
        if err < best_err:
            best_err = err
            best_name = name
    return best_name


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
        self.slant_ppm = 0.0

        self._hsync_locked = False
        self._line_frac = 0.0
        self._scottie_first = False
        self._scottie_gb: tuple[np.ndarray, np.ndarray] | None = None
        self._reset_fm_state(sr)

    def _reset_fm_state(self, sr: int):
        nyq = 0.5 * float(sr)
        lo = min(900.0, nyq * 0.15)
        hi = min(2700.0, nyq * 0.85)
        self._sos_bp = butter(2, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        self._zi_bp = np.zeros((self._sos_bp.shape[0], 2), dtype=np.float64)
        self._h_fir, self._h_half = _build_hilbert_fir(int(sr))
        self._zi_q = np.zeros(len(self._h_fir) - 1, dtype=np.float64)
        self._delay_buf = np.zeros(self._h_half, dtype=np.float64)
        self._prev_z: complex | None = None
        self._f_tail = np.zeros(0, dtype=np.float32)
        self._ms_rem = np.zeros(0, dtype=np.float32)
        self._sync_miss_streak = 0
        self._early_jump_streak = 0
        self._sync_intervals_ms: list[float] = []
        self._total_samp = 0
        self._buf_start_samp = 0
        self._last_sync_samp: int | None = None

    def _demod_fm(self, audio: np.ndarray) -> np.ndarray:
        """Continuous linear-phase analytic FM discriminator (exact len(audio), zero dropped samples)."""
        x_raw = audio.astype(np.float64)
        x, self._zi_bp = sosfilt(self._sos_bp, x_raw, zi=self._zi_bp)
        q, self._zi_q = lfilter(self._h_fir, 1.0, x, zi=self._zi_q)
        comb = np.concatenate([self._delay_buf, x])
        i = comb[:len(x)]
        self._delay_buf = comb[len(x):]
        z = i + 1j * q
        if self._prev_z is None:
            z_prev = np.concatenate([[z[0]], z[:-1]])
            dphi = np.angle(z * np.conj(z_prev))
            if len(dphi) > 1:
                dphi[0] = dphi[1]
        else:
            z_prev = np.concatenate([[self._prev_z], z[:-1]])
            dphi = np.angle(z * np.conj(z_prev))
        self._prev_z = complex(z[-1])
        inst_f = np.clip(dphi * (float(self.sr) / (2.0 * np.pi)), 900.0, 2600.0).astype(np.float32)
        # Prevent silence (angle(0) -> clipped 900 Hz) from spoofing 1200 Hz sync pulses
        inst_f[np.abs(z) < 1e-4] = 1500.0
        return inst_f

    def configure(self, sr: int, variant_label: str):
        sr_changed = (int(sr) != int(self.sr))
        self.sr = int(sr)
        if sr_changed:
            self._reset_fm_state(self.sr)
        explicit = variant_label_to_sstv_mode(variant_label)
        if explicit is None:
            self.auto_mode = True
        else:
            self.auto_mode = False
            if explicit != self.active_mode:
                self.active_mode = explicit
                self._hsync_locked = False
                self._scottie_first = False
                self._scottie_gb = None
                self._line_frac = 0.0
            self.state = "RECEIVING"

    def phase_nudge(self, pixels: int):
        self.rgb_frame = np.roll(self.rgb_frame, int(pixels), axis=1)

    def reset_frame(self):
        self.rgb_frame.fill(0)
        self.cur_line = 0
        self.line_buf = np.zeros(0, dtype=np.float32)
        self._r36_cr = np.full(self.disp_w, 128, dtype=np.uint8)
        self._r36_cb = np.full(self.disp_w, 128, dtype=np.uint8)
        self._hsync_locked = False
        self._line_frac = 0.0
        self._scottie_first = False
        self._scottie_gb = None
        self._sync_miss_streak = 0
        self._early_jump_streak = 0
        self._sync_intervals_ms = []
        self._last_sync_samp = None
        self._buf_start_samp = getattr(self, "_total_samp", 0)

    def _detect_vis(self) -> tuple[int, int] | None:
        """Newest-first offset-adaptive VIS detector with leader-stability & bit-margin checks."""
        n = len(self.ms_buf)
        if n < 430:
            return None
        buf = self.ms_buf
        # 3-tap median removes isolated 1-ms noise spikes without shifting clean tone edges
        pad = np.pad(buf, (1, 1), mode="edge")
        buf_s = np.median(np.vstack([pad[:-2], pad[1:-1], pad[2:]]), axis=0)
        cands = np.flatnonzero((buf_s[119:n - 301] > 1550.0) & (buf_s[120:n - 300] <= 1550.0)) + 120

        for t0_np in cands[::-1]:
            t0 = int(t0_np)
            lead = buf_s[t0 - 120:t0 - 6]
            lead_med = float(np.median(lead))
            if not (1740.0 <= lead_med <= 2060.0):
                continue
            if float(np.median(np.abs(lead - lead_med))) > 75.0:
                continue

            start_med = float(np.median(buf_s[t0 + 5:t0 + 25]))
            stop_med = float(np.median(buf_s[t0 + 275:t0 + 295]))
            df_lead = float(np.clip(lead_med - 1900.0, -150.0, 150.0))
            if abs(start_med - (1200.0 + df_lead)) > 110.0:
                continue
            if abs(stop_med - (1200.0 + df_lead)) > 110.0:
                continue
            if not (550.0 <= (lead_med - start_med) <= 850.0):
                continue

            # Blend leader & start/stop offset to track HF mistuning cleanly
            df_vis = float(np.clip(0.5 * (df_lead + (0.5 * (start_med + stop_med) - 1200.0)), -150.0, 150.0))
            mid_hz = 1200.0 + df_vis

            bits = []
            margins = []
            valid = True
            for b_i in range(8):
                s = t0 + 30 + b_i * 30 + 6
                seg = buf_s[s:s + 18]
                f_bit = float(np.median(seg))
                margin = abs(f_bit - mid_hz)
                if margin > 210.0 or float(np.median(np.abs(seg - f_bit))) > 85.0:
                    valid = False
                    break
                bits.append(1 if f_bit < mid_hz else 0)
                margins.append(margin)
            if not valid or sum(m >= 25.0 for m in margins) < 6:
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

    def _maybe_switch_by_cadence(self, dt_ms: float, s_abs: int) -> str | None:
        if not self.auto_mode or dt_ms < 120.0 or dt_ms > 1200.0:
            return None
        self._sync_intervals_ms.append(float(dt_ms))
        if len(self._sync_intervals_ms) > 5:
            self._sync_intervals_ms = self._sync_intervals_ms[-5:]
        if len(self._sync_intervals_ms) < 4:
            return None
        recent = self._sync_intervals_ms[-4:]
        med = float(np.median(recent))
        if any(abs(v - med) / max(1.0, med) > 0.04 for v in recent):
            return None
        cand = _match_mode_by_period(med)
        if cand is None or cand == self.active_mode:
            return None
        cur_ms = float(SSTV_MODES[self.active_mode]["line_ms"])
        if abs(med - cur_ms) / cur_ms <= 0.08:
            return None
        self.active_mode = cand
        self.last_detected_mode = cand
        self.rgb_frame.fill(0)
        self.cur_line = 0
        self._r36_cr = np.full(self.disp_w, 128, dtype=np.uint8)
        self._r36_cb = np.full(self.disp_w, 128, dtype=np.uint8)
        self._scottie_first = False
        self._scottie_gb = None
        self._hsync_locked = True
        self._line_frac = 0.0
        self._sync_miss_streak = 0
        self._early_jump_streak = 0
        self._sync_intervals_ms = []
        self._last_sync_samp = s_abs
        return cand

    def _decode_one_line(self, line_f: np.ndarray, mode_name: str, spec: dict) -> list[np.ndarray]:
        """Decode one Dayton/N7CXI-aligned scanline into [disp_w, 3] RGB row(s)."""
        if len(line_f) >= 3:
            pad = np.pad(line_f, (1, 1), mode="edge")
            line_f = np.median(np.vstack([pad[:-2], pad[1:-1], pad[2:]]), axis=0).astype(np.float32)
        lay = get_sstv_line_layout(mode_name)
        line_ms = lay["line_ms"]
        segs = lay["segs"]
        cm = spec["color"]

        if cm == "GBR":
            g = _freq_to_u8(_sample_seg_ms(line_f, *segs["G"], line_ms, self.disp_w, video_lpf=True))
            b = _freq_to_u8(_sample_seg_ms(line_f, *segs["B"], line_ms, self.disp_w, video_lpf=True))
            r = _freq_to_u8(_sample_seg_ms(line_f, *segs["R"], line_ms, self.disp_w, video_lpf=True))
            return [np.stack([r, g, b], axis=-1)]

        if cm == "SCOTTIE":
            # Line holds [sync, porch, R[k], sep, G[k+1], sep, B[k+1]]
            r_k = _freq_to_u8(_sample_seg_ms(line_f, *segs["R"], line_ms, self.disp_w, video_lpf=True))
            g_next = _freq_to_u8(_sample_seg_ms(line_f, *segs["G"], line_ms, self.disp_w, video_lpf=True))
            b_next = _freq_to_u8(_sample_seg_ms(line_f, *segs["B"], line_ms, self.disp_w, video_lpf=True))
            if self._scottie_gb is not None:
                row = np.stack([r_k, self._scottie_gb[0], self._scottie_gb[1]], axis=-1)
                self._scottie_gb = (g_next, b_next)
                return [row]
            self._scottie_gb = (g_next, b_next)
            return [np.stack([r_k, g_next, b_next], axis=-1)]

        if cm == "RGB":
            r = _freq_to_u8(_sample_seg_ms(line_f, *segs["R"], line_ms, self.disp_w, video_lpf=True))
            g = _freq_to_u8(_sample_seg_ms(line_f, *segs["G"], line_ms, self.disp_w, video_lpf=True))
            b = _freq_to_u8(_sample_seg_ms(line_f, *segs["B"], line_ms, self.disp_w, video_lpf=True))
            return [np.stack([r, g, b], axis=-1)]

        if cm == "ROBOT36":
            y = _freq_to_u8(_sample_seg_ms(line_f, *segs["Y"], line_ms, self.disp_w, video_lpf=True))
            sep = _sample_seg_ms(line_f, *segs["SEP"], line_ms, 16)
            chroma = _freq_to_u8(_sample_seg_ms(line_f, *segs["C"], line_ms, self.disp_w))
            if float(np.median(sep)) < 1900.0:
                self._r36_cr = chroma
            else:
                self._r36_cb = chroma
            return [_ycrcb_to_rgb(y, self._r36_cr, self._r36_cb)]

        if cm == "ROBOT72":
            y = _freq_to_u8(_sample_seg_ms(line_f, *segs["Y"], line_ms, self.disp_w, video_lpf=True))
            cr = _freq_to_u8(_sample_seg_ms(line_f, *segs["Cr"], line_ms, self.disp_w, video_lpf=True))
            cb = _freq_to_u8(_sample_seg_ms(line_f, *segs["Cb"], line_ms, self.disp_w, video_lpf=True))
            return [_ycrcb_to_rgb(y, cr, cb)]

        if cm == "PD":
            y0 = _freq_to_u8(_sample_seg_ms(line_f, *segs["Y0"], line_ms, self.disp_w, video_lpf=True))
            cr = _freq_to_u8(_sample_seg_ms(line_f, *segs["Cr"], line_ms, self.disp_w, video_lpf=True))
            cb = _freq_to_u8(_sample_seg_ms(line_f, *segs["Cb"], line_ms, self.disp_w, video_lpf=True))
            y1 = _freq_to_u8(_sample_seg_ms(line_f, *segs["Y1"], line_ms, self.disp_w, video_lpf=True))
            return [_ycrcb_to_rgb(y0, cr, cb), _ycrcb_to_rgb(y1, cr, cb)]

        g = _freq_to_u8(_sample_seg_ms(line_f, spec["sync_ms"], line_ms - spec["sync_ms"], line_ms, self.disp_w))
        return [np.stack([g, g, g], axis=-1)]

    def feed(self, audio: np.ndarray) -> dict:
        if len(audio) < 64:
            return {"updated": False, "vis_mode": None, "sync": False, "progress": 0.0, "mode": self.active_mode}

        inst_f = self._demod_fm(audio)
        self._total_samp += len(inst_f)
        has_sync = bool(np.mean(inst_f < 1290.0) > 0.025)
        max_tail = int(self.sr * 1.5)
        self._f_tail = np.concatenate([self._f_tail, inst_f])[-max_tail:]

        # Downsample instantaneous frequency to 1-ms median bins (carry remainder across callbacks)
        spms = max(1, int(round(self.sr / 1000.0)))
        ms_in = np.concatenate([self._ms_rem, inst_f]) if len(self._ms_rem) else inst_f
        n_ms = len(ms_in) // spms
        if n_ms > 0:
            ms_chunk = np.median(ms_in[:n_ms * spms].reshape(n_ms, spms), axis=1).astype(np.float32)
            self.ms_buf = np.concatenate([self.ms_buf, ms_chunk])[-1500:]
            self._ms_rem = ms_in[n_ms * spms:].copy()
        else:
            self._ms_rem = ms_in.copy()

        newly_detected = None
        if self._vis_cooldown > 0:
            self._vis_cooldown = max(0, self._vis_cooldown - len(inst_f))
        if self._vis_cooldown == 0 and self.auto_mode:
            det = self._detect_vis()
            if det is not None:
                vis, ms_after_stop = det
                self.detected_vis = vis
                self.active_mode = VIS_TO_MODE[vis]
                self.last_detected_mode = self.active_mode
                newly_detected = self.active_mode
                self.state = "RECEIVING"
                self.reset_frame()
                # Keep only audio after the VIS stop bit so back-to-back headers never collide
                self.ms_buf = self.ms_buf[-ms_after_stop:].copy() if ms_after_stop > 0 else np.zeros(0, dtype=np.float32)
                keep_samp = min(len(self._f_tail), int(round(ms_after_stop * self.sr / 1000.0)) + len(self._ms_rem))
                self.line_buf = self._f_tail[-keep_samp:].copy() if keep_samp > 0 else np.zeros(0, dtype=np.float32)
                self._buf_start_samp = self._total_samp - len(self.line_buf)
                self._last_sync_samp = self._buf_start_samp
                self._hsync_locked = True
                self._scottie_first = (SSTV_MODES[self.active_mode]["color"] == "SCOTTIE")
                # Sample-based ~350 ms cooldown (independent of audio callback blocksize)
                self._vis_cooldown = int(round(0.35 * self.sr))

        spec = SSTV_MODES[self.active_mode]
        lay = get_sstv_line_layout(self.active_mode)
        if newly_detected is None:
            self.line_buf = np.concatenate([self.line_buf, inst_f])

        line_len_f = float(self.sr) * (lay["line_ms"] / 1000.0) * (1.0 + self.slant_ppm * 1e-6)
        sync_n = max(4, int(round(float(self.sr) * (lay["sync_ms"] / 1000.0))))
        # Narrow probe lets a 4.86 ms Martin sync break out of a 9-20 ms Robot/PD lock
        det_sync_n = min(sync_n, max(4, int(round(0.0048 * float(self.sr)))))

        updated = False
        if self.state == "SCANNING" and has_sync:
            self.state = "RECEIVING"

        # 1. Scottie post-VIS leading stub
        if self._scottie_first:
            stub_ms = lay["stub_ms"]
            stub_len_f = float(self.sr) * (stub_ms / 1000.0) * (1.0 + self.slant_ppm * 1e-6)
            if len(self.line_buf) < int(np.ceil(stub_len_f * 1.15)) + sync_n:
                return {"updated": False, "vis_mode": newly_detected, "sync": has_sync, "progress": 0.0, "mode": self.active_mode}
            p_sync = _find_sync_edge(
                self.line_buf,
                int(stub_len_f * 0.85),
                int(stub_len_f * 1.15),
                sync_n,
                expected=int(round(stub_len_f)),
            )
            if p_sync is not None:
                seg_stub = self.line_buf[:p_sync]
                ss = lay["stub_segs"]
                g0 = _freq_to_u8(_sample_seg_ms(seg_stub, *ss["G"], stub_ms, self.disp_w))
                b0 = _freq_to_u8(_sample_seg_ms(seg_stub, *ss["B"], stub_ms, self.disp_w))
                self._scottie_gb = (g0, b0)
                self.line_buf = self.line_buf[p_sync:]
                self._buf_start_samp += p_sync
                self._last_sync_samp = self._buf_start_samp
            else:
                adv = max(64, int(round(stub_len_f)))
                self.line_buf = self.line_buf[adv:]
                self._buf_start_samp += adv
            self._scottie_first = False
            self._line_frac = 0.0

        # 2. Initial / post-unlock sync lock
        if not self._hsync_locked:
            need = int(np.ceil(line_len_f * 1.25)) + sync_n
            if len(self.line_buf) < need:
                return {"updated": False, "vis_mode": newly_detected, "sync": has_sync, "progress": 0.0, "mode": self.active_mode}
            p0 = _find_sync_edge(self.line_buf, 0, int(line_len_f * 1.20), det_sync_n, min_frac=0.80)
            if p0 is not None:
                s_abs = self._buf_start_samp + p0
                self.line_buf = self.line_buf[p0:]
                self._buf_start_samp = s_abs
                self._last_sync_samp = s_abs
                self._hsync_locked = True
                self._sync_miss_streak = 0
                self._line_frac = 0.0
            else:
                keep = int(np.ceil(line_len_f * 0.60)) + sync_n
                trim = len(self.line_buf) - keep
                if trim > 0:
                    self.line_buf = self.line_buf[trim:]
                    self._buf_start_samp += trim
                return {"updated": False, "vis_mode": newly_detected, "sync": has_sync, "progress": 0.0, "mode": self.active_mode}

        # 3. Scanline loop w/ H-sync lock, chunk-drop jump recovery & passive cadence switching
        need_line = int(np.ceil(line_len_f * 1.08)) + sync_n
        while len(self.line_buf) >= need_line:
            p_next = _find_sync_edge(
                self.line_buf,
                int(line_len_f * 0.92),
                int(line_len_f * 1.08),
                sync_n,
                expected=int(round(line_len_f)),
                min_frac=0.65,
            )
            if p_next is not None:
                s_abs = self._buf_start_samp + p_next
                prev_miss = self._sync_miss_streak
                dt_ms = (
                    (s_abs - self._last_sync_samp) * 1000.0 / float(self.sr)
                    if self._last_sync_samp is not None else float(lay["line_ms"])
                )
                seg = self.line_buf[:p_next]
                self.line_buf = self.line_buf[p_next:]
                self._buf_start_samp = s_abs
                self._last_sync_samp = s_abs
                self._line_frac = 0.0
                self._sync_miss_streak = 0

                if self.auto_mode:
                    # Passive check catches sub-harmonic signals (e.g., 3x150ms Robot36 inside 446ms Martin)
                    p_early = _find_sync_edge(seg, sync_n * 2, int(line_len_f * 0.90), det_sync_n, min_frac=0.85)
                    if p_early is not None:
                        sw = self._maybe_switch_by_cadence(float(p_early) * 1000.0 / float(self.sr), s_abs)
                        if sw is not None:
                            newly_detected = sw
                            break
                    elif prev_miss == 0 and abs(dt_ms - lay["line_ms"]) / lay["line_ms"] <= 0.06:
                        self._sync_intervals_ms.clear()
                    else:
                        sw = self._maybe_switch_by_cadence(dt_ms, s_abs)
                        if sw is not None:
                            newly_detected = sw
                            break
            else:
                p_jump = _find_sync_edge(
                    self.line_buf,
                    det_sync_n * 2,
                    int(line_len_f * 1.08),
                    det_sync_n,
                    expected=int(round(line_len_f)),
                    min_frac=0.82,
                )
                if p_jump is not None:
                    s_abs = self._buf_start_samp + p_jump
                    dt_ms = (
                        (s_abs - self._last_sync_samp) * 1000.0 / float(self.sr)
                        if self._last_sync_samp is not None else 0.0
                    )
                    seg = self.line_buf[:p_jump]
                    self.line_buf = self.line_buf[p_jump:]
                    self._buf_start_samp = s_abs
                    self._last_sync_samp = s_abs
                    self._line_frac = 0.0
                    self._sync_miss_streak = 0
                    sw = self._maybe_switch_by_cadence(dt_ms, s_abs)
                    if sw is not None:
                        newly_detected = sw
                        break
                else:
                    self._sync_miss_streak += 1
                    total = line_len_f + self._line_frac
                    adv = max(64, int(round(total)))
                    self._line_frac = total - float(adv)
                    seg = self.line_buf[:adv]
                    self.line_buf = self.line_buf[adv:]
                    self._buf_start_samp += adv
                    if self._sync_miss_streak >= 3:
                        self._hsync_locked = False
                        self._sync_miss_streak = 0
                        break

            rows = self._decode_one_line(seg, self.active_mode, spec)
            target_h = spec["h"]
            for r in rows:
                y0 = int((self.cur_line * self.disp_h) // max(1, target_h))
                y1 = max(y0 + 1, min(self.disp_h, int(((self.cur_line + 1) * self.disp_h) // max(1, target_h))))
                if 0 <= y0 < self.disp_h:
                    self.rgb_frame[y0:y1] = r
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


def _vis_header_segs(vis: int) -> list[tuple[float, float]]:
    segs = [(1900.0, 300.0), (1200.0, 10.0), (1900.0, 300.0), (1200.0, 30.0)]
    parity = 0
    for i in range(7):
        bit = (vis >> i) & 1
        parity ^= bit
        segs.append((1100.0 if bit else 1300.0, 30.0))
    segs.append((1100.0 if parity else 1300.0, 30.0))
    segs.append((1200.0, 30.0))
    return segs


def _encode_rgb_lines_to_audio(rgb: np.ndarray, sr: int, mode_name: str) -> np.ndarray:
    """Encode an [H, W, 3] uint8 RGB image using exact Dayton/N7CXI timings & zero sample drift."""
    spec = SSTV_MODES[mode_name]
    lay = get_sstv_line_layout(mode_name)
    cm = spec["color"]
    th = rgb.shape[0]
    rf = rgb.astype(np.float64) / 255.0

    segs: list[tuple[np.ndarray | float, float]] = list(_vis_header_segs(spec["vis"]))

    def _f(v01: np.ndarray) -> np.ndarray:
        return 1500.0 + 800.0 * np.clip(v01, 0.0, 1.0)

    if cm == "GBR":
        s, p, c = lay["sync_ms"], lay["porch_ms"], lay["ch_ms"]
        for y in range(th):
            segs.extend([
                (1200.0, s), (1500.0, p),
                (_f(rf[y, :, 1]), c), (1500.0, p),
                (_f(rf[y, :, 2]), c), (1500.0, p),
                (_f(rf[y, :, 0]), c), (1500.0, p),
            ])
        segs.append((1200.0, s))  # trailing sync closes last line cleanly
    elif cm == "SCOTTIE":
        s, p, c = lay["sync_ms"], lay["porch_ms"], lay["ch_ms"]
        segs.append((1200.0, s))  # Dayton Paper leading sync pulse before line 0
        for y in range(th):
            segs.extend([
                (1500.0, p), (_f(rf[y, :, 1]), c),
                (1500.0, p), (_f(rf[y, :, 2]), c),
                (1200.0, s), (1500.0, p), (_f(rf[y, :, 0]), c),
            ])
        # Trailing dummy G/B + sync closes final row R[th-1] cleanly
        segs.extend([(1500.0, p), (1500.0, c), (1500.0, p), (1500.0, c), (1200.0, s)])
    elif cm == "RGB":
        s, p, sep, c = lay["sync_ms"], lay["porch_ms"], lay["sep_ms"], lay["ch_ms"]
        for y in range(th):
            segs.append((1200.0, s))
            segs.append((1500.0, p))
            segs.append((_f(rf[y, :, 0]), c))
            if sep > 0.0:
                segs.append((1500.0, sep))
            segs.append((_f(rf[y, :, 1]), c))
            if sep > 0.0:
                segs.append((1500.0, sep))
            segs.append((_f(rf[y, :, 2]), c))
            if sep > 0.0:
                segs.append((1500.0, sep))
        segs.append((1200.0, s))
    elif cm == "ROBOT36":
        for y in range(th):
            r, g, b = rf[y, :, 0], rf[y, :, 1], rf[y, :, 2]
            yv = 0.299 * r + 0.587 * g + 0.114 * b
            cr = 0.5 + 0.5 * (r - yv) / 0.701
            cb = 0.5 + 0.5 * (b - yv) / 0.886
            is_even = (y % 2 == 0)
            segs.extend([
                (1200.0, 9.0), (1500.0, 3.0),
                (_f(yv), 88.0),
                (1500.0 if is_even else 2300.0, 4.5), (1900.0, 1.5),
                (_f(cr if is_even else cb), 44.0),
            ])
        segs.append((1200.0, 9.0))
    elif cm == "ROBOT72":
        for y in range(th):
            r, g, b = rf[y, :, 0], rf[y, :, 1], rf[y, :, 2]
            yv = 0.299 * r + 0.587 * g + 0.114 * b
            cr = 0.5 + 0.5 * (r - yv) / 0.701
            cb = 0.5 + 0.5 * (b - yv) / 0.886
            segs.extend([
                (1200.0, 9.0), (1500.0, 3.0),
                (_f(yv), 138.0),
                (1500.0, 4.5), (1900.0, 1.5), (_f(cr), 69.0),
                (2300.0, 4.5), (1900.0, 1.5), (_f(cb), 69.0),
            ])
        segs.append((1200.0, 9.0))
    else:  # PD modes
        s, p, c = lay["sync_ms"], lay["porch_ms"], lay["ch_ms"]
        for y in range(0, th, 2):
            y1_i = min(th - 1, y + 1)
            r0, g0, b0 = rf[y, :, 0], rf[y, :, 1], rf[y, :, 2]
            r1, g1, b1 = rf[y1_i, :, 0], rf[y1_i, :, 1], rf[y1_i, :, 2]
            yv0 = 0.299 * r0 + 0.587 * g0 + 0.114 * b0
            yv1 = 0.299 * r1 + 0.587 * g1 + 0.114 * b1
            ra, ga, ba = 0.5 * (r0 + r1), 0.5 * (g0 + g1), 0.5 * (b0 + b1)
            ya = 0.5 * (yv0 + yv1)
            cr = 0.5 + 0.5 * (ra - ya) / 0.701
            cb = 0.5 + 0.5 * (ba - ya) / 0.886
            segs.extend([
                (1200.0, s), (1500.0, p),
                (_f(yv0), c), (_f(cr), c), (_f(cb), c), (_f(yv1), c),
            ])
        segs.append((1200.0, s))

    # Append 60 ms silence/guard pad so linear-phase Hilbert filter flushes trailing sync
    segs.append((1500.0, 60.0))
    f_all = _emit_segs_f(segs, sr)
    return np.ascontiguousarray(np.sin(2.0 * np.pi * np.cumsum(f_all) / float(sr)), dtype=np.float32)


def encode_sstv_mode_test_card(sr: int = 12000, variant_label: str = "Martin M1 (VIS 44)", n_lines: int = 32) -> np.ndarray:
    """Encode an authentic VIS header + full-color SMPTE-style bar scanlines for any of the 22 SSTV modes."""
    mode_name = variant_label_to_sstv_mode(variant_label) or "Martin M1"
    w = SSTV_MODES[mode_name]["w"]
    bars = np.array([
        [255, 255, 255], [255, 255, 0], [0, 255, 255], [0, 255, 0],
        [255, 0, 255],   [255, 0, 0],   [0, 0, 255],   [0, 0, 0],
    ], dtype=np.uint8)
    row = np.repeat(bars, max(1, w // 8), axis=0)[:w]
    if len(row) < w:
        row = np.vstack([row, np.repeat(bars[-1:], w - len(row), axis=0)])
    img = np.broadcast_to(row[None, :, :], (max(2, int(n_lines)), w, 3)).copy()
    return _encode_rgb_lines_to_audio(img, sr, mode_name)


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
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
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
    tw, th = spec["w"], spec["h"]
    if rgb.shape[0] != th or rgb.shape[1] != tw:
        try:
            from PIL import Image
            rgb = np.asarray(Image.fromarray(rgb).resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)
        except Exception:
            yi = np.linspace(0, rgb.shape[0] - 1, th).astype(np.int32)
            xi = np.linspace(0, rgb.shape[1] - 1, tw).astype(np.int32)
            rgb = rgb[np.ix_(yi, xi)]
    return _encode_rgb_lines_to_audio(rgb, sr, mode_name)
