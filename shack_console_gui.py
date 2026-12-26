import datetime
import math
import os
import shutil
import sys
import queue
import threading
import time
import wave
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import numpy as np
import sounddevice as sd
from scipy.signal import stft as sp_stft, istft as sp_istft

from common.profiles import PROFILES, resolve_model_path
from auto_mode_detector import AutoModeDetector, MODE_TO_PROFILE_KEY
from shack import __version__
from shack.theme import PALETTE, WF_LUT, apply_dark_theme, ToolTip
import json
from tkinter import filedialog
from shack.rig_rotor import RigController, RotorController, BAND_PLAN, freq_to_band, bearing_and_distance, list_hamlib_models, list_serial_ports, get_mode_band_freq, get_ntp_offset_ms
from shack.sstv_engine import DEFAULT_SSTV_TEMPLATES, ensure_default_sstv_assets, render_sstv_composite, encode_sstv_rgb_image, SSTV_MODES, variant_label_to_sstv_mode
from modes.ft_js8_mode import make_ft8_js8_signal, make_ft4_ft2_signal
from modes.hell_mode import encode_hell_text
from modes.wspr_msk_mode import make_wspr_signal, make_msk144_signal
from shack.band_map import BandMapWidget, get_calling_freq, recommended_rig_mode
from shack.wwv_sync import WWVDecoder, TIME_STATION_FREQS, estimate_prop_delay_ms, synthesize_wwv_minute, set_linux_system_clock
from shack.dsp_filters import PassbandNotchFilter
from shack.dx_cluster import DXClusterClient
from shack.ml_studio import MLStudioWindow
from shack.aprs_map import APRSMapWidget, parse_aprs_position
from shack.sample_recorder import AutoSampleRecorder
from shack.adif_log import ADIFLogger, map_adif_mode
from shack.decoders import (
    MODE_VARIANTS,
    PACKET_DISPLAY_NAME,
    DEFAULT_PACKET_VARIANT_FOR_FAMILY,
    variant_to_packet_family,
    profile_family,
    create_ort_session,
    MultiChannelDecoder,
    encode_cw_text,
    encode_rtty_text,
    encode_psk_text,
    encode_ax25_packet,
    encode_sstv_test_card,
    encode_wefax_signal,
    encode_winlink_burst,
)
from modes.mfsk_modes import make_dominoex_signal, make_thor_signal, make_mfsk16_signal
from modes.mt63_mode import make_mt63_signal
from modes.olivia_mode import make_olivia_signal


DEFAULT_MACROS = [
    ("F1: CQ",     "CQ CQ DE <MYCALL> <MYCALL> <GRID> K"),
    ("F2: ANS",    "<CALL> DE <MYCALL> UR RST <RST> <RST> QTH <GRID> K"),
    ("F3: RST",    "<CALL> DE <MYCALL> R R UR <RST> TU K"),
    ("F4: QTH",    "DE <MYCALL> QTH GRID <GRID> K"),
    ("F5: 73",     "<CALL> DE <MYCALL> TU FER QSO 73 GL SK"),
    ("F6: BEACON", "VVV DE <MYCALL> BEACON <GRID> <FREQ> MHZ"),
]


class ShackConsoleGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"ML Radio Shack Console v{__version__} — Prefilter • Multi-Decode • CAT • Rotor • ADIF")
        self.root.geometry("1380x880")
        self.root.minsize(1140, 740)
        apply_dark_theme(self.root)
        self._closing = False
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.profile_names = list(PROFILES.keys())
        self._packet_family_to_profile: dict[str, str] = {}
        self.display_modes: list[str] = []
        _pkt_added = False
        for _pname in self.profile_names:
            _fam = profile_family(_pname)
            if _fam in ("vhf1200", "hf300", "pkt9600"):
                self._packet_family_to_profile[_fam] = _pname
                if not _pkt_added:
                    self.display_modes.append(PACKET_DISPLAY_NAME)
                    _pkt_added = True
            else:
                self.display_modes.append(_pname)

        self.rig = RigController()
        self.rotor = RotorController()
        self.logger = ADIFLogger("shack_log.adi")
        self.detector = AutoModeDetector("mode_classifier_v1.onnx", streak_needed=3)

        # Primary Tk state vars (profile_var holds display category; backend resolves via _backend_profile())
        self.profile_var = tk.StringVar(value=self.display_modes[0])
        self.tier_var = tk.StringVar(value="heavy")
        _init_var = (
            MODE_VARIANTS["packet"][0]
            if self.display_modes[0] == PACKET_DISPLAY_NAME
            else MODE_VARIANTS[profile_family(self.display_modes[0])][0]
        )
        self.variant_var = tk.StringVar(value=_init_var)
        self._active_sr: int | None = None
        self.decoder = MultiChannelDecoder(sr=int(PROFILES[self._backend_profile()].sr), max_channels=12)
        self.recorder = AutoSampleRecorder()
        self.auto_rec_var = tk.BooleanVar(value=False)
        self.auto_pkt_var = tk.BooleanVar(value=True)
        self._wf_lut_rgb = np.array([[int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)] for c in WF_LUT], dtype=np.uint8)
        self.auto_var = tk.BooleanVar(value=False)
        self.lock_auto_var = tk.BooleanVar(value=False)
        self.multi_var = tk.BooleanVar(value=True)
        self.bypass_var = tk.BooleanVar(value=False)
        self.wet_var = tk.DoubleVar(value=100.0)
        self.tx_drive_var = tk.DoubleVar(value=45.0)
        self.auto_qsy_var = tk.BooleanVar(value=True)
        self.wspr_cycle_var = tk.StringVar(value='WSPR Slot: 0 / 120s')
        self.custom_model_overrides: dict[str, str] = {}
        self.wwv_dec = WWVDecoder(sr=12000)
        self.wwv_active_var = tk.BooleanVar(value=False)
        self.wwv_clock_offset_sec = 0.0
        self.wwv_prop_ms_var = tk.DoubleVar(value=estimate_prop_delay_ms('EL96'))
        self.wwv_pause_ntp_var = tk.BooleanVar(value=True)
        self.wwv_status_var = tk.StringVar(value='WWV Monitor OFF — tune 5/10/15 MHz AM & enable.')
        self.wwv_bits_var = tk.StringVar(value='BCD: --')
        self.pb_filter = PassbandNotchFilter(sr=12000)
        self.bp_en_var = tk.BooleanVar(value=False)
        self.notch_en_var = tk.BooleanVar(value=False)
        self.notch_hz_var = tk.DoubleVar(value=1000.0)
        self.dx_host_var = tk.StringVar(value='dxc.nc7j.com:7373')
        self.dx_spots: list[tuple[float, str]] = []
        self.dx_client = DXClusterClient(on_spot=self._on_dx_spot, on_status=lambda m: self.root.after(0, lambda: self.status_var.set(m)))
        self.qso_sig_var = tk.StringVar(value='')
        self.qso_sig_info_var = tk.StringVar(value='')
        self.squelch_db_var = tk.DoubleVar(value=-60.0)
        self.tx_rsid_var = tk.BooleanVar(value=True)
        self.rtty_usos_var = tk.BooleanVar(value=True)
        self.rtty_rev_var = tk.BooleanVar(value=False)
        self.cw_wpm_var = tk.IntVar(value=20)
        self.cw_pitch_var = tk.IntVar(value=700)

        self.my_call_var = tk.StringVar(value="N0CALL")
        self.my_grid_var = tk.StringVar(value="EL96")
        self.offset_hz_var = tk.DoubleVar(value=1500.0)
        self.vfo_var = tk.StringVar(value="14.074.000 MHz")
        self.rig_mode_var = tk.StringVar(value="USB  20m")
        self.meter_var = tk.StringVar(value="IN: -inf | OUT: -inf | Conf: --")
        self.status_var = tk.StringVar(value="Ready — Press F12 for Operator Manual.")

        # CAT / Rotor / Log vars
        self.rig_backend_var = tk.StringVar(value="rigctld")
        self.rig_addr_var = tk.StringVar(value="127.0.0.1:4532")
        self.rot_addr_var = tk.StringVar(value="127.0.0.1:4533")
        self.rot_grid_var = tk.StringVar(value="FN31")
        self.rot_info_var = tk.StringVar(value="Az: 0.0° | El: 0.0° | Offline")

        self.qso_call_var = tk.StringVar()
        self.qso_rst_s_var = tk.StringVar(value="599")
        self.qso_rst_r_var = tk.StringVar(value="599")
        self.qso_grid_var = tk.StringVar()
        self.qso_name_var = tk.StringVar()
        self.qso_notes_var = tk.StringVar()
        self.dupe_var = tk.StringVar(value="")

        # Mode-specific state
        self.wl_target_var = tk.StringVar(value="W1AW-10")
        self.wl_session_type = tk.StringVar(value="Winlink RMS")
        self.wl_state_var = tk.StringVar(value="DISCONNECTED")
        self.wl_to_var = tk.StringVar(value="N0CALL@winlink.org")
        self.wl_subj_var = tk.StringVar(value="Check-in")
        self.wl_outbox: list[dict] = []

        self.pkt_from_var = tk.StringVar(value="N0CALL-7")
        self.pkt_to_var = tk.StringVar(value="APRS")
        self.pkt_path_var = tk.StringVar(value="WIDE1-1,WIDE2-1")
        self.pkt_type_var = tk.StringVar(value="Status")

        # Thread-safe in-stream TX buffer (eliminates PortAudio sd.play() tcache heap crash!)
        self._tx_lock = threading.Lock()
        self._tx_stream_lock = threading.Lock()
        self._tx_buf = np.zeros(0, dtype=np.float32)
        self._tx_pos = 0
        self._tx_active = False

        # UTC clock & NTP offset vars
        self.utc_var = tk.StringVar(value="UTC --:--:--")
        self.ntp_var = tk.StringVar(value="NTP: --")
        self._last_ntp_check = 0.0

        # QSSTV-style image folder & template vars
        ensure_default_sstv_assets()
        self.sstv_dir_var = tk.StringVar(value=os.path.abspath("sstv_images"))
        self.sstv_img_path: str | None = None
        self.sstv_tmpl_var = tk.StringVar(value="CQ SSTV")
        self.sstv_top_var = tk.StringVar(value=DEFAULT_SSTV_TEMPLATES["CQ SSTV"]["top_text"])
        self.sstv_bot_var = tk.StringVar(value=DEFAULT_SSTV_TEMPLATES["CQ SSTV"]["bottom_text"])
        self.sstv_comp_rgb: np.ndarray | None = None

        # FT8 / FT4 / FT2 / JS8 sync state
        self.ft_tx_even_var = tk.BooleanVar(value=True)
        self.ft_autoseq_var = tk.BooleanVar(value=True)
        self.ft_hb_var = tk.BooleanVar(value=False)
        self.ft_tx_msg_var = tk.StringVar(value="CQ N0CALL EL96")
        self.ft_cycle_var = tk.StringVar(value="Cycle: 0.0 / 15.0s")

        # Hellschreiber scrolling paper-tape buffer (42px tall x 640px wide, 3x vertical scale)
        self.hell_w = 560
        self.hell_h = 42
        self.hell_tape = np.full((14, self.hell_w), 14, dtype=np.uint8)

        self.rx_recording = False
        self.rx_rec_frames: list[np.ndarray] = []
        self.dvk_buffers: dict[str, np.ndarray] = {}

        # Thread-safe mirror of Tk vars (NEVER call tk.Variable.get() inside sounddevice callback!)
        self._rt = {
            "profile": self._backend_profile(),
            "tier": self.tier_var.get(),
            "auto": False,
            "lock_auto": False,
            "multi": True,
            "bypass": False,
            "wet": 1.0,
            "squelch_db": -60.0,
            "recording": False,
            "auto_rec": False,
            "auto_pkt": True,
            "wwv_on": False,
            "bp_en": False,
            "notch_en": False,
            "notch_hz": 1000.0,
        }
        for var in (self.profile_var, self.tier_var, self.auto_var, self.lock_auto_var, self.multi_var, self.bypass_var, self.wet_var, self.squelch_db_var, self.auto_rec_var, self.auto_pkt_var, self.wwv_active_var, self.bp_en_var, self.notch_en_var, self.notch_hz_var):
            var.trace_add("write", lambda *_: self._sync_rt())

        self.sessions = {}
        self.session_tiers = {}
        self._ola_tail = None
        self.stream = None
        self.audio_q = queue.Queue(maxsize=6)
        self.wf_w, self.wf_h = 220, 76
        self.wf_rows = np.zeros((self.wf_h, self.wf_w), dtype=np.uint8)
        self.img_row = 0

        self.in_devs, self.out_devs = self._enumerate_audio_devices()
        self.in_dev_var = tk.StringVar(value=self.in_devs[0] if self.in_devs else "Default")
        self.out_dev_var = tk.StringVar(value=self.out_devs[0] if self.out_devs else "Default")

        self.detector.set_tier(self.tier_var.get())
        self.decoder.configure(self._backend_profile(), int(PROFILES[self._backend_profile()].sr), self.variant_var.get())

        self._build_cat_bar()
        self._build_dsp_bar()
        self._build_main_workspace()
        self._build_status_bar()
        self._bind_hotkeys()

        self._load_config()
        self._refresh_log_table()
        self._start_cat_poller()
        self.root.after(75, self._ui_tick)

    def _backend_profile(self, display_mode: str | None = None, variant: str | None = None) -> str:
        """Map UI display category + variant to the exact backend PROFILES key."""
        disp = display_mode if display_mode is not None else self.profile_var.get()
        if disp == PACKET_DISPLAY_NAME:
            var = variant if variant is not None else self.variant_var.get()
            pfam = variant_to_packet_family(var)
            if pfam in self._packet_family_to_profile:
                return self._packet_family_to_profile[pfam]
            return next(iter(self._packet_family_to_profile.values()))
        return disp

    def _apply_auto_profile(self, backend_key: str):
        fam = profile_family(backend_key)
        if fam in ("vhf1200", "hf300", "pkt9600"):
            self.profile_var.set(PACKET_DISPLAY_NAME)
            self.variant_var.set(DEFAULT_PACKET_VARIANT_FOR_FAMILY[fam])
            self._on_mode_change(preserve_variant=True)
        else:
            self.profile_var.set(backend_key)
            self._on_mode_change()

    def _restart_audio_if_sr_changed(self, target_sr: int):
        if self.stream is not None and self._active_sr is not None and self._active_sr != target_sr:
            self._toggle_audio()
            self._toggle_audio()

    def _sync_rt(self):
        if self._closing:
            return
        try:
            self._rt["profile"] = self._backend_profile()
            self._rt["tier"] = self.tier_var.get()
            self._rt["auto"] = bool(self.auto_var.get())
            self._rt["lock_auto"] = bool(self.lock_auto_var.get())
            self._rt["multi"] = bool(self.multi_var.get())
            self._rt["bypass"] = bool(self.bypass_var.get())
            self._rt["wet"] = float(self.wet_var.get()) / 100.0
            self._rt["squelch_db"] = float(self.squelch_db_var.get())
            self._rt["recording"] = bool(self.rx_recording)
            self._rt["auto_rec"] = bool(self.auto_rec_var.get())
            self._rt["auto_pkt"] = bool(self.auto_pkt_var.get())
            self.recorder.set_enabled(self._rt["auto_rec"])
            self._rt["wwv_on"] = bool(self.wwv_active_var.get())
            self._rt["bp_en"] = bool(self.bp_en_var.get())
            self._rt["notch_en"] = bool(self.notch_en_var.get())
            self._rt["notch_hz"] = float(self.notch_hz_var.get())
        except Exception:
            pass

    def _on_close(self):
        self._closing = True
        self._save_config()
        self.dx_client.disconnect()
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        if self.rig.connected and self.rig.ptt:
            self.rig.set_ptt(False)
        self.root.destroy()

    def _enumerate_audio_devices(self):
        ins, outs = ["Default"], ["Default"]
        try:
            for idx, d in enumerate(sd.query_devices()):
                label = f"{idx}: {d['name'][:34]}"
                if d["max_input_channels"] > 0:
                    ins.append(label)
                if d["max_output_channels"] > 0:
                    outs.append(label)
        except Exception:
            pass
        return ins, outs

    def _parse_dev_idx(self, label: str):
        if not label or label == "Default":
            return None
        try:
            return int(label.split(":", 1)[0])
        except Exception:
            return None

    # --- TOP BARS ---

    def _build_cat_bar(self):
        bar = ttk.Frame(self.root, style="Card.TFrame", padding=(10, 6))
        bar.pack(fill="x", padx=8, pady=(8, 4))

        vfo_box = ttk.Frame(bar, style="Card.TFrame")
        vfo_box.pack(side="left", padx=(0, 12))
        ttk.Label(vfo_box, textvariable=self.vfo_var, style="VFO.TLabel", padding=(10, 2)).pack(side="left")
        ttk.Label(vfo_box, textvariable=self.rig_mode_var, style="Muted.TLabel").pack(side="left", padx=(8, 10))
        self.smeter_canvas = tk.Canvas(vfo_box, width=116, height=22, bg=PALETTE["input"], highlightthickness=1, highlightbackground=PALETTE["border"])
        self.smeter_canvas.pack(side="left", padx=(0, 4))
        ToolTip(self.smeter_canvas, "Live S-Meter (CAT strength when connected, or RX audio level when offline).")



        cat_box = ttk.Frame(bar, style="Card.TFrame")
        cat_box.pack(side="left", padx=10)
        ttk.Combobox(cat_box, textvariable=self.rig_backend_var, values=["hamlib", "rigctld", "flrig", "offline"], state="readonly", width=8).pack(side="left", padx=2)
        ttk.Entry(cat_box, textvariable=self.rig_addr_var, width=14).pack(side="left", padx=2)
        self.rig_btn = ttk.Button(cat_box, text="Connect CAT", command=self._toggle_rig)
        self.rig_btn.pack(side="left", padx=2)
        hl_btn = ttk.Button(cat_box, text="Hamlib Radio...", command=self._open_hamlib_dialog)
        hl_btn.pack(side="left", padx=2)
        ToolTip(hl_btn, "Select any Hamlib radio model, serial port, baud rate, PTT/DCD type, CI-V address & options directly.")
        ToolTip(self.rig_btn, "Connect Hamlib rigctld (:4532) or Flrig XML-RPC (:12345).")

        right_box = ttk.Frame(bar, style="Card.TFrame")
        right_box.pack(side="right")
        self.ptt_btn = ttk.Button(right_box, text="PTT OFF", command=self._toggle_ptt)
        self.ptt_btn.pack(side="left", padx=3)
        ttk.Button(right_box, text="ABORT (Esc)", style="Danger.TButton", command=self._abort_tx).pack(side="left", padx=3)
        ml_btn = ttk.Button(right_box, text="ML Studio (Ctrl+U)", style="Accent.TButton", command=self._open_ml_studio)
        ml_btn.pack(side="left", padx=3)
        ToolTip(ml_btn, "Open in-app ML Studio: inspect/quantize/train/benchmark & hot-swap ONNX models.")
        ttk.Button(right_box, text="Manual (F12)", command=self._open_manual).pack(side="left", padx=3)

        # Dedicated 13-Band Quick Selector + UTC/NTP Clock Bar
        band_row = ttk.Frame(self.root, style="Card.TFrame", padding=(10, 3))
        band_row.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Label(band_row, text="Bands:", style="Muted.TLabel").pack(side="left", padx=(0, 4))
        for bname, _, _, _ in BAND_PLAN:
            lbl = ".70m" if bname == "70cm" else bname
            btn = ttk.Button(band_row, text=lbl, width=5, command=lambda bn=bname: self._jump_band(bn))
            btn.pack(side="left", padx=1)
            ToolTip(btn, f"Jump VFO to {bname} calling frequency for the active mode.")
        cb_aq = ttk.Checkbutton(band_row, text="Auto-QSY", variable=self.auto_qsy_var)
        cb_aq.pack(side="left", padx=(10, 4))
        ToolTip(cb_aq, "Automatically tune VFO & sideband to the active mode's calling frequency when changing modes or bands.")
        self.ntp_lbl = ttk.Label(band_row, textvariable=self.ntp_var, style="Muted.TLabel", font=("Monospace", 9))
        self.ntp_lbl.pack(side="right", padx=(10, 2))
        ToolTip(self.ntp_lbl, "System NTP clock offset. FT8 needs ±200 ms, FT4 ±100 ms, FT2 ±50 ms.")
        ttk.Label(band_row, textvariable=self.utc_var, style="Card.TLabel", foreground=PALETTE["amber"], font=("Monospace", 10, "bold")).pack(side="right", padx=(6, 4))

    def _build_dsp_bar(self):
        bar = ttk.Frame(self.root, style="Card.TFrame", padding=(10, 6))
        bar.pack(fill="x", padx=8, pady=(0, 4))

        ttk.Label(bar, text="In:", style="Muted.TLabel").pack(side="left")
        ttk.Combobox(bar, textvariable=self.in_dev_var, values=self.in_devs, state="readonly", width=16).pack(side="left", padx=(2, 6))
        ttk.Label(bar, text="Out:", style="Muted.TLabel").pack(side="left")
        ttk.Combobox(bar, textvariable=self.out_dev_var, values=self.out_devs, state="readonly", width=16).pack(side="left", padx=(2, 8))

        ttk.Label(bar, text="Mode:", style="Muted.TLabel").pack(side="left")
        mcb = ttk.Combobox(bar, textvariable=self.profile_var, values=self.display_modes, state="readonly", width=18)
        mcb.pack(side="left", padx=(2, 6))
        mcb.bind("<<ComboboxSelected>>", self._on_mode_change)

        ttk.Label(bar, text="Tier:", style="Muted.TLabel").pack(side="left")
        tcb = ttk.Combobox(bar, textvariable=self.tier_var, values=["light", "heavy"], state="readonly", width=7)
        tcb.pack(side="left", padx=(2, 8))
        tcb.bind("<<ComboboxSelected>>", self._on_tier_change)
        ToolTip(tcb, "light = fast V1/V2 CPU models.\nheavy = V3 Complex STFT / TCN+BiGRU models (automatic fallback to light).")

        for text, var, tip in [
            ("Auto", self.auto_var, "Auto-Mode Classifier (Ctrl+A)"),
            ("Lock", self.lock_auto_var, "Freeze auto-switching mid-QSO (Ctrl+K)"),
            ("Multi", self.multi_var, "Simultaneous multi-channel decode (Ctrl+M)"),
            ("Bypass", self.bypass_var, "Raw audio passthrough for A/B compare (Ctrl+B)"),
            ("Auto-Rec", self.auto_rec_var, "Automatically record raw+denoised training clips to training_captures/<mode>/ when signal activity or decodes occur"),
            ("BP", self.bp_en_var, "300–2800 Hz 4th-order passband filter"),
            ("Notch", self.notch_en_var, "Manual QRM Notch filter — right-click anywhere on the waterfall to slice out a carrier!"),
        ]:
            cb = ttk.Checkbutton(bar, text=text, variable=var)
            cb.pack(side="left", padx=3)
            ToolTip(cb, tip)

        ttk.Label(bar, text="Wet:", style="Muted.TLabel").pack(side="left", padx=(6, 2))
        ws = ttk.Scale(bar, from_=0.0, to=100.0, variable=self.wet_var, length=80)
        ws.pack(side="left", padx=(0, 8))
        ToolTip(ws, "Wet/Dry Mix: 100% = pure AI denoised, 0% = raw receiver audio.")
        ttk.Label(bar, text="TX:", style="Muted.TLabel").pack(side="left", padx=(2, 2))
        txs = ttk.Scale(bar, from_=10.0, to=100.0, variable=self.tx_drive_var, length=62)
        txs.pack(side="left", padx=(0, 8))
        ToolTip(txs, "Software TX Audio Drive Trim (10–100%). Adjust to keep transceiver ALC at zero.")

        self.start_btn = ttk.Button(bar, text="Start Audio", style="Sage.TButton", command=self._toggle_audio)
        self.start_btn.pack(side="left", padx=4)

        ttk.Label(bar, textvariable=self.meter_var, style="Card.TLabel", font=("Monospace", 9)).pack(side="right")

    # --- WORKSPACE & SIDEBAR ---

    def _build_main_workspace(self):
        pw = ttk.PanedWindow(self.root, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=8, pady=4)

        left = ttk.Frame(pw)
        pw.add(left, weight=3)

        scopes = ttk.Frame(left)
        scopes.pack(fill="x", pady=(0, 6))

        osc_lf = ttk.LabelFrame(scopes, text="OSCILLOSCOPE  (Blue: Raw  •  Sage: AI Denoised)")
        osc_lf.pack(side="left", fill="both", expand=True, padx=(0, 4))
        self.osc_canvas = tk.Canvas(osc_lf, width=360, height=150, bg=PALETTE["input"], highlightthickness=0)
        self.osc_canvas.pack(fill="both", expand=True, padx=4, pady=4)

        wf_lf = ttk.LabelFrame(scopes, text="CLICKABLE WATERFALL  (300–3000 Hz  •  Click to Tune Cursor)")
        wf_lf.pack(side="left", fill="both", expand=True, padx=(4, 0))
        self.wf_canvas = tk.Canvas(wf_lf, width=480, height=160, bg=PALETTE["input"], highlightthickness=0, cursor="crosshair")
        self.wf_canvas.pack(fill="both", expand=True, padx=4, pady=4)
        self.wf_w, self.wf_h = 480, 142
        self.wf_rows = np.zeros((self.wf_h, self.wf_w), dtype=np.uint8)
        self.wf_img = tk.PhotoImage(width=self.wf_w, height=self.wf_h)
        self.wf_item = self.wf_canvas.create_image(0, 0, anchor="nw", image=self.wf_img)
        self.wf_canvas.bind("<Button-1>", self._on_waterfall_click)
        self.wf_canvas.bind("<Button-3>", self._on_waterfall_notch)
        self.wf_canvas.bind("<Configure>", self._on_wf_resize)

        self.dynamic_frame = ttk.LabelFrame(left, text="MODE WORKSPACE")
        self.dynamic_frame.pack(fill="both", expand=True)
        self._rebuild_dynamic_panel(self.profile_var.get())

        right = ttk.Notebook(pw, width=410)
        pw.add(right, weight=1)
        self._build_heard_tab(right)
        self._build_log_tab(right)
        self._build_rotor_tab(right)
        self._build_bandmap_tab(right)
        self._build_wwv_tab(right)
        self._build_dx_tab(right)

    def _build_heard_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=8)
        nb.add(tab, text="Heard Stations")
        ttk.Label(tab, text="Auto-extracted from multi-decode (double-click to log & steer rotor):", style="Muted.TLabel").pack(anchor="w", pady=(0, 6))
        cols = ("utc", "call", "hz", "snr", "grid", "az")
        self.heard_tree = ttk.Treeview(tab, columns=cols, show="headings", height=16)
        for c, txt, w in [("utc", "UTC", 62), ("call", "Callsign", 82), ("hz", "Hz", 50), ("snr", "SNR", 48), ("grid", "Grid", 54), ("az", "Az°", 48)]:
            self.heard_tree.heading(c, text=txt)
            self.heard_tree.column(c, width=w, anchor="center")
        self.heard_tree.pack(fill="both", expand=True)
        self.heard_tree.bind("<Double-1>", self._on_heard_select)

        my_bar = ttk.Frame(tab, style="Card.TFrame")
        my_bar.pack(fill="x", pady=(8, 0))
        ttk.Label(my_bar, text="My Call:", style="Muted.TLabel").pack(side="left")
        ttk.Entry(my_bar, textvariable=self.my_call_var, width=9).pack(side="left", padx=(2, 8))
        ttk.Label(my_bar, text="My Grid:", style="Muted.TLabel").pack(side="left")
        ttk.Entry(my_bar, textvariable=self.my_grid_var, width=7).pack(side="left", padx=2)
        ttk.Button(my_bar, text="Clear", command=self._clear_heard).pack(side="right")

    def _build_log_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=8)
        nb.add(tab, text="QSO Log (ADIF)")
        form = ttk.Frame(tab, style="Card.TFrame")
        form.pack(fill="x", pady=(0, 6))
        rows = [
            ("Callsign:", self.qso_call_var, "Grid:", self.qso_grid_var),
            ("RST Sent:", self.qso_rst_s_var, "RST Rcvd:", self.qso_rst_r_var),
            ("Name:", self.qso_name_var, "Notes:", self.qso_notes_var),
            ("SIG (POTA):", self.qso_sig_var, "Ref (US-xxxx):", self.qso_sig_info_var),
        ]
        for r_i, (l1, v1, l2, v2) in enumerate(rows):
            ttk.Label(form, text=l1, style="Muted.TLabel").grid(row=r_i, column=0, sticky="w", pady=2)
            ttk.Entry(form, textvariable=v1, width=12).grid(row=r_i, column=1, sticky="ew", padx=4, pady=2)
            if r_i == 0:
                v1.trace_add("write", lambda *_: self._check_dupe())
            ttk.Label(form, text=l2, style="Muted.TLabel").grid(row=r_i, column=2, sticky="w", padx=(6, 0), pady=2)
            ttk.Entry(form, textvariable=v2, width=14).grid(row=r_i, column=3, sticky="ew", padx=4, pady=2)
        form.columnconfigure(1, weight=1)
        form.columnconfigure(3, weight=1)

        btns = ttk.Frame(tab, style="Card.TFrame")
        btns.pack(fill="x", pady=(2, 6))
        ttk.Button(btns, text="Log QSO (Ctrl+L)", style="Accent.TButton", command=self._log_qso).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Export CSV", command=self._export_csv).pack(side="left")
        ttk.Label(btns, textvariable=self.dupe_var, style="Card.TLabel", foreground=PALETTE["amber"]).pack(side="right")

        cols = ("date", "utc", "call", "band", "mode", "rst", "grid")
        self.log_tree = ttk.Treeview(tab, columns=cols, show="headings", height=14)
        for c, txt, w in [("date", "Date", 68), ("utc", "UTC", 54), ("call", "Call", 72), ("band", "Band", 44), ("mode", "Mode", 54), ("rst", "RST", 42), ("grid", "Grid", 50)]:
            self.log_tree.heading(c, text=txt)
            self.log_tree.column(c, width=w, anchor="center")
        self.log_tree.pack(fill="both", expand=True)

    def _build_rotor_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=8)
        nb.add(tab, text="Rotor (rotctld)")
        top = ttk.Frame(tab, style="Card.TFrame")
        top.pack(fill="x", pady=(0, 8))
        ttk.Entry(top, textvariable=self.rot_addr_var, width=16).pack(side="left", padx=(0, 4))
        self.rot_btn = ttk.Button(top, text="Connect Rotor", command=self._toggle_rotor)
        self.rot_btn.pack(side="left", padx=2)
        ttk.Button(top, text="STOP", style="Danger.TButton", command=self.rotor.stop).pack(side="right")

        self.compass = tk.Canvas(tab, width=220, height=220, bg=PALETTE["input"], highlightthickness=1, highlightbackground=PALETTE["border"])
        self.compass.pack(pady=6)
        self._draw_compass(0.0, None)
        ttk.Label(tab, textvariable=self.rot_info_var, style="Card.TLabel", font=("Monospace", 9)).pack(pady=4)

        ctl = ttk.Frame(tab, style="Card.TFrame")
        ctl.pack(fill="x", pady=6)
        ttk.Label(ctl, text="Target Grid:", style="Muted.TLabel").pack(side="left")
        ttk.Entry(ctl, textvariable=self.rot_grid_var, width=8).pack(side="left", padx=4)
        ttk.Button(ctl, text="Point SP", style="Accent.TButton", command=lambda: self._steer_grid(False)).pack(side="left", padx=3)
        ttk.Button(ctl, text="Point LP", command=lambda: self._steer_grid(True)).pack(side="left", padx=3)

    def _build_bandmap_tab(self, nb: ttk.Notebook):
        self.band_map = BandMapWidget(nb, on_qsy_cb=self._on_bandmap_qsy)
        nb.add(self.band_map, text="Band Plan / Map")

    def _on_bandmap_qsy(self, freq_hz: float, rig_mode: str | None, label: str):
        self._set_rig_freq(freq_hz)
        if rig_mode:
            self.rig.set_mode(rig_mode)
            self._update_vfo_display()
        self.status_var.set(f"Band Map QSY -> {freq_hz / 1e6:.4f} MHz ({label})")

    def _build_wwv_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=8)
        nb.add(tab, text="WWV Clock")

        ttk.Label(tab, text="NIST WWV / WWVH / CHU Radio Clock Sync:", style="Card.TLabel", foreground=PALETTE["amber"], font=("TkDefaultFont", 9, "bold")).pack(anchor="w", pady=(0, 4))

        fgrid = ttk.Frame(tab, style="Card.TFrame")
        fgrid.pack(fill="x", pady=(0, 6))
        for idx, (lbl, fhz, rmode) in enumerate(TIME_STATION_FREQS):
            ttk.Button(fgrid, text=lbl, width=13, command=lambda f=fhz, m=rmode, l=lbl: self._tune_wwv(f, m, l)).grid(row=idx // 3, column=idx % 3, padx=2, pady=2, sticky="ew")
        for c in range(3):
            fgrid.columnconfigure(c, weight=1)

        ctl = ttk.Frame(tab, style="Card.TFrame")
        ctl.pack(fill="x", pady=4)
        ttk.Checkbutton(ctl, text="Enable WWV Decoder", variable=self.wwv_active_var).pack(side="left", padx=2)
        ttk.Label(ctl, text="Prop (ms):", style="Muted.TLabel").pack(side="left", padx=(8, 2))
        ttk.Entry(ctl, textvariable=self.wwv_prop_ms_var, width=6).pack(side="left")
        ttk.Button(ctl, text="Est QTH", command=self._est_wwv_prop).pack(side="left", padx=4)

        ttk.Label(tab, textvariable=self.wwv_status_var, style="Card.TLabel", font=("Monospace", 9), wraplength=380).pack(anchor="w", pady=(6, 2))
        ttk.Label(tab, textvariable=self.wwv_bits_var, style="Muted.TLabel", font=("Monospace", 8), wraplength=380).pack(anchor="w", pady=(0, 8))

        btns = ttk.Frame(tab, style="Card.TFrame")
        btns.pack(fill="x", pady=4)
        ttk.Button(btns, text="Soft-Sync App Clock", style="Sage.TButton", command=self._wwv_soft_sync).pack(side="left", padx=2)
        ttk.Button(btns, text="Set Linux Clock (Root)", style="Accent.TButton", command=self._wwv_hard_sync).pack(side="left", padx=4)
        ttk.Button(btns, text="Reset Offset", command=self._wwv_reset_offset).pack(side="right", padx=2)

        opts = ttk.Frame(tab, style="Card.TFrame")
        opts.pack(fill="x", pady=(4, 4))
        ttk.Checkbutton(opts, text="Pause NTP (timedatectl) before setting OS clock", variable=self.wwv_pause_ntp_var).pack(side="left")
        ttk.Button(tab, text="Run Offline WWV Loopback Self-Test", command=self._wwv_self_test).pack(fill="x", pady=(6, 0))

    def _tune_wwv(self, freq_hz: float, rmode: str, label: str):
        self.wwv_active_var.set(True)
        self.wwv_dec.reset()
        self.rig.set_mode(rmode)
        self._set_rig_freq(freq_hz)
        self.status_var.set(f"WWV Monitor ON — tuned {label} ({freq_hz/1e6:.3f} MHz {rmode})")

    def _est_wwv_prop(self):
        ms = estimate_prop_delay_ms(self.my_grid_var.get(), self.wwv_dec.station if self.wwv_dec.station == "WWVH" else "WWV")
        self.wwv_prop_ms_var.set(ms)
        self.status_var.set(f"Estimated skywave delay from {self.wwv_dec.station} to {self.my_grid_var.get()}: {ms:.2f} ms")

    def _compute_wwv_offset(self) -> float | None:
        prop_s = float(self.wwv_prop_ms_var.get() or 0.0) / 1000.0
        if self.wwv_dec.total_offset_sec is not None:
            return self.wwv_dec.total_offset_sec + prop_s
        if self.wwv_dec.tick_offset_ms is not None:
            return (self.wwv_dec.tick_offset_ms / 1000.0) + prop_s
        return None

    def _wwv_soft_sync(self):
        off = self._compute_wwv_offset()
        if off is None:
            messagebox.showwarning("No WWV Lock", "Enable WWV Decoder and wait for 1 Hz ticks or a 60s BCD frame first.")
            return
        self.wwv_clock_offset_sec = off
        self.status_var.set(f"App UTC/FT8/ADIF clock offset synced to WWV ({off*1000.0:+.1f} ms)")

    def _wwv_hard_sync(self):
        off = self._compute_wwv_offset()
        if off is None:
            messagebox.showwarning("No WWV Lock", "Enable WWV Decoder and lock onto WWV ticks or BCD time before setting OS clock.")
            return
        target = datetime.datetime.fromtimestamp(time.time() + off, tz=datetime.timezone.utc)
        if not messagebox.askyesno("Set System Clock", f"Set Linux system UTC clock to:\n{target.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} UTC\n(Delta: {off*1000.0:+.1f} ms)?"):
            return
        ok, msg = set_linux_system_clock(target, pause_ntp=self.wwv_pause_ntp_var.get())
        if ok:
            self.wwv_clock_offset_sec = 0.0
            messagebox.showinfo("WWV Clock Synced", msg)
        else:
            messagebox.showwarning("System Clock Sync", msg)
        self.status_var.set(msg)

    def _wwv_reset_offset(self):
        self.wwv_clock_offset_sec = 0.0
        self.wwv_dec.reset()
        self.status_var.set("WWV offset reset to 0.0 ms (using system clock).")

    def _wwv_self_test(self):
        now_min = datetime.datetime.now(datetime.timezone.utc).replace(second=0, microsecond=0)
        wav = synthesize_wwv_minute(now_min, sr=12000, station="WWV")
        test_dec = WWVDecoder(sr=12000)
        t0 = now_min.timestamp()
        for i in range(0, len(wav), 2400):
            seg = wav[i:i + 2400]
            test_dec.feed(seg, wall_time_end=t0 + (i + len(seg)) / 12000.0)
        if test_dec.decoded_utc is not None:
            self.wwv_status_var.set(f"SELF-TEST PASS: {test_dec.station} decoded {test_dec.decoded_utc.strftime('%Y-%m-%d %H:%M:%S')}Z (tick err {test_dec.tick_offset_ms:+.1f} ms)")
        else:
            self.wwv_status_var.set("SELF-TEST FAIL: BCD frame not locked.")

    def _build_dx_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=6)
        nb.add(tab, text="DX Cluster")
        bar = ttk.Frame(tab, style="Card.TFrame")
        bar.pack(fill="x", pady=(0, 6))
        ttk.Entry(bar, textvariable=self.dx_host_var, width=20).pack(side="left", padx=(0, 4))
        self.dx_btn = ttk.Button(bar, text="Connect", style="Accent.TButton", command=self._toggle_dx)
        self.dx_btn.pack(side="left", padx=2)
        ttk.Button(bar, text="Clear", command=self._clear_dx).pack(side="right")

        cols = ("utc", "freq", "call", "spotter", "note")
        self.dx_tree = ttk.Treeview(tab, columns=cols, show="headings", height=16)
        for c, txt, w in [("utc", "UTC", 46), ("freq", "MHz", 72), ("call", "DX Call", 78), ("spotter", "De", 68), ("note", "Comment", 130)]:
            self.dx_tree.heading(c, text=txt)
            self.dx_tree.column(c, width=w, anchor="w" if c == "note" else "center")
        self.dx_tree.pack(fill="both", expand=True)
        self.dx_tree.bind("<Double-1>", self._on_dx_click)

    def _toggle_dx(self):
        if self.dx_client.connected:
            self.dx_client.disconnect()
            self.dx_btn.config(text="Connect")
            return
        addr = self.dx_host_var.get().strip()
        host, port = (addr.split(":", 1) if ":" in addr else (addr, "7373"))
        self.dx_client.connect(host, int(port), self.my_call_var.get() or "N0CALL")
        self.dx_btn.config(text="Disconnect")

    def _clear_dx(self):
        self.dx_spots.clear()
        for i in self.dx_tree.get_children():
            self.dx_tree.delete(i)

    def _on_dx_spot(self, spot: dict):
        if self._closing:
            return
        def _ins():
            self.dx_tree.insert("", 0, values=(spot["utc"], f"{spot['freq_hz']/1e6:.4f}", spot["call"], spot["spotter"], spot["comment"][:32]))
            for iid in self.dx_tree.get_children()[150:]:
                self.dx_tree.delete(iid)
            self.dx_spots.append((spot["freq_hz"], spot["call"]))
            self.dx_spots = self.dx_spots[-60:]
            if hasattr(self, "band_map") and self.band_map.winfo_exists():
                self.band_map.update_state(self.rig.freq_hz, spots=self.dx_spots)
        self.root.after(0, _ins)

    def _on_dx_click(self, _e=None):
        sel = self.dx_tree.selection()
        if not sel:
            return
        vals = self.dx_tree.item(sel[0], "values")
        if len(vals) >= 3:
            hz = float(vals[1]) * 1e6
            self._set_rig_freq(hz)
            self.qso_call_var.set(vals[2])
            self.status_var.set(f"DX Spot QSY -> {vals[2]} on {vals[1]} MHz")

    def _open_ml_studio(self):
        MLStudioWindow(self)

    def _on_waterfall_notch(self, event):
        hz = 300.0 + (np.clip(event.x, 0, self.wf_w) / float(self.wf_w)) * 2700.0
        self.notch_hz_var.set(float(hz))
        self.notch_en_var.set(True)
        self.status_var.set(f"Manual QRM Notch filter engaged @ {int(hz)} Hz (uncheck Notch to disable)")

    def _build_status_bar(self):
        ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(10, 4)).pack(fill="x", side="bottom")

    # --- MODE-AUTHENTIC DYNAMIC PANELS ---

    def _build_variant_header(self, fam: str, extra_builder=None):
        hbar = ttk.Frame(self.dynamic_frame, style="Card.TFrame", padding=(8, 6))
        hbar.pack(fill="x", padx=6, pady=(6, 4))
        variants = MODE_VARIANTS.get(fam, ["Standard"])
        if self.variant_var.get() not in variants:
            self.variant_var.set(variants[0])
        ttk.Label(hbar, text="Mode Variant:", style="Muted.TLabel").pack(side="left")
        vcb = ttk.Combobox(hbar, textvariable=self.variant_var, values=variants, state="readonly", width=28)
        vcb.pack(side="left", padx=(4, 12))
        vcb.bind("<<ComboboxSelected>>", self._on_variant_change)
        if extra_builder:
            extra_builder(hbar)
        return hbar

    def _rebuild_dynamic_panel(self, mode: str):
        for w in self.dynamic_frame.winfo_children():
            w.destroy()

        backend_mode = self._backend_profile(mode)
        fam = profile_family(backend_mode)

        # 1. WINLINK ARQ EMAIL / SESSION FLOW
        if fam == "winlink":
            self.dynamic_frame.config(text=f"WINLINK ARQ SESSION & MESSAGE COMPOSER  —  {mode}")

            def _wl_controls(hbar):
                ttk.Label(hbar, text="Session:", style="Muted.TLabel").pack(side="left")
                ttk.Combobox(hbar, textvariable=self.wl_session_type, values=["Winlink RMS", "Peer-to-Peer (P2P)"], state="readonly", width=16).pack(side="left", padx=(4, 8))
                ttk.Label(hbar, text="Target Call:", style="Muted.TLabel").pack(side="left")
                ttk.Entry(hbar, textvariable=self.wl_target_var, width=11).pack(side="left", padx=(4, 8))
                ttk.Button(hbar, text="Connect", style="Sage.TButton", command=lambda: self._wl_action("CONNECT")).pack(side="left", padx=2)
                ttk.Button(hbar, text="Ping", command=lambda: self._wl_action("PING")).pack(side="left", padx=2)
                ttk.Button(hbar, text="Disconnect", style="Danger.TButton", command=lambda: self._wl_action("DISC")).pack(side="left", padx=2)
                ttk.Label(hbar, textvariable=self.wl_state_var, style="Card.TLabel", foreground=PALETTE["amber"], font=("Monospace", 9, "bold")).pack(side="right", padx=6)

            self._build_variant_header(fam, _wl_controls)
            split = ttk.PanedWindow(self.dynamic_frame, orient="horizontal")
            split.pack(fill="both", expand=True, padx=6, pady=(0, 6))

            lf_log = ttk.LabelFrame(split, text="ARQ Link & Protocol Telemetry")
            self.rx_log = scrolledtext.ScrolledText(lf_log, height=12, bg=PALETTE["input"], fg=PALETTE["sage"], font=("Monospace", 9), relief="flat")
            self.rx_log.pack(fill="both", expand=True, padx=4, pady=4)
            self.rx_log.insert(tk.END, f"[{time.strftime('%H:%M:%S', time.gmtime())}] Winlink ARQ ready. Select variant & RMS gateway callsign.\n")
            split.add(lf_log, weight=1)

            lf_msg = ttk.LabelFrame(split, text="Winlink Message Composer (Outbox)")
            hdr = ttk.Frame(lf_msg, style="Card.TFrame", padding=4)
            hdr.pack(fill="x")
            ttk.Label(hdr, text="To:", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
            ttk.Entry(hdr, textvariable=self.wl_to_var).grid(row=0, column=1, sticky="ew", padx=4, pady=2)
            ttk.Label(hdr, text="Subject:", style="Muted.TLabel").grid(row=1, column=0, sticky="w")
            ttk.Entry(hdr, textvariable=self.wl_subj_var).grid(row=1, column=1, sticky="ew", padx=4, pady=2)
            hdr.columnconfigure(1, weight=1)
            self.wl_body = scrolledtext.ScrolledText(lf_msg, height=8, bg=PALETTE["input"], fg=PALETTE["fg"], insertbackground=PALETTE["amber"], font=("Monospace", 9), relief="flat")
            self.wl_body.pack(fill="both", expand=True, padx=4, pady=4)
            self.wl_body.insert("1.0", "Winlink check-in from EL96.\n73 de N0CALL")
            mbtns = ttk.Frame(lf_msg, style="Card.TFrame", padding=4)
            mbtns.pack(fill="x")
            self.wl_q_lbl = ttk.Label(mbtns, text=f"Outbox: {len(self.wl_outbox)} msg(s)", style="Muted.TLabel")
            self.wl_q_lbl.pack(side="left")
            ttk.Button(mbtns, text="Post to Outbox", command=self._wl_post_outbox).pack(side="right", padx=3)
            ttk.Button(mbtns, text="Transmit Outbox", style="Accent.TButton", command=lambda: self._wl_action("SEND_OUTBOX")).pack(side="right", padx=3)
            split.add(lf_msg, weight=1)
            return

        # 2. PACKET / APRS STRUCTURED CONSOLE (Unified 1200 / 300 / 9600)
        if fam in ("vhf1200", "hf300", "pkt9600"):
            self.dynamic_frame.config(text=f"AX.25 PACKET & APRS CONSOLE  —  {backend_mode} ({PROFILES[backend_mode].sr} Hz)")

            def _pkt_opts(hbar):
                cb_ap = ttk.Checkbutton(hbar, text="Auto Submode", variable=self.auto_pkt_var)
                cb_ap.pack(side="left", padx=(0, 8))
                ToolTip(cb_ap, "Automatically switch between VHF/UHF 1200, HF 300, and UHF 9600 based on incoming packet spectrum.")
                ttk.Label(hbar, text="Type:", style="Muted.TLabel").pack(side="left")
                ttk.Combobox(hbar, textvariable=self.pkt_type_var, values=["Status", "Message", "Position", "Raw"], state="readonly", width=10).pack(side="left", padx=4)
                ttk.Button(hbar, text="Clear Frames", command=self._clear_rx).pack(side="right")

            self._build_variant_header("packet", _pkt_opts)
            pkt_split = ttk.PanedWindow(self.dynamic_frame, orient="horizontal")
            pkt_split.pack(fill="both", expand=True, padx=6, pady=(0, 6))

            cols = ("utc", "from", "to", "path", "info")
            self.pkt_tree = ttk.Treeview(pkt_split, columns=cols, show="headings", height=11)
            for c, txt, w in [("utc", "UTC", 64), ("from", "From", 84), ("to", "To", 68), ("path", "Path", 105), ("info", "Decoded Payload", 220)]:
                self.pkt_tree.heading(c, text=txt)
                self.pkt_tree.column(c, width=w, anchor="w" if c == "info" else "center")
            pkt_split.add(self.pkt_tree, weight=1)

            self.aprs_map = APRSMapWidget(pkt_split, qth_grid=self.my_grid_var.get())
            pkt_split.add(self.aprs_map, weight=1)

            tx = ttk.Frame(self.dynamic_frame, style="Card.TFrame", padding=(6, 4))
            tx.pack(fill="x", padx=6, pady=(0, 6))
            ttk.Label(tx, text="From:", style="Muted.TLabel").pack(side="left")
            ttk.Entry(tx, textvariable=self.pkt_from_var, width=10).pack(side="left", padx=(2, 6))
            ttk.Label(tx, text="To:", style="Muted.TLabel").pack(side="left")
            ttk.Entry(tx, textvariable=self.pkt_to_var, width=8).pack(side="left", padx=(2, 6))
            ttk.Label(tx, text="Path:", style="Muted.TLabel").pack(side="left")
            ttk.Entry(tx, textvariable=self.pkt_path_var, width=16).pack(side="left", padx=(2, 6))
            self.tx_entry = ttk.Entry(tx)
            self.tx_entry.insert(0, ">ML Radio Shack Console live test")
            self.tx_entry.pack(side="left", fill="x", expand=True, padx=(2, 6))
            ttk.Button(tx, text="TX AX.25 Frame", style="Accent.TButton", command=self._tx_packet_frame).pack(side="left")
            return

        # 3A. QSSTV-STYLE FULL SSTV STUDIO (RX Auto-VIS + Custom Image Folder + QSO Templates)
        if fam == "sstv":
            self.dynamic_frame.config(text=f"QSSTV-STYLE SSTV STUDIO (RX Auto-VIS + Custom Image & Template TX)  —  {mode}")

            def _sstv_opts(hbar):
                self.sync_lbl = ttk.Label(hbar, text="AUTO VIS: SCANNING", style="Card.TLabel", foreground=PALETTE["amber"], font=("Monospace", 9, "bold"))
                self.sync_lbl.pack(side="left", padx=8)
                ttk.Button(hbar, text="Save RX PNG", style="Sage.TButton", command=self._save_rx_image).pack(side="right", padx=3)
                ttk.Button(hbar, text="Clear RX", command=self._clear_rx).pack(side="right", padx=3)
                ttk.Button(hbar, text="TX Composite Image", style="Accent.TButton", command=self._tx_sstv_composite).pack(side="right", padx=3)

            self._build_variant_header(fam, _sstv_opts)
            sstv_nb = ttk.Notebook(self.dynamic_frame)
            sstv_nb.pack(fill="both", expand=True, padx=6, pady=(0, 6))

            # Tab 1: Live RX Imager
            rx_tab = ttk.Frame(sstv_nb, style="Card.TFrame", padding=6)
            sstv_nb.add(rx_tab, text="RX Imager (Auto-VIS)")
            self.img_canvas = tk.Canvas(rx_tab, width=560, height=360, bg=PALETTE["input"], highlightthickness=1, highlightbackground=PALETTE["border"])
            self.img_canvas.pack(side="left", fill="both", expand=True, padx=(0, 6))
            self._sstv_rx_size = (320, 256)
            self.img_photo = tk.PhotoImage(width=320, height=256)
            self.img_item = self.img_canvas.create_image(280, 180, anchor="center", image=self.img_photo)
            self.img_canvas.bind("<Configure>", self._on_sstv_rx_resize)
            self.img_row = 0

            # Tab 2: TX Gallery & QSO Template Overlay Studio
            tx_tab = ttk.Frame(sstv_nb, style="Card.TFrame", padding=6)
            sstv_nb.add(tx_tab, text="TX Image Gallery & QSO Templates")

            left_col = ttk.Frame(tx_tab, style="Card.TFrame")
            left_col.pack(side="left", fill="y", padx=(0, 8))
            fbar = ttk.Frame(left_col, style="Card.TFrame")
            fbar.pack(fill="x", pady=(0, 4))
            ttk.Button(fbar, text="Import Image(s)...", style="Accent.TButton", command=self._import_sstv_images).pack(side="left", padx=(0, 3))
            ttk.Button(fbar, text="Folder...", command=self._pick_sstv_folder).pack(side="left", padx=(0, 3))
            ttk.Button(fbar, text="Refresh", command=self._refresh_sstv_gallery).pack(side="left")

            self.sstv_list = tk.Listbox(left_col, width=26, height=12, bg=PALETTE["input"], fg=PALETTE["fg"], selectbackground="#2b6cb0", relief="flat")
            self.sstv_list.pack(fill="both", expand=True)
            self.sstv_list.bind("<<ListboxSelect>>", self._on_sstv_img_select)

            mid_col = ttk.Frame(tx_tab, style="Card.TFrame")
            mid_col.pack(side="left", fill="both", expand=True, padx=(0, 8))
            self.sstv_tx_canvas = tk.Canvas(mid_col, width=332, height=268, bg=PALETTE["input"], highlightthickness=1, highlightbackground=PALETTE["border"])
            self.sstv_tx_canvas.pack(fill="both", expand=True)
            self.sstv_tx_photo = tk.PhotoImage(width=320, height=256)
            self.sstv_tx_canvas.create_image(6, 6, anchor="nw", image=self.sstv_tx_photo)

            right_col = ttk.Frame(tx_tab, style="Card.TFrame")
            right_col.pack(side="right", fill="y")
            ttk.Label(right_col, text="QSO Template:", style="Muted.TLabel").pack(anchor="w")
            tcb = ttk.Combobox(right_col, textvariable=self.sstv_tmpl_var, values=list(DEFAULT_SSTV_TEMPLATES.keys()), state="readonly", width=22)
            tcb.pack(fill="x", pady=(2, 6))
            tcb.bind("<<ComboboxSelected>>", self._on_sstv_template_select)

            ttk.Label(right_col, text="Top Overlay (<CALL>, <MYCALL>):", style="Muted.TLabel").pack(anchor="w")
            te = ttk.Entry(right_col, textvariable=self.sstv_top_var, width=26)
            te.pack(fill="x", pady=(2, 6))
            te.bind("<KeyRelease>", lambda _e: self._render_sstv_tx_preview())

            ttk.Label(right_col, text="Bottom Overlay (<RST>, <GRID>, <UTC>):", style="Muted.TLabel").pack(anchor="w")
            be = ttk.Entry(right_col, textvariable=self.sstv_bot_var, width=26)
            be.pack(fill="x", pady=(2, 8))
            be.bind("<KeyRelease>", lambda _e: self._render_sstv_tx_preview())

            ttk.Button(right_col, text="Update Preview", command=self._render_sstv_tx_preview).pack(fill="x", pady=2)
            ttk.Button(right_col, text="Save Custom Template", command=self._save_sstv_template).pack(fill="x", pady=2)
            ttk.Button(right_col, text="TX This Image Now", style="Accent.TButton", command=self._tx_sstv_composite).pack(fill="x", pady=(8, 2))
            self._refresh_sstv_gallery()
            return

        # 3B. WEFAX WEATHER CHART RECEIVER
        if fam == "wefax":
            self.dynamic_frame.config(text=f"HF WEFAX WEATHER CHART RECEIVER  —  {mode}")

            def _img_opts(hbar):
                self.sync_lbl = ttk.Label(hbar, text="SYNC: SCANNING", style="Card.TLabel", foreground=PALETTE["muted"], font=("Monospace", 9, "bold"))
                self.sync_lbl.pack(side="left", padx=8)
                ttk.Button(hbar, text="Save PNG", style="Sage.TButton", command=self._save_rx_image).pack(side="right", padx=3)
                ttk.Button(hbar, text="Clear Canvas", command=self._clear_rx).pack(side="right", padx=3)
                ttk.Button(hbar, text="TX Start + Phasing", style="Accent.TButton", command=lambda: self._tx_text("")).pack(side="right", padx=3)

            self._build_variant_header(fam, _img_opts)
            self.img_canvas = tk.Canvas(self.dynamic_frame, width=560, height=268, bg=PALETTE["input"], highlightthickness=0)
            self.img_canvas.pack(fill="both", expand=True, padx=6, pady=(0, 6))
            self.img_photo = tk.PhotoImage(width=256, height=192)
            self.img_canvas.create_image(8, 8, anchor="nw", image=self.img_photo)
            self.img_row = 0
            return

        # 3C. FT8 / FT4 / FT2 / JS8 SYNCHRONOUS WEAK-SIGNAL CONSOLE (WSJT-X / JS8Call / Decodium Style)
        if fam in ("ft8_js8", "ft4_ft2"):
            self.dynamic_frame.config(text=f"SYNCHRONOUS WEAK-SIGNAL CONSOLE (FT8 / FT4 / FT2 / JS8)  —  {mode}")

            def _ft_opts(hbar):
                ttk.Checkbutton(hbar, text="TX Even/1st", variable=self.ft_tx_even_var).pack(side="left", padx=4)
                ttk.Checkbutton(hbar, text="Auto-Seq", variable=self.ft_autoseq_var).pack(side="left", padx=4)
                if fam == "ft8_js8":
                    ttk.Checkbutton(hbar, text="JS8 Heartbeat", variable=self.ft_hb_var).pack(side="left", padx=4)
                ttk.Label(hbar, textvariable=self.ft_cycle_var, style="Card.TLabel", foreground=PALETTE["amber"], font=("Monospace", 9, "bold")).pack(side="right", padx=6)

            self._build_variant_header(fam, _ft_opts)
            self.ft_prog = ttk.Progressbar(self.dynamic_frame, maximum=100.0, mode="determinate")
            self.ft_prog.pack(fill="x", padx=6, pady=(0, 4))

            ft_split = ttk.PanedWindow(self.dynamic_frame, orient="horizontal")
            ft_split.pack(fill="both", expand=True, padx=6, pady=(0, 4))

            lf_ba = ttk.LabelFrame(ft_split, text="BAND ACTIVITY (ALL DECODES)")
            cols = ("utc", "snr", "dt", "hz", "msg")
            self.ft_band_tree = ttk.Treeview(lf_ba, columns=cols, show="headings", height=10)
            for c, txt, w in [("utc", "UTC", 58), ("snr", "dB", 40), ("dt", "DT", 42), ("hz", "Freq", 48), ("msg", "Message", 250)]:
                self.ft_band_tree.heading(c, text=txt)
                self.ft_band_tree.column(c, width=w, anchor="w" if c == "msg" else "center")
            self.ft_band_tree.pack(fill="both", expand=True, padx=3, pady=3)
            self.ft_band_tree.bind("<Double-1>", self._on_ft_decode_click)
            ft_split.add(lf_ba, weight=1)

            lf_rx = ttk.LabelFrame(ft_split, text="RX FREQUENCY / DIRECTED QSO")
            self.rx_log = scrolledtext.ScrolledText(lf_rx, height=10, bg=PALETTE["input"], fg=PALETTE["fg"], font=("Monospace", 9), relief="flat")
            self.rx_log.pack(fill="both", expand=True, padx=3, pady=3)
            ft_split.add(lf_rx, weight=1)

            tx = ttk.Frame(self.dynamic_frame, style="Card.TFrame", padding=(4, 2))
            tx.pack(fill="x", padx=6, pady=(0, 6))
            ttk.Entry(tx, textvariable=self.ft_tx_msg_var).pack(side="left", fill="x", expand=True, padx=(0, 6))
            for lbl, tmpl in [
                ("CQ", "CQ <MYCALL> <GRID>"),
                ("Reply", "<CALL> <MYCALL> <GRID>"),
                ("Report", "<CALL> <MYCALL> -08"),
                ("RR73", "<CALL> <MYCALL> RR73"),
                ("@HB", "<MYCALL>: @HB HEARTBEAT <GRID>"),
            ]:
                ttk.Button(tx, text=lbl, width=6, command=lambda t=tmpl: self._ft_send_stage(t)).pack(side="left", padx=1)
            ttk.Button(tx, text="TX Cycle", style="Accent.TButton", command=lambda: self._tx_text(self.ft_tx_msg_var.get())).pack(side="left", padx=(4, 0))
            return

        # 3D. HELLSCHREIBER (FELD-HELL / SLOW-HELL / FSK-HELL) SCROLLING PAPER-TAPE CONSOLE
        if fam == "hell":
            self.dynamic_frame.config(text=f"HELLSCHREIBER VISUAL PAPER-TAPE CONSOLE  —  {mode}")

            def _hell_opts(hbar):
                ttk.Button(hbar, text="Clear Tape", command=self._clear_hell_tape).pack(side="right", padx=3)

            self._build_variant_header(fam, _hell_opts)
            self.hell_canvas = tk.Canvas(self.dynamic_frame, width=self.hell_w + 16, height=140, bg="#0b0e13", highlightthickness=1, highlightbackground=PALETTE["border"])
            self.hell_canvas.pack(fill="both", expand=True, padx=6, pady=(0, 6))
            self.hell_photo = tk.PhotoImage(width=self.hell_w, height=self.hell_h)
            self.hell_canvas.create_image(8, 12, anchor="nw", image=self.hell_photo)

            tx = ttk.Frame(self.dynamic_frame, style="Card.TFrame")
            tx.pack(fill="x", padx=6, pady=(0, 6))
            self.tx_entry = ttk.Entry(tx)
            self.tx_entry.insert(0, "CQ CQ FELD HELL DE N0CALL EL96 K")
            self.tx_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
            self.tx_entry.bind("<Return>", lambda _e: self._tx_text(self.tx_entry.get()))
            ttk.Button(tx, text="TX Hellschreiber", style="Accent.TButton", command=lambda: self._tx_text(self.tx_entry.get())).pack(side="left")
            return

        # 3E. WSPR WEAK-SIGNAL PROPAGATION BEACON CONSOLE
        if fam == "wspr":
            self.dynamic_frame.config(text=f"WSPR PROPAGATION BEACON & SPOTTER (2-Min UTC Cycle)  —  {mode}")

            def _wspr_opts(hbar):
                ttk.Button(hbar, text="TX 2-Min WSPR Beacon", style="Accent.TButton", command=lambda: self._tx_text("")).pack(side="left", padx=4)
                ttk.Label(hbar, textvariable=self.wspr_cycle_var, style="Card.TLabel", foreground=PALETTE["amber"], font=("Monospace", 9, "bold")).pack(side="right", padx=6)

            self._build_variant_header(fam, _wspr_opts)
            self.wspr_prog = ttk.Progressbar(self.dynamic_frame, maximum=100.0, mode="determinate")
            self.wspr_prog.pack(fill="x", padx=6, pady=(0, 4))

            self.wspr_tree = ttk.Treeview(self.dynamic_frame, columns=("utc", "snr", "hz", "msg"), show="headings", height=12)
            for c, txt, w in [("utc", "UTC", 64), ("snr", "SNR dB", 68), ("hz", "Audio Hz", 78), ("msg", "WSPR Spot / Beacon", 420)]:
                self.wspr_tree.heading(c, text=txt)
                self.wspr_tree.column(c, width=w, anchor="w" if c == "msg" else "center")
            self.wspr_tree.pack(fill="both", expand=True, padx=6, pady=(0, 6))
            return

        # 3F. MSK144 METEOR-SCATTER PING CONSOLE
        if fam == "msk144":
            self.dynamic_frame.config(text=f"MSK144 METEOR-SCATTER CONSOLE (2000-Baud Pings • 15s Cycle)  —  {mode}")

            def _msk_opts(hbar):
                ttk.Button(hbar, text="TX MSK144 Burst", style="Accent.TButton", command=lambda: self._tx_text("")).pack(side="left", padx=4)
                ttk.Button(hbar, text="Clear Pings", command=self._clear_rx).pack(side="right", padx=3)

            self._build_variant_header(fam, _msk_opts)
            self.msk_tree = ttk.Treeview(self.dynamic_frame, columns=("utc", "snr", "dur", "msg"), show="headings", height=12)
            for c, txt, w in [("utc", "UTC", 68), ("snr", "Peak dB", 72), ("dur", "Dur ms", 72), ("msg", "Meteor Scatter Ping Report", 420)]:
                self.msk_tree.heading(c, text=txt)
                self.msk_tree.column(c, width=w, anchor="w" if c == "msg" else "center")
            self.msk_tree.pack(fill="both", expand=True, padx=6, pady=(0, 6))
            return

        # 4. SSB VOICE CONSOLE (SQUELCH, WAV RECORDER, VOICE KEYER DVK)
        if fam == "ssb_voice":
            self.dynamic_frame.config(text=f"SSB VOICE PROCESSOR, RECORDER & VOICE KEYER (DVK)  —  {mode}")

            def _ssb_opts(hbar):
                ttk.Label(hbar, text="Squelch (dBFS):", style="Muted.TLabel").pack(side="left")
                ttk.Scale(hbar, from_=-60.0, to=-10.0, variable=self.squelch_db_var, length=120).pack(side="left", padx=(4, 12))
                self.rec_btn = ttk.Button(hbar, text="Rec RX WAV", style="Danger.TButton", command=self._toggle_rx_rec)
                self.rec_btn.pack(side="right", padx=3)

            self._build_variant_header(fam, _ssb_opts)
            body = ttk.Frame(self.dynamic_frame, style="Card.TFrame", padding=10)
            body.pack(fill="both", expand=True, padx=6, pady=(0, 6))

            ttk.Label(body, text="Digital Voice Keyer (DVK) — Record a 4s voice macro from mic or transmit stored CQ/ID clips:", style="Muted.TLabel").pack(anchor="w", pady=(0, 8))
            dvk_row = ttk.Frame(body, style="Card.TFrame")
            dvk_row.pack(fill="x", pady=4)
            for slot in ("CQ Contest", "Station ID", "POTA CQ"):
                card = ttk.Frame(dvk_row, style="Sub.TFrame", padding=8)
                card.pack(side="left", fill="x", expand=True, padx=4)
                ttk.Label(card, text=slot, background=PALETTE["card"], foreground=PALETTE["amber"], font=("TkDefaultFont", 9, "bold")).pack(anchor="w", pady=(0, 6))
                ttk.Button(card, text="Record 4s", command=lambda s=slot: self._dvk_record(s)).pack(side="left", padx=(0, 4))
                ttk.Button(card, text="TX Clip", style="Accent.TButton", command=lambda s=slot: self._dvk_play(s)).pack(side="left")

            self.rx_log = scrolledtext.ScrolledText(body, height=8, bg=PALETTE["input"], fg=PALETTE["fg"], font=("Monospace", 9), relief="flat")
            self.rx_log.pack(fill="both", expand=True, pady=(10, 0))
            self.rx_log.insert(tk.END, "SSB Voice mode active. Adjust Wet % (try 75–90%) and Squelch for comfortable QSO monitoring.\n")
            return

        # 5. KEYBOARD DIGITAL & CW / RTTY CONSOLES
        self.dynamic_frame.config(text=f"MULTI-DECODE & VARIANT TX CONSOLE  —  {mode}  (Cursor: {int(self.offset_hz_var.get())} Hz)")

        def _dig_opts(hbar):
            if fam == "cw":
                ttk.Label(hbar, text="WPM:", style="Muted.TLabel").pack(side="left")
                ttk.Spinbox(hbar, from_=8, to=40, textvariable=self.cw_wpm_var, width=4).pack(side="left", padx=(2, 8))
                ttk.Label(hbar, text="Pitch:", style="Muted.TLabel").pack(side="left")
                ttk.Spinbox(hbar, from_=400, to=950, increment=50, textvariable=self.cw_pitch_var, width=5).pack(side="left", padx=(2, 8))
                self.cw_est_lbl = ttk.Label(hbar, text="RX Est: -- WPM", style="Muted.TLabel")
                self.cw_est_lbl.pack(side="right", padx=6)
            elif fam == "rtty":
                ttk.Checkbutton(hbar, text="USOS", variable=self.rtty_usos_var, command=self._on_variant_change).pack(side="left", padx=4)
                ttk.Checkbutton(hbar, text="REV", variable=self.rtty_rev_var, command=self._on_variant_change).pack(side="left", padx=4)
                self.rtty_tune_canvas = tk.Canvas(hbar, width=130, height=20, bg=PALETTE["input"], highlightthickness=1, highlightbackground=PALETTE["border"])
                self.rtty_tune_canvas.pack(side="right", padx=6)
                ttk.Label(hbar, text="M/S Tune:", style="Muted.TLabel").pack(side="right")
            else:
                ttk.Checkbutton(hbar, text="TxRSID", variable=self.tx_rsid_var).pack(side="left", padx=6)

        self._build_variant_header(fam, _dig_opts)

        split = ttk.PanedWindow(self.dynamic_frame, orient="horizontal")
        split.pack(fill="both", expand=True, padx=6, pady=(0, 4))

        f_multi = ttk.LabelFrame(split, text="MULTI-STREAM SIGNAL BROWSER (Fldigi-Style — Double-Click Stream to Tune)")
        self.stream_tree = ttk.Treeview(f_multi, columns=("hz", "snr", "text"), show="headings", height=10)
        self.stream_tree.heading("hz", text="Freq Hz")
        self.stream_tree.heading("snr", text="SNR")
        self.stream_tree.heading("text", text="Live Decoded Stream")
        self.stream_tree.column("hz", width=66, anchor="center")
        self.stream_tree.column("snr", width=54, anchor="center")
        self.stream_tree.column("text", width=360, anchor="w")
        self.stream_tree.pack(fill="both", expand=True, padx=4, pady=4)
        self.stream_tree.bind("<Double-1>", self._on_stream_select)
        split.add(f_multi, weight=1)

        f_rx = ttk.LabelFrame(split, text="SELECTED CHANNEL RX")
        self.rx_log = scrolledtext.ScrolledText(f_rx, height=9, bg=PALETTE["input"], fg=PALETTE["fg"], font=("Monospace", 10), relief="flat")
        self.rx_log.pack(fill="both", expand=True, padx=4, pady=4)
        split.add(f_rx, weight=1)

        tx = ttk.Frame(self.dynamic_frame, style="Card.TFrame")
        tx.pack(fill="x", padx=6, pady=2)
        self.tx_entry = ttk.Entry(tx)
        self.tx_entry.insert(0, "CQ CQ DE N0CALL EL96 K")
        self.tx_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.tx_entry.bind("<Return>", lambda _e: self._tx_text(self.tx_entry.get()))
        ttk.Button(tx, text="Transmit", style="Accent.TButton", command=lambda: self._tx_text(self.tx_entry.get())).pack(side="left")

        mbar = ttk.Frame(self.dynamic_frame, style="Card.TFrame")
        mbar.pack(fill="x", padx=6, pady=(2, 6))
        for label, tmpl in DEFAULT_MACROS:
            b = ttk.Button(mbar, text=label, command=lambda t=tmpl: self._tx_macro(t))
            b.pack(side="left", expand=True, fill="x", padx=2)
            ToolTip(b, tmpl)
        ttk.Button(mbar, text="F7: TUNE", command=self._tx_tune).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(mbar, text="F8: CLR", command=self._clear_rx).pack(side="left", expand=True, fill="x", padx=2)

    def _bind_hotkeys(self):
        for i, (_, tmpl) in enumerate(DEFAULT_MACROS, start=1):
            self.root.bind(f"<F{i}>", lambda _e, t=tmpl: self._tx_macro(t))
        self.root.bind("<F7>", lambda _e: self._tx_tune())
        self.root.bind("<F8>", lambda _e: self._clear_rx())
        self.root.bind("<F12>", lambda _e: self._open_manual())
        self.root.bind("<Escape>", lambda _e: self._abort_tx())
        self.root.bind("<Control-t>", lambda _e: self._toggle_ptt())
        self.root.bind("<Control-l>", lambda _e: self._log_qso())
        self.root.bind("<Control-b>", lambda _e: self.bypass_var.set(not self.bypass_var.get()))
        self.root.bind("<Control-a>", lambda _e: self.auto_var.set(not self.auto_var.get()))
        self.root.bind("<Control-k>", lambda _e: self.lock_auto_var.set(not self.lock_auto_var.get()))
        self.root.bind("<Control-m>", lambda _e: self.multi_var.set(not self.multi_var.get()))
        self.root.bind("<Control-u>", lambda _e: self._open_ml_studio())
        self.root.bind("<F11>", lambda _e: self.root.attributes("-fullscreen", not bool(self.root.attributes("-fullscreen"))))
        self.root.bind("<Control-q>", lambda _e: self._on_close())

    # --- MODE-SPECIFIC HANDLERS ---

    def _save_config(self):
        cfg = {
            "my_call": self.my_call_var.get(),
            "my_grid": self.my_grid_var.get(),
            "tier": self.tier_var.get(),
            "in_dev": self.in_dev_var.get(),
            "out_dev": self.out_dev_var.get(),
            "rig_backend": self.rig_backend_var.get(),
            "rig_addr": self.rig_addr_var.get(),
            "rot_addr": self.rot_addr_var.get(),
            "sstv_dir": self.sstv_dir_var.get(),
            "wet": self.wet_var.get(),
            "tx_drive": self.tx_drive_var.get(),
            "auto_qsy": bool(self.auto_qsy_var.get()),
            "dx_host": self.dx_host_var.get(),
            "wwv_prop_ms": float(self.wwv_prop_ms_var.get() or 0.0),
        }
        try:
            with open("shack_config.json", "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
        except Exception:
            pass

    def _load_config(self):
        if not os.path.exists("shack_config.json"):
            return
        try:
            with open("shack_config.json", "r", encoding="utf-8") as f:
                cfg = json.load(f)
            if cfg.get("my_call"):
                self.my_call_var.set(cfg["my_call"])
            if cfg.get("my_grid"):
                self.my_grid_var.set(cfg["my_grid"])
            if cfg.get("tier") in ("light", "heavy"):
                self.tier_var.set(cfg["tier"])
            if cfg.get("in_dev") in self.in_devs:
                self.in_dev_var.set(cfg["in_dev"])
            if cfg.get("out_dev") in self.out_devs:
                self.out_dev_var.set(cfg["out_dev"])
            if cfg.get("rig_backend") in ("hamlib", "rigctld", "flrig", "offline"):
                self.rig_backend_var.set(cfg["rig_backend"])
            if cfg.get("rig_addr"):
                self.rig_addr_var.set(cfg["rig_addr"])
            if cfg.get("rot_addr"):
                self.rot_addr_var.set(cfg["rot_addr"])
            if cfg.get("sstv_dir") and os.path.isdir(cfg["sstv_dir"]):
                self.sstv_dir_var.set(cfg["sstv_dir"])
            if "wet" in cfg:
                self.wet_var.set(float(cfg["wet"]))
            if "tx_drive" in cfg:
                self.tx_drive_var.set(float(cfg["tx_drive"]))
            if "auto_qsy" in cfg:
                self.auto_qsy_var.set(bool(cfg["auto_qsy"]))
            if cfg.get("dx_host"):
                self.dx_host_var.set(str(cfg["dx_host"]))
            if "wwv_prop_ms" in cfg:
                self.wwv_prop_ms_var.set(float(cfg["wwv_prop_ms"]))
            self._sync_rt()
        except Exception:
            pass

    def _apply_calling_freq(self, band_name: str | None = None, fallback_any_band: bool = True):
        fam = profile_family(self._backend_profile())
        var = self.variant_var.get()
        cur_band = band_name or freq_to_band(self.rig.freq_hz)
        if cur_band == "OOB":
            cur_band = "20m"
        hz = get_calling_freq(cur_band, fam, var, fallback_any_band=fallback_any_band)
        if hz is None:
            return False
        rmode = recommended_rig_mode(hz, fam, var)
        self.rig.set_mode(rmode)
        self._set_rig_freq(hz)
        return True

    def _jump_band(self, band_name: str):
        fam = profile_family(self._backend_profile())
        var = self.variant_var.get()
        hz = get_calling_freq(band_name, fam, var, fallback_any_band=False)
        if hz is None:
            hz = get_mode_band_freq(band_name, fam, var)
        rmode = recommended_rig_mode(hz, fam, var)
        self.rig.set_mode(rmode)
        self._set_rig_freq(hz)
        self.status_var.set(f"Tuned {band_name} ({var}) -> {hz / 1e6:.4f} MHz [{rmode}]")

    def _pick_sstv_folder(self):
        d = filedialog.askdirectory(initialdir=self.sstv_dir_var.get(), title="Select SSTV Image Folder")
        if d:
            self.sstv_dir_var.set(d)
            self._refresh_sstv_gallery()

    def _import_sstv_images(self):
        files = filedialog.askopenfilenames(
            title="Import SSTV Image(s) into Gallery",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp")],
        )
        if not files:
            return
        dst_dir = self.sstv_dir_var.get()
        os.makedirs(dst_dir, exist_ok=True)
        copied = 0
        last_name = None
        for src in files:
            try:
                bn = os.path.basename(src)
                shutil.copy2(src, os.path.join(dst_dir, bn))
                copied += 1
                last_name = bn
            except Exception:
                pass
        self._refresh_sstv_gallery()
        if last_name and hasattr(self, "sstv_list") and self.sstv_list.winfo_exists():
            items = list(self.sstv_list.get(0, tk.END))
            if last_name in items:
                idx = items.index(last_name)
                self.sstv_list.selection_clear(0, tk.END)
                self.sstv_list.selection_set(idx)
                self._on_sstv_img_select()
        self.status_var.set(f"Imported {copied} image(s) into {dst_dir}")

    def _refresh_sstv_gallery(self):
        if not hasattr(self, "sstv_list") or not self.sstv_list.winfo_exists():
            return
        self.sstv_list.delete(0, tk.END)
        d = self.sstv_dir_var.get()
        if not os.path.isdir(d):
            return
        files = sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        for f in files:
            self.sstv_list.insert(tk.END, f)
        if files:
            self.sstv_list.selection_set(0)
            self.sstv_img_path = os.path.join(d, files[0])
            self._render_sstv_tx_preview()

    def _on_sstv_img_select(self, _e=None):
        sel = self.sstv_list.curselection()
        if sel:
            fname = self.sstv_list.get(sel[0])
            self.sstv_img_path = os.path.join(self.sstv_dir_var.get(), fname)
            self._render_sstv_tx_preview()

    def _on_sstv_template_select(self, _e=None):
        cfg = DEFAULT_SSTV_TEMPLATES.get(self.sstv_tmpl_var.get(), {})
        self.sstv_top_var.set(cfg.get("top_text", ""))
        self.sstv_bot_var.set(cfg.get("bottom_text", ""))
        self._render_sstv_tx_preview()

    def _save_sstv_template(self):
        os.makedirs("sstv_templates", exist_ok=True)
        name = f"custom_{int(time.time())}"
        cfg = {"name": name, "top_text": self.sstv_top_var.get(), "bottom_text": self.sstv_bot_var.get(), "bar_bg": [16, 22, 32, 185], "fg": "#f6c967"}
        path = os.path.join("sstv_templates", f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        self.status_var.set(f"Saved custom SSTV template -> {path}")

    def _render_sstv_tx_preview(self):
        cfg = DEFAULT_SSTV_TEMPLATES.get(self.sstv_tmpl_var.get(), {})
        tokens = {
            "MYCALL": self.my_call_var.get().strip().upper() or "N0CALL",
            "CALL": self.qso_call_var.get().strip().upper() or "CQ",
            "RST": self.qso_rst_s_var.get().strip() or "595",
            "GRID": self.my_grid_var.get().strip().upper() or "EL96",
            "UTC": time.strftime("%H:%M", time.gmtime()),
            "MODE": variant_label_to_sstv_mode(self.variant_var.get()) or "Martin M1",
            "FREQ": f"{self.rig.freq_hz / 1e6:.3f}",
        }
        bar = tuple(cfg["bar_bg"]) if cfg.get("bar_bg") else None
        rgb = render_sstv_composite(
            self.sstv_img_path,
            self.sstv_top_var.get(),
            self.sstv_bot_var.get(),
            tokens,
            size=(320, 256),
            fg_hex=cfg.get("fg", "#f6c967"),
            bar_rgba=bar,
        )
        self.sstv_comp_rgb = rgb
        if hasattr(self, "sstv_tx_photo"):
            self._put_rgb_photo(self.sstv_tx_photo, rgb)

    def _tx_sstv_composite(self):
        self._render_sstv_tx_preview()
        if self.sstv_comp_rgb is None:
            return
        sr = int(PROFILES[self._backend_profile()].sr)
        var = self.variant_var.get()
        if var.startswith("Auto"):
            var = "Martin M1 (VIS 44)"
        self.status_var.set(f"Encoding full SSTV image ({var})...")
        def _enc_and_tx():
            wav = encode_sstv_rgb_image(self.sstv_comp_rgb, sr=sr, variant_label=var)
            self._play_tx_wav((wav * 0.42).astype(np.float32), sr, f"TX SSTV Image ({var})")
        threading.Thread(target=_enc_and_tx, daemon=True).start()

    def _ft_send_stage(self, tmpl: str):
        msg = self._expand_macro(tmpl)
        self.ft_tx_msg_var.set(msg)
        self._tx_text(msg)

    def _on_ft_decode_click(self, _e=None):
        if not hasattr(self, "ft_band_tree"):
            return
        sel = self.ft_band_tree.selection()
        if not sel:
            return
        vals = self.ft_band_tree.item(sel[0], "values")
        if len(vals) >= 5:
            try:
                hz = float(vals[3])
                self.offset_hz_var.set(hz)
                self.decoder.selected_hz = hz
            except Exception:
                pass
            self.rx_log.insert(tk.END, f"{vals[0]} {vals[1]}dB {vals[3]}Hz  {vals[4]}\n")
            self.rx_log.see(tk.END)

    def _clear_hell_tape(self):
        self.hell_tape.fill(14)
        if hasattr(self, "hell_photo"):
            rgb = np.repeat(np.repeat(self.hell_tape, 3, axis=0)[:, :, None], 3, axis=2)
            self._put_rgb_photo(self.hell_photo, rgb)

    def _wl_post_outbox(self):
        msg = {
            "to": self.wl_to_var.get().strip(),
            "subject": self.wl_subj_var.get().strip(),
            "body": self.wl_body.get("1.0", tk.END).strip(),
        }
        self.wl_outbox.append(msg)
        self.wl_q_lbl.config(text=f"Outbox: {len(self.wl_outbox)} msg(s)")
        self.rx_log.insert(tk.END, f"[{time.strftime('%H:%M:%S', time.gmtime())}] Queued Winlink msg to {msg['to']} ('{msg['subject']}').\n")
        self.rx_log.see(tk.END)

    def _wl_action(self, action: str):
        sr = int(PROFILES[self._backend_profile()].sr)
        var = self.variant_var.get()
        dest = self.wl_target_var.get().strip().upper() or "W1AW-10"
        src = self.my_call_var.get().strip().upper() or "N0CALL"
        utc = time.strftime("%H:%M:%S", time.gmtime())

        if action == "DISC":
            self.wl_state_var.set("DISCONNECTED")
            self.rx_log.insert(tk.END, f"[{utc}] Sent ARQ DISCONNECT to {dest} ({var}).\n")
            self.rx_log.see(tk.END)
            return

        if action == "SEND_OUTBOX" and not self.wl_outbox:
            self._wl_post_outbox()

        self.wl_state_var.set("CALLING..." if action == "CONNECT" else ("PINGING..." if action == "PING" else "TX OUTBOX"))
        wav = encode_winlink_burst(sr=sr, variant=var, action=action, src=src, dest=dest)
        self.rx_log.insert(tk.END, f"[{utc}] TX {action} -> {dest} via {var} ({self.wl_session_type.get()})\n")
        self.rx_log.see(tk.END)
        self._play_tx_wav((wav * 0.4).astype(np.float32), sr, f"Winlink {action} -> {dest}")

    def _tx_packet_frame(self):
        mode = self._backend_profile()
        fam = profile_family(mode)
        sr = int(PROFILES[mode].sr)
        payload = self.tx_entry.get().strip()
        ptype = self.pkt_type_var.get()
        if ptype == "Status" and not payload.startswith(">"):
            payload = ">" + payload
        elif ptype == "Position" and not payload.startswith("!"):
            payload = f"!2604.00N/08014.00W-{payload}"
        wav = encode_ax25_packet(
            src=self.pkt_from_var.get(),
            dest=self.pkt_to_var.get(),
            path=self.pkt_path_var.get(),
            payload=payload,
            sr=sr,
            family=fam,
            variant=self.variant_var.get(),
        )
        self.pkt_tree.insert("", 0, values=(time.strftime("%H:%M:%S", time.gmtime()), self.pkt_from_var.get(), self.pkt_to_var.get(), self.pkt_path_var.get(), f"[TX] {payload}"))
        _pos = parse_aprs_position(self.pkt_to_var.get(), payload)
        if _pos and hasattr(self, "aprs_map") and self.aprs_map.winfo_exists():
            self.aprs_map.add_station(self.pkt_from_var.get(), _pos["lat"], _pos["lon"], _pos["symbol"], _pos["comment"])
        self._play_tx_wav((wav * 0.4).astype(np.float32), sr, f"TX AX.25 ({self.variant_var.get()})")

    def _save_rx_image(self):
        if not hasattr(self, "img_photo"):
            return
        os.makedirs("captures", exist_ok=True)
        fname = f"captures/{profile_family(self._backend_profile())}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        try:
            self.img_photo.write(fname, format="png")
            self.status_var.set(f"Saved image capture -> {fname}")
        except Exception as e:
            self.status_var.set(f"Save PNG error: {e}")

    def _toggle_rx_rec(self):
        if not self.rx_recording:
            self.rx_rec_frames = []
            self.rx_recording = True
            self._sync_rt()
            self.rec_btn.config(text="Stop & Save WAV")
            self.status_var.set("Recording cleaned SSB RX audio...")
        else:
            self.rx_recording = False
            self._sync_rt()
            self.rec_btn.config(text="Rec RX WAV")
            if self.rx_rec_frames:
                os.makedirs("recordings", exist_ok=True)
                sr = int(PROFILES[self._backend_profile()].sr)
                wav = np.clip(np.concatenate(self.rx_rec_frames), -1.0, 1.0)
                pcm = (wav * 32767.0).astype(np.int16)
                fname = f"recordings/ssb_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
                with wave.open(fname, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(pcm.tobytes())
                self.status_var.set(f"Saved RX recording -> {fname}")
                if hasattr(self, "rx_log") and self.rx_log.winfo_exists():
                    self.rx_log.insert(tk.END, f"Saved {len(wav)/sr:.1f}s cleaned RX audio -> {fname}\n")

    def _dvk_record(self, slot: str):
        sr = int(PROFILES[self._backend_profile()].sr)
        in_dev = self._parse_dev_idx(self.in_dev_var.get())
        self.status_var.set(f"Recording 4s DVK voice clip '{slot}'...")
        def _rec():
            try:
                data = sd.rec(int(sr * 4.0), samplerate=sr, channels=1, dtype="float32", device=in_dev)
                sd.wait()
                self.dvk_buffers[slot] = data[:, 0].copy()
                self.root.after(0, lambda: self.status_var.set(f"Stored 4s DVK clip '{slot}'."))
            except Exception as e:
                self.root.after(0, lambda: self.status_var.set(f"DVK record error: {e}"))
        threading.Thread(target=_rec, daemon=True).start()

    def _dvk_play(self, slot: str):
        if slot not in self.dvk_buffers:
            self.status_var.set(f"No clip recorded in '{slot}' yet — click Record 4s first.")
            return
        sr = int(PROFILES[self._backend_profile()].sr)
        self._play_tx_wav(self.dvk_buffers[slot] * 0.7, sr, f"TX DVK Clip: {slot}")

    # --- CAT, ROTOR & LOGGING ---

    def _put_rgb_photo(self, photo: tk.PhotoImage, rgb: np.ndarray):
        """Fast binary PPM blit (20x faster than Tcl hex strings) with safe fallback."""
        h, w, _ = rgb.shape
        try:
            photo.configure(data=f"P6 {w} {h} 255\n".encode("ascii") + rgb.tobytes())
        except Exception:
            rows = " ".join("{" + " ".join(f"#{r:02x}{g:02x}{b:02x}" for r, g, b in row) + "}" for row in rgb)
            photo.put(rows)

    def _scale_rgb(self, rgb: np.ndarray, tw: int, th: int) -> np.ndarray:
        if rgb.shape[1] == tw and rgb.shape[0] == th:
            return rgb
        try:
            from PIL import Image
            return np.asarray(Image.fromarray(rgb).resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)
        except Exception:
            yi = np.linspace(0, rgb.shape[0] - 1, th).astype(np.int32)
            xi = np.linspace(0, rgb.shape[1] - 1, tw).astype(np.int32)
            return np.ascontiguousarray(rgb[np.ix_(yi, xi)], dtype=np.uint8)

    def _blit_sstv_rx(self):
        if not hasattr(self, "img_canvas") or not self.img_canvas.winfo_exists():
            return
        cw = max(320, int(self.img_canvas.winfo_width()))
        ch = max(256, int(self.img_canvas.winfo_height()))
        src_rgb = self.decoder.sstv_dec.rgb_frame
        sh, sw, _ = src_rgb.shape
        scale = min((cw - 16) / float(sw), (ch - 16) / float(sh))
        tw = max(160, int(round(sw * scale)))
        th = max(128, int(round(sh * scale)))
        if getattr(self, "_sstv_rx_size", None) != (tw, th):
            self._sstv_rx_size = (tw, th)
            self.img_photo = tk.PhotoImage(width=tw, height=th)
            if hasattr(self, "img_item"):
                self.img_canvas.itemconfig(self.img_item, image=self.img_photo)
        if hasattr(self, "img_item"):
            self.img_canvas.coords(self.img_item, cw // 2, ch // 2)
        self._put_rgb_photo(self.img_photo, self._scale_rgb(src_rgb, tw, th))

    def _on_sstv_rx_resize(self, _event=None):
        if profile_family(self._backend_profile()) == "sstv":
            self._blit_sstv_rx()

    def _on_wf_resize(self, event):
        nw = max(180, int(event.width))
        nh = max(60, int(event.height) - 18)
        if abs(nw - self.wf_w) < 6 and abs(nh - self.wf_h) < 6:
            return
        old = self.wf_rows
        new_rows = np.zeros((nh, nw), dtype=np.uint8)
        copy_h = min(nh, old.shape[0])
        x_idx = np.linspace(0, old.shape[1] - 1, nw).astype(np.int32)
        new_rows[:copy_h] = old[:copy_h, x_idx]
        self.wf_w, self.wf_h = nw, nh
        self.wf_rows = new_rows
        self.wf_img = tk.PhotoImage(width=nw, height=nh)
        self.wf_canvas.itemconfig(self.wf_item, image=self.wf_img)

    def _on_stream_select(self, _e=None):
        if not hasattr(self, "stream_tree"):
            return
        sel = self.stream_tree.selection()
        if not sel:
            return
        vals = self.stream_tree.item(sel[0], "values")
        if vals:
            try:
                hz = float(vals[0])
                self.offset_hz_var.set(hz)
                self.decoder.selected_hz = hz
                self.status_var.set(f"Tuned RX cursor to stream @ {int(hz)} Hz")
            except Exception:
                pass

    def _open_hamlib_dialog(self):
        win = tk.Toplevel(self.root)
        win.title("Direct Hamlib Radio Configuration")
        win.geometry("540x360")
        win.configure(bg=PALETTE["bg"])

        models = list_hamlib_models()
        ports = list_serial_ports()
        model_labels = [lbl for _, lbl in models]

        frm = ttk.Frame(win, style="Card.TFrame", padding=12)
        frm.pack(fill="both", expand=True, padx=10, pady=10)

        filter_var = tk.StringVar()
        model_var = tk.StringVar(value=model_labels[0] if model_labels else "1: Hamlib Dummy")
        port_var = tk.StringVar(value=ports[0] if ports else "/dev/ttyUSB0")
        baud_var = tk.StringVar(value="19200")
        ptt_var = tk.StringVar(value="RIG")
        dcd_var = tk.StringVar(value="NONE")
        civ_var = tk.StringVar(value="")
        conf_var = tk.StringVar(value="")

        ttk.Label(frm, text="Search Radio:", style="Muted.TLabel").grid(row=0, column=0, sticky="w", pady=4)
        fe = ttk.Entry(frm, textvariable=filter_var)
        fe.grid(row=0, column=1, sticky="ew", padx=6, pady=4)

        ttk.Label(frm, text="Hamlib Model:", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=4)
        mcb = ttk.Combobox(frm, textvariable=model_var, values=model_labels, state="readonly")
        mcb.grid(row=1, column=1, sticky="ew", padx=6, pady=4)

        def _filter_models(*_):
            q = filter_var.get().strip().lower()
            filtered = [lbl for _, lbl in models if q in lbl.lower()] if q else model_labels
            mcb["values"] = filtered
            if filtered:
                model_var.set(filtered[0])
        filter_var.trace_add("write", _filter_models)

        ttk.Label(frm, text="Serial Port:", style="Muted.TLabel").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Combobox(frm, textvariable=port_var, values=ports).grid(row=2, column=1, sticky="ew", padx=6, pady=4)

        ttk.Label(frm, text="Baud Rate:", style="Muted.TLabel").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Combobox(frm, textvariable=baud_var, values=["4800", "9600", "19200", "38400", "57600", "115200"]).grid(row=3, column=1, sticky="ew", padx=6, pady=4)

        ttk.Label(frm, text="PTT Type (-P):", style="Muted.TLabel").grid(row=4, column=0, sticky="w", pady=4)
        ttk.Combobox(frm, textvariable=ptt_var, values=["RIG", "DTR", "RTS", "CM108", "GPIO", "NONE"], state="readonly").grid(row=4, column=1, sticky="ew", padx=6, pady=4)

        ttk.Label(frm, text="DCD Type (-D):", style="Muted.TLabel").grid(row=5, column=0, sticky="w", pady=4)
        ttk.Combobox(frm, textvariable=dcd_var, values=["NONE", "RIG", "DSR", "CTS", "CD"], state="readonly").grid(row=5, column=1, sticky="ew", padx=6, pady=4)

        ttk.Label(frm, text="CI-V Addr (-c):", style="Muted.TLabel").grid(row=6, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=civ_var).grid(row=6, column=1, sticky="ew", padx=6, pady=4)

        ttk.Label(frm, text="Extra -C Opts:", style="Muted.TLabel").grid(row=7, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=conf_var).grid(row=7, column=1, sticky="ew", padx=6, pady=4)
        frm.columnconfigure(1, weight=1)

        def _do_connect():
            mid = int(model_var.get().split(":", 1)[0])
            ok, msg = self.rig.connect_hamlib_direct(
                model_id=mid,
                rig_file=port_var.get(),
                serial_speed=int(baud_var.get() or 19200),
                ptt_type=ptt_var.get(),
                dcd_type=dcd_var.get(),
                civ_addr=civ_var.get(),
                extra_conf=conf_var.get(),
            )
            self.rig_backend_var.set("hamlib")
            self.rig_btn.config(text="Disconnect CAT" if ok else "Connect CAT")
            self.status_var.set(msg)
            if ok:
                win.destroy()
            else:
                messagebox.showerror("Hamlib Direct Error", msg, parent=win)

        btns = ttk.Frame(frm, style="Card.TFrame")
        btns.grid(row=8, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="left", padx=4)
        ttk.Button(btns, text="Connect Radio", style="Accent.TButton", command=_do_connect).pack(side="left", padx=4)

    def _toggle_rig(self):
        if self.rig.connected:
            self.rig.disconnect()
            self.rig_btn.config(text="Connect CAT")
            self.status_var.set("CAT disconnected.")
            return
        if self.rig_backend_var.get() == "hamlib":
            self._open_hamlib_dialog()
            return
        addr = self.rig_addr_var.get().strip()
        host, port = (addr.split(":", 1) if ":" in addr else (addr, "4532"))
        ok, msg = self.rig.connect(self.rig_backend_var.get(), host, int(port))
        self.rig_btn.config(text="Disconnect CAT" if ok and self.rig.connected else "Connect CAT")
        self.status_var.set(msg)

    def _set_rig_freq(self, freq_hz: float):
        self.rig.set_freq(freq_hz)
        self._update_vfo_display()

    def _update_vfo_display(self):
        mhz = self.rig.freq_hz / 1e6
        whole = int(mhz)
        rem = int(round((self.rig.freq_hz % 1_000_000)))
        self.vfo_var.set(f"{whole}.{rem // 1000:03d}.{rem % 1000:03d} MHz")
        self.rig_mode_var.set(f"{self.rig.mode}  {freq_to_band(self.rig.freq_hz)}")
        if hasattr(self, "band_map") and self.band_map.winfo_exists():
            self.band_map.update_state(self.rig.freq_hz)

    def _toggle_ptt(self):
        new_state = not self.rig.ptt
        self.rig.set_ptt(new_state)
        self.ptt_btn.config(text="PTT ON" if new_state else "PTT OFF", style="Danger.TButton" if new_state else "TButton")

    def _abort_tx(self):
        with self._tx_lock:
            self._tx_active = False
            self._tx_buf = np.zeros(0, dtype=np.float32)
            self._tx_pos = 0
        if self.rig.ptt:
            self._toggle_ptt()
        self.status_var.set("TX ABORTED — PTT OFF.")

    def _toggle_rotor(self):
        if self.rotor.connected:
            self.rotor.disconnect()
            self.rot_btn.config(text="Connect Rotor")
            self.rot_info_var.set(f"Az: {self.rotor.az:.1f}° | El: {self.rotor.el:.1f}° | Offline")
            return
        addr = self.rot_addr_var.get().strip()
        host, port = (addr.split(":", 1) if ":" in addr else (addr, "4533"))
        ok, msg = self.rotor.connect(host, int(port))
        self.rot_btn.config(text="Disconnect Rotor" if ok else "Connect Rotor")
        self.status_var.set(msg)

    def _steer_grid(self, long_path: bool = False):
        res = bearing_and_distance(self.my_grid_var.get(), self.rot_grid_var.get())
        if res is None:
            self.status_var.set("Invalid Maidenhead grid (need 4 or 6 chars, e.g. FN31).")
            return
        az, km, mi = res
        if long_path:
            az = (az + 180.0) % 360.0
            km = max(0.0, 40075.0 - km)
            mi = km * 0.621371
        self.rotor.set_position(az, 0.0)
        self._draw_compass(self.rotor.az, az)
        tag = "LP" if long_path else "SP"
        self.rot_info_var.set(f"Target ({tag}): {az:.1f}° | {km:.0f} km ({mi:.0f} mi)")
        self.status_var.set(f"Steering rotor -> {az:.1f}° ({tag})")

    def _draw_compass(self, cur_az: float, target_az: float | None):
        self.compass.delete("all")
        cx, cy, r = 110, 110, 86
        self.compass.create_oval(cx - r, cy - r, cx + r, cy + r, outline=PALETTE["border"], width=2)
        for lbl, deg in [("N", 0), ("E", 90), ("S", 180), ("W", 270)]:
            rad = math.radians(deg - 90)
            self.compass.create_text(cx + (r + 12) * math.cos(rad), cy + (r + 12) * math.sin(rad), text=lbl, fill=PALETTE["muted"], font=("TkDefaultFont", 8, "bold"))
        if target_az is not None:
            rad = math.radians(target_az - 90)
            self.compass.create_line(cx, cy, cx + r * 0.9 * math.cos(rad), cy + r * 0.9 * math.sin(rad), fill=PALETTE["amber"], width=2, dash=(4, 2))
        rad = math.radians(cur_az - 90)
        self.compass.create_line(cx, cy, cx + r * 0.85 * math.cos(rad), cy + r * 0.85 * math.sin(rad), fill=PALETTE["sage"], width=3, arrow=tk.LAST)

    def _start_cat_poller(self):
        def _loop():
            while not self._closing:
                if self.rig.connected:
                    self.rig.poll()
                    if not self._closing:
                        self.root.after(0, self._update_vfo_display)
                if self.rotor.connected:
                    self.rotor.poll()
                    if not self._closing:
                        self.root.after(0, lambda: (self._draw_compass(self.rotor.az, None), self.rot_info_var.set(f"Az: {self.rotor.az:.1f}° | El: {self.rotor.el:.1f}° | Connected")))
                time.sleep(0.8)
        threading.Thread(target=_loop, daemon=True).start()

    def _check_dupe(self):
        c = self.qso_call_var.get().strip().upper()
        if not c:
            self.dupe_var.set("")
            return
        band = freq_to_band(self.rig.freq_hz)
        adif_mode, _ = map_adif_mode(self._backend_profile(), self.variant_var.get())
        self.dupe_var.set("DUPE!" if self.logger.is_dupe(c, band, adif_mode) else "New QSO")

    def _log_qso(self):
        call = self.qso_call_var.get().strip().upper()
        if not call:
            self.status_var.set("Enter a Callsign before logging QSO.")
            return
        rec = self.logger.log_qso(
            call=call, freq_hz=self.rig.freq_hz, profile_name=self._backend_profile(), variant=self.variant_var.get(),
            rst_sent=self.qso_rst_s_var.get(), rst_rcvd=self.qso_rst_r_var.get(),
            grid=self.qso_grid_var.get(), name=self.qso_name_var.get(),
            notes=self.qso_notes_var.get(), my_call=self.my_call_var.get(), my_grid=self.my_grid_var.get(),
            sig=self.qso_sig_var.get(), sig_info=self.qso_sig_info_var.get(),
            utc_override=datetime.datetime.fromtimestamp(time.time() + self.wwv_clock_offset_sec, tz=datetime.timezone.utc),
        )
        self._refresh_log_table()
        self.qso_call_var.set("")
        self.qso_grid_var.set("")
        self.qso_name_var.set("")
        self.qso_notes_var.set("")
        self.qso_sig_info_var.set("")
        self.status_var.set(f"Logged QSO: {rec['CALL']} ({rec['BAND']} {rec['MODE']}) -> {self.logger.path}")

    def _refresh_log_table(self):
        for item in self.log_tree.get_children():
            self.log_tree.delete(item)
        for r in reversed(self.logger.records[-100:]):
            self.log_tree.insert("", "end", values=(
                r.get("QSO_DATE", ""), r.get("TIME_ON", "")[:4], r.get("CALL", ""),
                r.get("BAND", ""), r.get("MODE", ""), r.get("RST_SENT", ""), r.get("GRIDSQUARE", ""),
            ))

    def _export_csv(self):
        p = self.logger.export_csv("shack_log.csv")
        self.status_var.set(f"Exported CSV -> {p}")

    def _on_heard_select(self, _e=None):
        sel = self.heard_tree.selection()
        if not sel:
            return
        vals = self.heard_tree.item(sel[0], "values")
        if len(vals) >= 5:
            self.qso_call_var.set(vals[1])
            if vals[4]:
                self.qso_grid_var.set(vals[4])
                self.rot_grid_var.set(vals[4])
            try:
                hz = float(vals[2])
                self.offset_hz_var.set(hz)
                self.decoder.selected_hz = hz
            except Exception:
                pass
            self.status_var.set(f"Selected {vals[1]} @ {vals[2]} Hz")

    def _clear_heard(self):
        self.decoder.heard.clear()
        for item in self.heard_tree.get_children():
            self.heard_tree.delete(item)

    def _open_manual(self):
        win = tk.Toplevel(self.root)
        win.title("Operator User Manual — ML Radio Shack Console")
        win.geometry("780x640")
        win.configure(bg=PALETTE["bg"])
        txt = scrolledtext.ScrolledText(win, bg=PALETTE["input"], fg=PALETTE["fg"], font=("Monospace", 10), wrap="word", padx=12, pady=12, relief="flat")
        txt.pack(fill="both", expand=True)
        _man_path = "USER_MANUAL.md"
        if not os.path.exists(_man_path) and getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
            _man_path = os.path.join(sys._MEIPASS, "USER_MANUAL.md")
        if os.path.exists(_man_path):
            with open(_man_path, "r", encoding="utf-8") as f:
                txt.insert("1.0", f.read())
        else:
            txt.insert("1.0", "USER_MANUAL.md not found.")
        txt.config(state="disabled")

    # --- AUDIO, PREFILTER, DECODE & TX ---

    def _on_mode_change(self, *_args, preserve_variant: bool = False):
        disp = self.profile_var.get()
        if disp == PACKET_DISPLAY_NAME:
            if not preserve_variant or self.variant_var.get() not in MODE_VARIANTS["packet"]:
                self.variant_var.set(MODE_VARIANTS["packet"][0])
        elif not preserve_variant:
            self.variant_var.set(MODE_VARIANTS[profile_family(disp)][0])

        backend = self._backend_profile()
        self._ola_tail = None
        sr = int(PROFILES[backend].sr)
        self.decoder.configure(backend, sr=sr, variant=self.variant_var.get(), usos=self.rtty_usos_var.get(), rev=self.rtty_rev_var.get())
        self._rebuild_dynamic_panel(disp)
        self._sync_rt()
        self._restart_audio_if_sr_changed(sr)
        if self.auto_qsy_var.get():
            self._apply_calling_freq(fallback_any_band=True)
        mp, at = resolve_model_path(PROFILES[backend].onnx_file, tier=self.tier_var.get())
        self.status_var.set(f"Mode: {disp} -> {self.variant_var.get()} [{at}] ({os.path.basename(mp)} @ {sr} Hz)")

    def _on_variant_change(self, *_args):
        disp = self.profile_var.get()
        var = self.variant_var.get()
        backend = self._backend_profile(disp, var)
        sr = int(PROFILES[backend].sr)
        if profile_family(backend) == "cw":
            if "32" in var:
                self.cw_wpm_var.set(32)
            elif "12" in var and "Farnsworth" not in var:
                self.cw_wpm_var.set(12)
            else:
                self.cw_wpm_var.set(20)
        self._ola_tail = None
        self.decoder.configure(backend, sr=sr, variant=var, usos=self.rtty_usos_var.get(), rev=self.rtty_rev_var.get())
        self._sync_rt()
        if disp == PACKET_DISPLAY_NAME:
            self.dynamic_frame.config(text=f"AX.25 PACKET & APRS CONSOLE  —  {backend} ({sr} Hz)")
        self._restart_audio_if_sr_changed(sr)
        if self.auto_qsy_var.get():
            self._apply_calling_freq(fallback_any_band=False)
        mp, at = resolve_model_path(PROFILES[backend].onnx_file, tier=self.tier_var.get())
        self.status_var.set(f"Variant -> {var} [{at}] ({os.path.basename(mp)} @ {sr} Hz)")

    def _on_tier_change(self, *_args):
        t = self.tier_var.get()
        self._ola_tail = None
        cls_t = self.detector.set_tier(t)
        self._sync_rt()
        backend = self._backend_profile()
        mp, at = resolve_model_path(PROFILES[backend].onnx_file, tier=t)
        self.status_var.set(f"Tier: {t.upper()} | Backend={backend} [{at}] ({os.path.basename(mp)}) | Classifier=[{cls_t}]")

    def _on_waterfall_click(self, event):
        hz = 300.0 + (np.clip(event.x, 0, self.wf_w) / float(self.wf_w)) * 2700.0
        self.offset_hz_var.set(float(hz))
        self.decoder.selected_hz = float(hz)
        self.status_var.set(f"RX/TX audio cursor tuned to {int(hz)} Hz")

    def _get_session(self, profile_name: str, tier: str):
        key = (profile_name, tier)
        if key in self.sessions:
            return self.sessions[key], self.session_tiers[key]
        if profile_name in self.custom_model_overrides and os.path.exists(self.custom_model_overrides[profile_name]):
            mp, at = self.custom_model_overrides[profile_name], 'custom'
        else:
            prof = PROFILES[profile_name]
            mp, at = resolve_model_path(prof.onnx_file, tier=tier)
        if not os.path.exists(mp):
            return None, "missing"
        sess = create_ort_session(mp, active_tier=at)
        self.sessions[key] = sess
        self.session_tiers[key] = at
        return sess, at

    def _run_tf_stft(self, sess, wav: np.ndarray, sr: int) -> np.ndarray:
        f_bins = sess.get_inputs()[0].shape[2]
        n_fft = (int(f_bins) - 1) * 2 if isinstance(f_bins, int) else 512
        hop = n_fft // 4
        _, _, Z = sp_stft(wav.astype(np.float32), fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
        x_ri = np.stack([Z.real, Z.imag], axis=0)[None, ...].astype(np.float32)
        y_ri = sess.run(None, {"spec_ri": x_ri})[0][0]
        _, out = sp_istft(y_ri[0] + 1j * y_ri[1], fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
        if len(out) < len(wav):
            out = np.pad(out, (0, len(wav) - len(out)))
        out = out[:len(wav)].astype(np.float32)
        ov = min(len(out) // 4, 256)
        if ov > 0 and self._ola_tail is not None and len(self._ola_tail) == ov:
            fade = np.linspace(0.0, 1.0, ov, dtype=np.float32)
            out[:ov] = self._ola_tail * (1.0 - fade) + out[:ov] * fade
        self._ola_tail = out[-ov:].copy() if ov > 0 else None
        return out

    def _expand_macro(self, tmpl: str) -> str:
        return (
            tmpl.replace("<MYCALL>", self.my_call_var.get().strip().upper() or "N0CALL")
                .replace("<CALL>", self.qso_call_var.get().strip().upper() or "CQ")
                .replace("<GRID>", self.my_grid_var.get().strip().upper() or "EL96")
                .replace("<RST>", self.qso_rst_s_var.get().strip() or "599")
                .replace("<FREQ>", f"{self.rig.freq_hz / 1e6:.3f}")
        )

    def _tx_macro(self, tmpl: str):
        msg = self._expand_macro(tmpl)
        if hasattr(self, "tx_entry") and self.tx_entry.winfo_exists():
            self.tx_entry.delete(0, tk.END)
            self.tx_entry.insert(0, msg)
        self._tx_text(msg)

    def _tx_tune(self):
        sr = int(PROFILES[self._backend_profile()].sr)
        hz = float(self.offset_hz_var.get())
        t = np.arange(int(sr * 1.5), dtype=np.float32) / float(sr)
        self._play_tx_wav((0.35 * np.sin(2.0 * np.pi * hz * t)).astype(np.float32), sr, f"TUNE @ {int(hz)} Hz")

    def _tx_text(self, text: str):
        mode = self._backend_profile()
        fam = profile_family(mode)
        var = self.variant_var.get()
        sr = int(PROFILES[mode].sr)
        hz = float(self.offset_hz_var.get())
        rng = np.random.default_rng()
        n = int(sr * 2.0)

        if fam == "cw":
            wav = encode_cw_text(text or "CQ DE N0CALL", sr=sr, freq_hz=float(self.cw_pitch_var.get()), wpm=float(self.cw_wpm_var.get()), farnsworth=("Farnsworth" in var))
        elif fam == "rtty":
            wav = encode_rtty_text(text or "CQ DE N0CALL", sr=sr, center_hz=hz, variant=var, rev_override=self.rtty_rev_var.get())
        elif fam == "psk31":
            wav = encode_psk_text(text or "CQ DE N0CALL", sr=sr, center_hz=hz, variant=var)
        elif fam == "sstv":
            wav = encode_sstv_test_card(sr=sr, variant=var)
        elif fam == "wefax":
            wav = encode_wefax_signal(sr=sr, variant=var)
        elif fam == "ifk":
            wav = make_thor_signal(n, sr, rng=rng) if "THOR" in var else make_dominoex_signal(n, sr, rng=rng)
        elif fam == "mfsk16":
            wav = make_mfsk16_signal(n, sr, rng=rng)
        elif fam == "mt63":
            wav = make_mt63_signal(n, sr, rng=rng)
        elif fam == "olivia":
            preset = var.replace("Olivia ", "").strip()
            try:
                wav = make_olivia_signal(n, sr, preset=preset, center_hz=hz, rng=rng)
            except Exception:
                wav = make_olivia_signal(n, sr, center_hz=hz, rng=rng)
        elif fam == "ft8_js8":
            wav = make_ft8_js8_signal(int(sr * 3.0), sr=sr, variant=var, base_hz=hz)
        elif fam == "ft4_ft2":
            wav = make_ft4_ft2_signal(int(sr * 2.5), sr=sr, variant=var, base_hz=hz)
        elif fam == "hell":
            wav = encode_hell_text(text or "CQ DE N0CALL", sr=sr, center_hz=hz, variant=var)
        elif fam == "wspr":
            wav = make_wspr_signal(int(sr * 3.0), sr=sr, base_hz=1500.0)
        elif fam == "msk144":
            wav = make_msk144_signal(int(sr * 1.2), sr=sr, base_hz=1500.0)
        else:
            wav = encode_cw_text(text or "CQ", sr=sr, freq_hz=hz)

        self._play_tx_wav((wav * 0.4).astype(np.float32), sr, f"TX {var}: {text[:36]}")

    def _play_tx_wav(self, wav: np.ndarray, sr: int, label: str):
        """Glitch-free, thread-safe TX playback. Uses the active sd.Stream directly to prevent PortAudio tcache crashes."""
        drive = max(0.05, min(1.0, float(self.tx_drive_var.get()) / 100.0))
        peak = float(np.max(np.abs(wav)) + 1e-6)
        arr = np.ascontiguousarray((wav / peak) * drive, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return

        # Case A: Audio stream is active -> queue directly into callback (ZERO concurrent PortAudio streams!)
        if self.stream is not None and self._active_sr is not None:
            if sr != self._active_sr:
                # Linear resample to active stream sample rate
                new_len = max(1, int(round(len(arr) * (self._active_sr / float(sr)))))
                arr = np.interp(
                    np.linspace(0, len(arr) - 1, new_len),
                    np.arange(len(arr)),
                    arr,
                ).astype(np.float32)
            with self._tx_lock:
                self._tx_buf = np.ascontiguousarray(arr, dtype=np.float32)
                self._tx_pos = 0
                self._tx_active = True
            if self.rig.connected:
                self.rig.set_ptt(True)
            if not self._closing:
                self.root.after(0, lambda: self.status_var.set(label))
            return

        # Case B: RX audio stream is stopped -> serialized dedicated OutputStream (never sd.play!)
        out_dev = self._parse_dev_idx(self.out_dev_var.get())
        def _worker():
            with self._tx_stream_lock:
                if self.rig.connected:
                    self.rig.set_ptt(True)
                if not self._closing:
                    self.root.after(0, lambda: self.status_var.set(label))
                try:
                    with sd.OutputStream(samplerate=sr, channels=1, dtype="float32", device=out_dev) as ostream:
                        chunk = 2048
                        self._tx_active = True
                        for i in range(0, len(arr), chunk):
                            if not self._tx_active or self._closing:
                                break
                            seg = np.ascontiguousarray(arr[i:i + chunk], dtype=np.float32)
                            ostream.write(seg[:, None])
                except Exception as e:
                    if not self._closing:
                        self.root.after(0, lambda: self.status_var.set(f"TX audio error: {e}"))
                finally:
                    self._tx_active = False
                    if self.rig.connected:
                        self.rig.set_ptt(False)
                    if not self._closing:
                        self.root.after(0, lambda: self.status_var.set("TX complete — RX ready."))
        threading.Thread(target=_worker, daemon=True).start()

    def _clear_rx(self):
        if hasattr(self, "rx_log") and self.rx_log.winfo_exists():
            self.rx_log.delete("1.0", tk.END)
        if hasattr(self, "multi_log") and self.multi_log.winfo_exists():
            self.multi_log.delete("1.0", tk.END)
        if hasattr(self, "msk_tree") and self.msk_tree.winfo_exists():
            for i in self.msk_tree.get_children():
                self.msk_tree.delete(i)
        if hasattr(self, "pkt_tree") and self.pkt_tree.winfo_exists():
            for i in self.pkt_tree.get_children():
                self.pkt_tree.delete(i)
        if hasattr(self, "img_photo"):
            self.img_row = 0
            self.decoder.sstv_dec.reset_frame()
            if profile_family(self._backend_profile()) == "sstv":
                self._blit_sstv_rx()

    def _toggle_audio(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
            self._active_sr = None
            self.start_btn.config(text="Start Audio", style="Sage.TButton")
            self.status_var.set("Audio stopped.")
            return

        self._sync_rt()
        sr = int(PROFILES[self._rt["profile"]].sr)
        in_dev = self._parse_dev_idx(self.in_dev_var.get())
        out_dev = self._parse_dev_idx(self.out_dev_var.get())

        def callback(indata, outdata, frames, _time_info, _status):
            if self._closing:
                outdata.fill(0.0)
                return
            rt = self._rt
            mono = indata[:, 0].astype(np.float32)

            if rt["auto"] and not rt["lock_auto"] and not self._tx_active and self.detector.available():
                det = self.detector.update(mono)
                if det:
                    tprof = MODE_TO_PROFILE_KEY.get(det)
                    if tprof and tprof in PROFILES and tprof != rt["profile"]:
                        rt["profile"] = tprof
                        self.root.after(0, lambda p=tprof: self._apply_auto_profile(p))

            sess, _ = self._get_session(rt["profile"], rt["tier"])
            if rt["bypass"] or sess is None:
                out = mono
            else:
                in_name = sess.get_inputs()[0].name
                if in_name == "spec_ri":
                    den = self._run_tf_stft(sess, mono, sr)
                elif in_name == "iq_amp":
                    den = mono
                else:
                    den = sess.run(None, {in_name: mono[None, None, :]})[0][0, 0, :]
                w = rt["wet"]
                n = min(len(mono), len(den))
                out = (w * den[:n] + (1.0 - w) * mono[:n]).astype(np.float32)

            # Audio squelch gate (useful for SSB Voice)
            n = min(len(out), frames)
            chunk_out = out[:n]
            if rt["squelch_db"] > -59.5:
                rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(chunk_out ** 2))) + 1e-9)
                if rms_db < rt["squelch_db"]:
                    chunk_out = np.zeros_like(chunk_out)

            if rt["recording"]:
                self.rx_rec_frames.append(chunk_out.copy())

            tx_done = False
            with self._tx_lock:
                if self._tx_active:
                    rem = len(self._tx_buf) - self._tx_pos
                    take = min(frames, rem)
                    if take > 0:
                        outdata[:take, 0] = self._tx_buf[self._tx_pos:self._tx_pos + take]
                        self._tx_pos += take
                    if take < frames:
                        outdata[take:, 0] = 0.0
                    if self._tx_pos >= len(self._tx_buf):
                        self._tx_active = False
                        tx_done = True
                else:
                    outdata[:n, 0] = chunk_out
                    if n < frames:
                        outdata[n:, 0] = 0.0
            if tx_done:
                if self.rig.connected:
                    self.rig.set_ptt(False)
                if not self._closing:
                    self.root.after(0, lambda: self.status_var.set("TX complete — RX ready."))

            if rt["bp_en"] or rt["notch_en"]:
                self.pb_filter.configure(sr, rt["bp_en"], 300.0, 2800.0, rt["notch_en"], rt["notch_hz"])
                chunk_out = self.pb_filter.process(chunk_out)
            if rt["wwv_on"]:
                self.wwv_dec.set_sr(sr)
                self.wwv_dec.feed(mono[:n])
            dec = self.decoder.process(chunk_out, multi=rt["multi"])
            if rt["auto_rec"]:
                _trig = bool(dec.get("selected_text") or dec.get("packets") or (dec.get("sstv") and dec["sstv"].get("vis_mode")))
                self.recorder.feed(
                    mono[:n], chunk_out, sr,
                    meta={
                        "profile": rt["profile"],
                        "family": profile_family(rt["profile"]),
                        "tier": rt["tier"],
                        "freq_hz": self.rig.freq_hz,
                        "band": freq_to_band(self.rig.freq_hz),
                    },
                    triggered=_trig,
                )
            if not self.audio_q.full():
                self.audio_q.put_nowait((mono.copy(), chunk_out.copy(), dec, sr))

        try:
            self.stream = sd.Stream(
                device=(in_dev, out_dev), samplerate=sr, blocksize=2048,
                channels=1, dtype="float32", callback=callback,
            )
            self.stream.start()
            self._active_sr = sr
            self.start_btn.config(text="Stop Audio", style="Danger.TButton")
            self.status_var.set(f"Streaming live @ {sr} Hz...")
        except Exception as e:
            messagebox.showerror("Audio Stream Error", str(e))

    def _ui_tick(self):
        if self._closing:
            return
        now_t = time.time() + self.wwv_clock_offset_sec
        wwv_tag = " [WWV]" if abs(self.wwv_clock_offset_sec) > 1e-4 else ""
        self.utc_var.set(time.strftime("UTC %H:%M:%S", time.gmtime(now_t)) + wwv_tag)
        if self.wwv_active_var.get():
            ws = self.wwv_dec.snapshot()
            tk_txt = f"{ws['tick_offset_ms']:+.1f} ms" if ws["tick_offset_ms"] is not None else "--"
            dt_txt = ws["decoded_utc"].strftime("%Y-%m-%d %H:%M:%SZ") if ws["decoded_utc"] else "Waiting for 60s BCD frame..."
            self.wwv_status_var.set(f"Station: {ws['station']} | Tick Err: {tk_txt}\nBCD UTC: {dt_txt}")
            self.wwv_bits_var.set(f"BCD Stream: {ws['recent_symbols'] or '--'}")
        if (now_t - self._last_ntp_check) >= 15.0:
            self._last_ntp_check = now_t
            off = get_ntp_offset_ms()
            if off is not None:
                self.ntp_var.set(f"NTP: {off:+.1f} ms")
                if hasattr(self, "ntp_lbl"):
                    col = PALETTE["sage"] if abs(off) <= 45 else (PALETTE["amber"] if abs(off) <= 180 else PALETTE["red"])
                    self.ntp_lbl.config(foreground=col)
            else:
                self.ntp_var.set("NTP: local")

        if hasattr(self, "wspr_prog") and self.wspr_prog.winfo_exists():
            el_w = now_t % 120.0
            self.wspr_prog["value"] = (el_w / 120.0) * 100.0
            self.wspr_cycle_var.set(f"WSPR Slot: {el_w:5.1f} / 120.0s")

        if hasattr(self, "ft_prog") and self.ft_prog.winfo_exists():
            cyc = self.decoder.ft_dec.cycle_sec
            el = now_t % cyc
            self.ft_prog["value"] = (el / cyc) * 100.0
            slot_lbl = "EVEN" if (int(now_t // cyc) % 2 == 0) else "ODD"
            self.ft_cycle_var.set(f"{slot_lbl}  {el:4.1f} / {cyc:.1f}s")
        try:
            raw, den, dec, sr = self.audio_q.get_nowait()
            in_pk = float(np.max(np.abs(raw)) + 1e-9)
            out_pk = float(np.max(np.abs(den)) + 1e-9)
            conf = getattr(self.detector, "last_conf", 0.0) * 100.0
            clip = " CLIP!" if in_pk >= 0.98 else ""
            rec_tag = f" | Rec:{self.recorder.saved_count}" if self.auto_rec_var.get() else ""
            self.meter_var.set(f"IN:{20*np.log10(in_pk):5.1f}dB | OUT:{20*np.log10(out_pk):5.1f}dB{clip} | Conf:{conf:3.0f}%{rec_tag}")

            # Live S-Meter Bar (CAT S-meter if connected, else RX audio level)
            if hasattr(self, "smeter_canvas") and self.smeter_canvas.winfo_exists():
                self.smeter_canvas.delete("all")
                if self.rig.connected:
                    frac = float(np.clip((self.rig.s_meter_db + 54.0) / 94.0, 0.0, 1.0))
                    s_txt = f"S{min(9, max(1, int((self.rig.s_meter_db + 54)/6)))}+" if self.rig.s_meter_db > 0 else f"S{min(9, max(0, int((self.rig.s_meter_db + 54)/6)))}"
                else:
                    in_db_sm = 20.0 * np.log10(in_pk)
                    frac = float(np.clip((in_db_sm + 60.0) / 60.0, 0.0, 1.0))
                    s_txt = f"S{min(9, max(0, int(frac * 9)))}"
                fw = int(frac * 112)
                col = PALETTE["sage"] if frac < 0.65 else (PALETTE["amber"] if frac < 0.88 else PALETTE["red"])
                self.smeter_canvas.create_rectangle(2, 3, 2 + fw, 19, fill=col, outline="")
                self.smeter_canvas.create_text(58, 11, text=s_txt, fill="#ffffff", font=("Monospace", 8, "bold"))

            # Oscilloscope
            self.osc_canvas.delete("trace")
            ow = max(200, self.osc_canvas.winfo_width())
            oh = max(100, self.osc_canvas.winfo_height())
            mid = oh / 2.0
            step = max(1, len(raw) // ow)
            pts_r, pts_d = [], []
            for i in range(0, min(len(raw), ow * step), step):
                x = i / step
                pts_r.extend([x, mid - np.clip(raw[i], -1.0, 1.0) * (mid - 10)])
                pts_d.extend([x, mid - np.clip(den[i], -1.0, 1.0) * (mid - 10)])
            if len(pts_r) >= 4:
                self.osc_canvas.create_line(*pts_r, fill=PALETTE["accent"], tags="trace")
                self.osc_canvas.create_line(*pts_d, fill=PALETTE["sage"], tags="trace")

            # Full-Width Dynamic PPM Waterfall + Frequency Ruler
            spec = np.abs(np.fft.rfft(den * np.hanning(len(den))))
            freqs = np.fft.rfftfreq(len(den), 1.0 / sr)
            mask = (freqs >= 300.0) & (freqs <= 3000.0)
            sub = np.log1p(spec[mask])
            if len(sub) > 4:
                idx = np.linspace(0, len(sub) - 1, self.wf_w).astype(np.int32)
                row = np.clip((sub[idx] / (float(sub.max()) + 1e-6)) * 255.0, 0, 255).astype(np.uint8)
                self.wf_rows = np.roll(self.wf_rows, 1, axis=0)
                self.wf_rows[0] = row
                self._put_rgb_photo(self.wf_img, self._wf_lut_rgb[self.wf_rows])

            self.wf_canvas.delete("overlay")
            cx = ((self.offset_hz_var.get() - 300.0) / 2700.0) * self.wf_w
            self.wf_canvas.create_line(cx, 0, cx, self.wf_h, fill=PALETTE["red"], width=1, tags="overlay")
            if self.notch_en_var.get():
                nx = ((self.notch_hz_var.get() - 300.0) / 2700.0) * self.wf_w
                self.wf_canvas.create_line(nx, 0, nx, self.wf_h, fill="#38bdf8", width=2, dash=(3, 2), tags="overlay")
            for f_hz in dec.get("active_freqs", []):
                mx = ((f_hz - 300.0) / 2700.0) * self.wf_w
                self.wf_canvas.create_line(mx, 0, mx, 7, fill=PALETTE["amber"], width=2, tags="overlay")
            # Frequency axis ticks along bottom 18px
            self.wf_canvas.create_line(0, self.wf_h, self.wf_w, self.wf_h, fill=PALETTE["border"], tags="overlay")
            for tick_hz in (500, 1000, 1500, 2000, 2500, 3000):
                tx = ((tick_hz - 300.0) / 2700.0) * self.wf_w
                self.wf_canvas.create_line(tx, self.wf_h, tx, self.wf_h + 4, fill=PALETTE["muted"], tags="overlay")
                self.wf_canvas.create_text(tx, self.wf_h + 11, text=f"{tick_hz}", fill=PALETTE["muted"], font=("Monospace", 7), tags="overlay")

            # Mode-specific live indicators
            if dec["cw_wpm"] > 0 and hasattr(self, "cw_est_lbl") and self.cw_est_lbl.winfo_exists():
                self.cw_est_lbl.config(text=f"RX Est: {dec['cw_wpm']:.0f} WPM")

            if hasattr(self, "rtty_tune_canvas") and self.rtty_tune_canvas.winfo_exists():
                m, s = dec["rtty_ms"]
                self.rtty_tune_canvas.delete("all")
                tot = m + s + 1e-6
                mw = int((m / tot) * 60)
                sw = int((s / tot) * 60)
                self.rtty_tune_canvas.create_rectangle(64 - mw, 4, 64, 16, fill=PALETTE["amber"], outline="")
                self.rtty_tune_canvas.create_rectangle(66, 4, 66 + sw, 16, fill=PALETTE["sage"], outline="")

            if dec["selected_text"] and hasattr(self, "rx_log") and self.rx_log.winfo_exists():
                self.rx_log.insert(tk.END, dec["selected_text"])
                self.rx_log.see(tk.END)
            # Fldigi-style Simultaneous Multi-Stream Signal Browser
            if dec.get("streams") and hasattr(self, "stream_tree") and self.stream_tree.winfo_exists():
                existing = {self.stream_tree.item(i, "values")[0]: i for i in self.stream_tree.get_children()}
                active_keys = set()
                for f_bin, snr, buf_txt in dec["streams"]:
                    fk = str(f_bin)
                    active_keys.add(fk)
                    vals = (fk, f"{snr:+.0f} dB", buf_txt.replace("\n", " ")[-68:])
                    if fk in existing:
                        self.stream_tree.item(existing[fk], values=vals)
                    else:
                        self.stream_tree.insert("", "end", values=vals)
                for fk, iid in existing.items():
                    if fk not in active_keys:
                        self.stream_tree.delete(iid)

            # Automatic Packet Submode Switching
            pkt_auto = dec.get("packet_auto_variant")
            if pkt_auto and self.auto_pkt_var.get() and self.profile_var.get() == PACKET_DISPLAY_NAME and pkt_auto != self.variant_var.get():
                self.variant_var.set(pkt_auto)
                self._on_variant_change()

            # Decoded Packets + Live APRS Map Plotting
            if dec["packets"] and hasattr(self, "pkt_tree") and self.pkt_tree.winfo_exists():
                utc = time.strftime("%H:%M:%S", time.gmtime())
                for p in dec["packets"]:
                    self.pkt_tree.insert("", 0, values=(utc, p["from"], p["to"], p["path"], p["info"]))
                    pos = parse_aprs_position(p["to"], p["info"])
                    if pos and hasattr(self, "aprs_map") and self.aprs_map.winfo_exists():
                        self.aprs_map.add_station(p["from"], pos["lat"], pos["lon"], pos["symbol"], pos["comment"])

            # Full-Color Auto-VIS SSTV Decoder Blit
            if dec.get("sstv") and hasattr(self, "img_photo"):
                sres = dec["sstv"]
                if sres.get("vis_mode"):
                    self.status_var.set(f"SSTV VIS Auto-Detected -> {sres['mode']}!")
                if sres.get("updated"):
                    self._blit_sstv_rx()
                if hasattr(self, "sync_lbl") and self.sync_lbl.winfo_exists():
                    pct = int(sres.get("progress", 0.0) * 100)
                    self.sync_lbl.config(
                        text=f"{sres['mode']}  |  {'SYNC' if sres['sync'] else 'SCAN'}  ({pct}%)",
                        foreground=PALETTE["sage"] if sres["sync"] else PALETTE["amber"],
                    )

            if dec.get("hell_cols") and hasattr(self, "hell_photo"):
                cols = dec["hell_cols"]
                shift = len(cols)
                if shift < self.hell_w:
                    self.hell_tape = np.roll(self.hell_tape, -shift, axis=1)
                    for ci, col in enumerate(cols):
                        self.hell_tape[:, self.hell_w - shift + ci] = col
                # 3x vertical upscale & warm amber-phosphor tint
                up = np.repeat(self.hell_tape, 3, axis=0)
                rgb = np.stack([up, (up * 0.82).astype(np.uint8), (up * 0.35).astype(np.uint8)], axis=-1)
                self._put_rgb_photo(self.hell_photo, rgb)

            if dec.get("wspr_decodes") and hasattr(self, "wspr_tree") and self.wspr_tree.winfo_exists():
                for wd in dec["wspr_decodes"]:
                    self.wspr_tree.insert("", 0, values=(wd["utc"], f"{wd['snr']:+d}", str(wd["hz"]), wd["msg"]))
            if dec.get("msk_pings") and hasattr(self, "msk_tree") and self.msk_tree.winfo_exists():
                for mp_item in dec["msk_pings"]:
                    self.msk_tree.insert("", 0, values=(mp_item["utc"], f"{mp_item['snr']:+d}", str(mp_item["dur_ms"]), mp_item["msg"]))
            if dec.get("ft_decodes") and hasattr(self, "ft_band_tree") and self.ft_band_tree.winfo_exists():
                for fd in dec["ft_decodes"]:
                    self.ft_band_tree.insert("", 0, values=(fd["utc"], f"{fd['snr']:+d}", f"{fd['dt']:+.1f}", str(fd["hz"]), fd["msg"]))
                # Trim table to last 120 rows
                kids = self.ft_band_tree.get_children()
                for k_id in kids[120:]:
                    self.ft_band_tree.delete(k_id)

            if dec["scanline"] is not None and hasattr(self, "img_photo"):
                row_hex = "{" + " ".join(f"#{v:02x}{v:02x}{v:02x}" for v in dec["scanline"]) + "}"
                self.img_photo.put(row_hex, to=(0, self.img_row % 192))
                self.img_row += 1
                if hasattr(self, "sync_lbl") and self.sync_lbl.winfo_exists():
                    self.sync_lbl.config(
                        text="SYNC: LOCKED" if dec["sync"] else "SYNC: SCANNING",
                        foreground=PALETTE["sage"] if dec["sync"] else PALETTE["muted"],
                    )

            if self.decoder.heard:
                existing = {self.heard_tree.item(i, "values")[1]: i for i in self.heard_tree.get_children()}
                for c, info in list(self.decoder.heard.items()):
                    az_txt = "--"
                    if info.get("grid"):
                        b = bearing_and_distance(self.my_grid_var.get(), info["grid"])
                        if b:
                            az_txt = f"{b[0]:.0f}°"
                    vals = (info["utc"], c, str(info["offset_hz"]), f"{info['snr']:+.0f}", info.get("grid", ""), az_txt)
                    if c in existing:
                        self.heard_tree.item(existing[c], values=vals)
                    else:
                        self.heard_tree.insert("", 0, values=vals)
                if hasattr(self, "band_map") and self.band_map.winfo_exists():
                    _spots = [(self.rig.freq_hz + info["offset_hz"], c) for c, info in list(self.decoder.heard.items())[-16:]]
                    self.band_map.update_state(self.rig.freq_hz, spots=_spots)
        except queue.Empty:
            pass
        self.root.after(75, self._ui_tick)


if __name__ == "__main__":
    root = tk.Tk()
    ShackConsoleGUI(root)
    root.mainloop()
