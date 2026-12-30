# Copyright (C) 2026 Travis Rodriguez
# SPDX-License-Identifier: GPL-3.0-or-later
from common.profiles import is_ml_supported
import traceback
from modes.dv_digital_mode import make_dmr_signal, make_p25_signal, make_m17_signal
from shack.hw_accel import (
    get_runtime_hw_config, set_runtime_hw_config, configure_math_env_defaults,
    get_last_active_ep, short_ep_name, shutdown_worker_pool,
)
import base64
import mimetypes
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
from shack.chat_modems import encode_ifk_text, encode_mfsk_text, encode_olivia_text, encode_mt63_text
from shack.freedv_codec2 import FreeDVCodec2, find_libcodec2
from shack.jt_autoseq import JTAutoSeq
from shack.weak_sig import (encode_ft8_message, encode_js8_message, encode_ft4_message, encode_wspr_message, encode_jt65_message, encode_q65_message, encode_msk144_message, parse_q65_submode)
from modes.wspr_msk_mode import make_wspr_signal, make_msk144_signal
from shack.band_map import BandMapWidget, get_calling_freq, recommended_rig_mode
from shack.band_rules import is_variant_allowed, filter_allowed_variants
from shack.wwv_sync import WWVDecoder, TIME_STATION_FREQS, estimate_prop_delay_ms, synthesize_wwv_minute, set_linux_system_clock
from shack.dsp_filters import PassbandNotchFilter
from shack.dx_cluster import DXClusterClient
from shack.ml_studio import MLStudioWindow
from shack.gpsd_client import GPSDPoller
from shack.analog_dsp import AnalogDSPChain, get_analog_bandpass
from shack.stt_logger import SSBTranscriptLogger
from shack.contest_ops import (
    format_cw_serial, format_cw_rst, lookup_rsid_code, make_rsid_preamble,
    ReplayRingBuffer, QSOStatsTracker, classify_ft_message, CONTEST_IDS,
    export_cabrillo, APRS_SYMBOLS, WINLINK_TEMPLATES, WEFAX_NOAA_CHANNELS,
    METEOR_SHOWERS, WSPR_TX_POWERS_DBM,
)
from shack.xara_vara_client import XaraVaraClient
from shack.winlink_nodes import fetch_winlink_nodes
from shack.winlink_b2f import WinlinkB2FSession
from shack.settings_dialog import SettingsDialog, QuickLocationDialog
from shack.decoders import encode_wefax_rgb_image
from modes.jt_q65_freedv_mode import FREEDV_CODECS, make_jt65_signal, make_q65_signal, make_freedv_signal
from shack.aprs_map import APRSMapWidget, parse_aprs_position
from shack.sample_recorder import AutoSampleRecorder
from shack.adif_log import ADIFLogger, map_adif_mode
from shack.jtty import encode_jtty_text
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
    sanitize_aprs_payload,
    APRS_LIMITS,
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

    MODE_GROUPS = {
        "SSB Voice (HF Denoiser)": "Voice",
        "FreeDV": "Voice",
        "DMR": "DV",
        "P25": "DV",
        "M17": "DV",
        "FT8 / FT4 / FT2": "Weak-Sig",
        "JS8Call": "Keyboard",
        "WSPR": "Weak-Sig",
        "JT65": "Weak-Sig",
        "Q65": "Weak-Sig",
        "MSK144": "Weak-Sig",
        "CW (Morse OOK)": "Keyboard",
        "RTTY (45.45 baud 170Hz)": "Keyboard",
        "PSK31 (HF Denoiser)": "Keyboard",
        "Olivia (MFSK Denoiser)": "Keyboard",
        "MT63 (HF Denoiser)": "Keyboard",
        "IFK (DominoEX / THOR)": "Keyboard",
        "MFSK16 (HF Denoiser)": "Keyboard",
        "Hellschreiber": "Keyboard",
        "SSTV (Multi-Mode HF)": "Image/Fax",
        "WEFAX (120 LPM HF)": "Image/Fax",
        "Winlink (HF Denoiser)": "Packet/Mail",
    }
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
            elif _pname == "FT8 / JS8Call":
                self.display_modes.append("FT8 / FT4 / FT2")
            elif _pname == "FT4 / FT2":
                continue
            else:
                self.display_modes.append(_pname)

        self.rig = RigController()
        self.rotor = RotorController()
        self.logger = ADIFLogger("shack_log.adi")
        self.detector = AutoModeDetector("mode_classifier_v1.onnx", streak_needed=3)

        # Primary Tk state vars (profile_var holds display category; backend resolves via _backend_profile())
        self._sort_display_modes()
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
        self.wspr_enable_tx_var = tk.BooleanVar(value=False)
        self.dmr_radio_id_var = tk.StringVar(value='3112000')
        self.dmr_calltype_var = tk.StringVar(value='Group')
        self.p25_sysid_var = tk.StringVar(value='BEE00')
        self.m17_src_var = tk.StringVar(value='N0CALL')

        self.jq_enable_tx_var = tk.BooleanVar(value=False)
        self.jq_tx_even_var = tk.BooleanVar(value=True)
        self.jq_tx_msg_var = tk.StringVar(value='CQ N0CALL FN31')
        self.msk_enable_tx_var = tk.BooleanVar(value=False)
        self.msk_tx_msg_var = tk.StringVar(value='CQ N0CALL FN31')
        self._ws_last_tx_slot: dict[str, int] = {}
        self._ws_armed_tx: dict | None = None
        self._js8_tx_queue: list[str] = []
        self.jt_seq = JTAutoSeq()
        self.ft_enable_tx_var = tk.BooleanVar(value=False)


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
        self.stop_tx_eot_var = tk.BooleanVar(value=True)
        self.enabled_bands = [b[0] for b in BAND_PLAN]
        self.custom_band_allocs: dict[str, tuple[int, int, int]] = {}
        self.gpsd_enabled_var = tk.BooleanVar(value=False)
        self.gpsd_host_var = tk.StringVar(value="127.0.0.1")
        self.gpsd_port_var = tk.StringVar(value="2947")
        self.gpsd = GPSDPoller(on_fix=self._on_gpsd_fix, on_status=lambda m: self.root.after(0, lambda: self.status_var.set(m)))

        # FT8 / FT4 / FT2 contest & auto-QSO state
        self.ft_op_mode_var = tk.StringVar(value="Normal")
        self.ft_auto_mode_var = tk.StringVar(value="Manual")
        self.fd_class_var = tk.StringVar(value="1D")
        self.fd_sect_var = tk.StringVar(value="NFL")
        self.ft_qso_stage = "IDLE"
        self.ft_qso_call = ""
        self.ft_auto_tx_count = 0

        # JS8Call dedicated state
        self.js8_info_var = tk.StringVar(value="ML Radio Shack Console")
        self.js8_status_var = tk.StringVar(value="QRV")
        self.js8_autoreply_var = tk.BooleanVar(value=True)
        self.js8_relay_var = tk.BooleanVar(value=False)
        self.js8_hb_interval_var = tk.IntVar(value=15)
        self.js8_inbox: list[dict] = []

        # SSB voice keyer notes, hotkeys & repeat timer
        self.dvk_notes: dict[str, str] = {}
        self.dvk_rec_sec_var = tk.IntVar(value=5)
        self.dvk_timer_slot_var = tk.StringVar(value="F1: CQ")
        self.dvk_timer_sec_var = tk.IntVar(value=30)
        self.dvk_timer_active = False
        self.dvk_next_fire_ts = 0.0
        self.dvk_timer_lbl_var = tk.StringVar(value="Timer: OFF")

        # Winlink full email + attachments + XARA/VARA TCP + online RMS node list
        self.wl_cc_var = tk.StringVar(value="")
        self.wl_api_url_var = tk.StringVar(value="https://api.winlink.org/gateway/status.json")
        self.wl_api_key_var = tk.StringVar(value="")
        self.wl_node_filter_var = tk.StringVar(value="All")
        self.wl_attachments: list[dict] = []
        self.wl_inbox: list[dict] = []
        self.wl_sent: list[dict] = []
        self.wl_nodes: list[dict] = []
        self.xara_host_var = tk.StringVar(value="127.0.0.1")
        self.xara_port_var = tk.StringVar(value="8300")
        self.xara_client = XaraVaraClient(on_status=self._on_xara_status, on_data=self._on_xara_data)

        # WEFAX TX gallery state
        self.wefax_img_path: str | None = None
        self.wefax_top_var = tk.StringVar(value="WEFAX DE <MYCALL>")
        self.wefax_bot_var = tk.StringVar(value="<GRID>  •  <UTC>Z")

        # Analog DSP tier, Last-10s Replay, STT Voice Logger & Contest Ops
        self.analog_dsp = AnalogDSPChain(sr=12000)
        self.analog_nr_var = tk.BooleanVar(value=True)
        self.analog_nb_var = tk.BooleanVar(value=True)
        self.analog_agc_var = tk.BooleanVar(value=True)
        self.replay_buf = ReplayRingBuffer(max_sec=12.0, sr=12000)
        self.stats_tracker = QSOStatsTracker()
        self.stt_on_var = tk.BooleanVar(value=False)
        self.stt_backend_var = tk.StringVar(value="auto")
        self.stt_model_var = tk.StringVar(value="tiny.en")
        self.stt_search_var = tk.StringVar(value="")
        self.stt_status_var = tk.StringVar(value="STT idle — enable inside Voice tab.")
        self.stt_logger = SSBTranscriptLogger(
            on_entry=lambda e: self.root.after(0, lambda en=e: self._on_stt_entry(en)),
            on_status=lambda m: self.root.after(0, lambda msg=m: self.stt_status_var.set(msg)),
        )

        # Cross-mode contesting vars
        self.contest_id_var = tk.StringVar(value="ARRL-FD")
        self.contest_serial_var = tk.IntVar(value=1)
        self.run_sp_var = tk.StringVar(value="RUN")
        self.stats_lbl_var = tk.StringVar(value="QSOs: 0 | Rate: 0/hr | Grids: 0")

        # Per-mode operating vars
        self.cw_esm_var = tk.BooleanVar(value=True)
        self.cw_cut_var = tk.BooleanVar(value=True)
        self.cw_autocq_sec_var = tk.IntVar(value=0)
        self._cw_next_cq_ts = 0.0
        self.rtty_afc_var = tk.BooleanVar(value=True)
        self.rtty_didle_var = tk.BooleanVar(value=True)
        self.psk_afc_var = tk.BooleanVar(value=True)
        self.hell_slant_var = tk.IntVar(value=0)
        self.hell_invert_var = tk.BooleanVar(value=False)
        self.ft_split_var = tk.BooleanVar(value=False)
        self.ft_tx_hz_var = tk.DoubleVar(value=1500.0)
        self.ft_cq_only_var = tk.BooleanVar(value=False)
        self.ft_wd_max_var = tk.IntVar(value=5)
        self.js8_group_var = tk.StringVar(value="ALL")
        self._js8_next_hb_ts = 0.0
        self.jt_slot_var = tk.StringVar(value="Even/1st")
        self.wspr_pwr_var = tk.StringVar(value="27")
        self.wspr_duty_var = tk.IntVar(value=20)
        self.wspr_hop_var = tk.BooleanVar(value=False)
        self.msk_period_var = tk.StringVar(value="Even 15s")
        self._msk_ping_times: list[float] = []
        self.sstv_slant_ppm_var = tk.DoubleVar(value=0.0)
        self.sstv_autosave_var = tk.BooleanVar(value=True)
        self.sstv_cwid_var = tk.BooleanVar(value=True)
        self.wefax_slant_ppm_var = tk.DoubleVar(value=0.0)
        self.wefax_autosave_var = tk.BooleanVar(value=True)
        self.aprs_sym_var = tk.StringVar(value="House / Home (/-)")
        self.aprs_beacon_min_var = tk.IntVar(value=0)
        self._aprs_next_beacon_ts = 0.0
        self.aprs_filter_var = tk.StringVar(value="All")
        self.aprs_deemph_var = tk.BooleanVar(value=False)
        self.wl_tmpl_var = tk.StringVar(value="Blank Email")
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
            "analog_nr": True,
            "analog_nb": True,
            "analog_agc": True,
            "deemph": False,
            "stt_on": False,
        }
        for var in (self.profile_var, self.tier_var, self.auto_var, self.lock_auto_var, self.multi_var, self.bypass_var, self.wet_var, self.squelch_db_var, self.auto_rec_var, self.auto_pkt_var, self.wwv_active_var, self.bp_en_var, self.notch_en_var, self.notch_hz_var, self.analog_nr_var, self.analog_nb_var, self.analog_agc_var, self.aprs_deemph_var, self.stt_on_var):
            var.trace_add("write", lambda *_: self._sync_rt())

        self.sessions = {}
        self.session_tiers = {}
        self._ola_tail = None
        self.stream = None
        self.audio_q = queue.Queue(maxsize=6)
        self._rx_q: queue.Queue = queue.Queue(maxsize=32)
        self._rx_dsp_thread: threading.Thread | None = None
        configure_math_env_defaults()
        self._ui_evt_q: queue.Queue = queue.Queue(maxsize=64)
        self._audio_stopping = threading.Event()
        self._cb_in_flight = threading.Event()
        self._space_ptt_down = False
        self._space_rel_job = None
        self._updating_band_rules = False
        self._active_variant_fam = "cw"
        self.my_lat: float | None = None
        self.my_lon: float | None = None
        self.wf_w, self.wf_h = 220, 76
        self.wf_rows = np.zeros((self.wf_h, self.wf_w), dtype=np.uint8)
        self.img_row = 0

        self.in_devs, self.out_devs = self._enumerate_audio_devices()
        self.in_dev_var = tk.StringVar(value=self.in_devs[0] if self.in_devs else "Default")
        self.out_dev_var = tk.StringVar(value=self.out_devs[0] if self.out_devs else "Default")

        self.detector.set_tier(self.tier_var.get())
        self.decoder.configure(self._backend_profile(), int(PROFILES[self._backend_profile()].sr), self.variant_var.get())

        self._dvk_live_var = tk.StringVar(value="DVK Ready — click Start Rec or a slot's Rec button.")
        self._space_mode_var = tk.StringVar(value="Hold")
        self._space_last_press_time = None
        self.mode_cat_var = tk.StringVar(value="")
        self.dmr_tg_var = tk.StringVar(value="91")
        self.dmr_cc_var = tk.StringVar(value="1")
        self.dmr_slot_var = tk.StringVar(value="1")
        self.p25_nac_var = tk.StringVar(value="293")
        self.p25_tg_var = tk.StringVar(value="1")
        self.m17_dst_var = tk.StringVar(value="ALL")
        self.m17_can_var = tk.StringVar(value="0")
        self.wl_from_var = tk.StringVar(value="")
        self.dvk_max_sec_var = tk.IntVar(value=0)

        self._build_cat_bar()
        self._build_dsp_bar()
        self._build_main_workspace()
        self._build_status_bar()
        self._bind_hotkeys()
        self.root.after(250, self._weak_sig_utc_tick)


        self._dvk_rec_active = False
        self._dvk_rec_slot = ""
        self._dvk_rec_frames: list[np.ndarray] = []
        self._dvk_rec_sr = 12000
        self._dvk_rec_start_ts = 0.0
        self._dvk_rec_stream = None
        self._dvk_vu_peak = 0.0

        # DMR / P25 / M17 channel parameters
        self._load_config()
        self._sync_callsign_fields()
        self.my_call_var.trace_add("write", lambda *_: self._sync_callsign_fields())
        self._refresh_log_table()
        self._update_contest_stats()
        self._start_cat_poller()
        self.root.after(75, self._ui_tick)

    def _backend_profile(self, display_mode: str | None = None, variant: str | None = None) -> str:
        """Map UI display category + variant to the exact backend PROFILES key."""
        disp = display_mode if display_mode is not None else self.profile_var.get()
        if disp == "FT8 / FT4 / FT2":
            var = (variant if variant is not None else self.variant_var.get()).upper()
            if ("FT4" in var or "FT2" in var) and "FT4 / FT2" in PROFILES:
                return "FT4 / FT2"
            return "FT8 / JS8Call"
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
            self._stop_audio_safe()
            self.root.after(180, lambda: self._start_audio_safe() if (not self._closing and self.stream is None) else None)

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
            self._rt["analog_nr"] = bool(self.analog_nr_var.get())
            self._rt["analog_nb"] = bool(self.analog_nb_var.get())
            self._rt["analog_agc"] = bool(self.analog_agc_var.get())
            self._rt["deemph"] = bool(self.aprs_deemph_var.get())
            self._rt["stt_on"] = bool(self.stt_on_var.get())
            self.stt_logger.configure(self._rt["stt_on"], self.stt_backend_var.get(), self.stt_model_var.get())
        except Exception:
            pass

    def _on_close(self):
        self._closing = True
        self._save_config()
        self.dx_client.disconnect()
        self._dvk_stop_record()
        self.gpsd.stop()
        self.xara_client.disconnect_tnc()
        shutdown_worker_pool(wait=False)
        if self.stream is not None:
            self._stop_audio_safe()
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
        self.qth_btn = ttk.Button(right_box, text="QTH: EL96", command=lambda: QuickLocationDialog(self))
        self.qth_btn.pack(side="left", padx=3)
        ToolTip(self.qth_btn, "Click to update Locator / Lat-Lon / City / Sync from GPSD.")
        set_btn = ttk.Button(right_box, text="Settings (Ctrl+,)", command=lambda: SettingsDialog(self))
        set_btn.pack(side="left", padx=3)
        ml_btn = ttk.Button(right_box, text="ML Studio (Ctrl+U)", style="Accent.TButton", command=self._open_ml_studio)
        ml_btn.pack(side="left", padx=3)
        ToolTip(ml_btn, "Open in-app ML Studio: inspect/quantize/train/benchmark & hot-swap ONNX models.")
        ttk.Button(right_box, text="Manual (F12)", command=self._open_manual).pack(side="left", padx=3)

        # Dedicated Dynamic Band Quick Selector + UTC/NTP Clock Bar
        band_row = ttk.Frame(self.root, style="Card.TFrame", padding=(10, 3))
        band_row.pack(fill="x", padx=8, pady=(0, 4))
        self.band_btn_frame = ttk.Frame(band_row, style="Card.TFrame")
        self.band_btn_frame.pack(side="left")
        self._rebuild_band_bar()
        cb_aq = ttk.Checkbutton(band_row, text="Auto-QSY", variable=self.auto_qsy_var)
        cb_aq.pack(side="left", padx=(10, 4))
        ToolTip(cb_aq, "Automatically tune VFO & sideband to the active mode's calling frequency.")
        self.ntp_lbl = ttk.Label(band_row, textvariable=self.ntp_var, style="Muted.TLabel", font=("Monospace", 9))
        self.ntp_lbl.pack(side="right", padx=(10, 2))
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
        self.tier_cb = tcb = ttk.Combobox(bar, textvariable=self.tier_var, values=["analog", "light", "heavy"], state="readonly", width=7)
        tcb.pack(side="left", padx=(2, 8))
        tcb.bind("<<ComboboxSelected>>", self._on_tier_change)
        ToolTip(tcb, "analog = pure zero-ML classical DSP (NB + mode-matched BPF + spectral sub + AGC).\nlight = fast single-file CPU ONNX.\nheavy = V3 STFT/TCN+BiGRU ONNX.")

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
        tx_step_frame = ttk.Frame(bar, style="Card.TFrame")
        tx_step_frame.pack(side="left", padx=(4, 6))
        ttk.Label(tx_step_frame, text="TX:", style="Muted.TLabel").pack(side="left", padx=(0, 2))
        ttk.Button(tx_step_frame, text="−", width=2, command=lambda: self.tx_drive_var.set(max(5.0, round(self.tx_drive_var.get() - 5.0)))).pack(side="left")
        ttk.Spinbox(tx_step_frame, from_=5, to=100, increment=5, textvariable=self.tx_drive_var, width=4, justify="center").pack(side="left", padx=2)
        ttk.Label(tx_step_frame, text="%", style="Muted.TLabel").pack(side="left", padx=(0, 2))
        ttk.Button(tx_step_frame, text="+", width=2, command=lambda: self.tx_drive_var.set(min(100.0, round(self.tx_drive_var.get() + 5.0)))).pack(side="left")
        eot_cb = ttk.Checkbutton(bar, text="Stop TX EOT", variable=self.stop_tx_eot_var)
        eot_cb.pack(side="left", padx=(2, 6))
        ToolTip(eot_cb, "When checked, automatically stops transmitting and drops PTT when your message ends. Uncheck to hold PTT/idle until Esc or PTT OFF.")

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
        self.wf_canvas.bind("<Shift-Button-1>", self._on_waterfall_split_tx)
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
        cbar = ttk.Frame(self.root, style="Sub.TFrame", padding=(8, 3))
        cbar.pack(fill="x", side="bottom", padx=8, pady=(0, 2))
        ttk.Label(cbar, textvariable=self.stats_lbl_var, background=PALETTE["card"], foreground=PALETTE["amber"], font=("Monospace", 9, "bold")).pack(side="left", padx=(2, 10))
        ttk.Combobox(cbar, textvariable=self.run_sp_var, values=["RUN", "S&P"], state="readonly", width=5).pack(side="left", padx=2)
        ttk.Label(cbar, text="Ser#:", background=PALETTE["card"], foreground=PALETTE["muted"]).pack(side="left", padx=(8, 2))
        ttk.Spinbox(cbar, from_=1, to=9999, textvariable=self.contest_serial_var, width=5).pack(side="left", padx=2)
        ttk.Combobox(cbar, textvariable=self.contest_id_var, values=CONTEST_IDS, state="readonly", width=11).pack(side="left", padx=(8, 2))
        ttk.Button(cbar, text="Export Cabrillo", command=self._export_cabrillo).pack(side="left", padx=3)
        ttk.Button(cbar, text="Replay 10s (Ctrl+R)", style="Accent.TButton", command=self._replay_last_10s).pack(side="right", padx=3)
        ttk.Checkbutton(cbar, text="NB", variable=self.analog_nb_var).pack(side="right", padx=2)
        ttk.Checkbutton(cbar, text="NR", variable=self.analog_nr_var).pack(side="right", padx=2)
        ttk.Checkbutton(cbar, text="AGC", variable=self.analog_agc_var).pack(side="right", padx=2)
        ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(10, 4)).pack(fill="x", side="bottom")

    # --- MODE-AUTHENTIC DYNAMIC PANELS ---

    def _build_variant_header(self, fam: str, extra_builder=None):
        hbar = ttk.Frame(self.dynamic_frame, style="Card.TFrame", padding=(8, 6))
        hbar.pack(fill="x", padx=6, pady=(6, 4))
        self._active_variant_fam = fam
        all_variants = list(MODE_VARIANTS.get(fam, ["Standard"]))
        cur_band = freq_to_band(self.rig.freq_hz)
        allowed = filter_allowed_variants(cur_band, fam, all_variants) if cur_band != "OOB" else all_variants
        variants = allowed if allowed else [f"[DISALLOWED on {cur_band}]"]
        if self.variant_var.get() not in variants:
            self.variant_var.set(variants[0])
        ttk.Label(hbar, text="Mode Variant:", style="Muted.TLabel").pack(side="left")
        vcb = ttk.Combobox(hbar, textvariable=self.variant_var, values=variants, state="readonly", width=30)
        self._active_variant_cb = vcb
        vcb.pack(side="left", padx=(4, 12))
        vcb.bind("<<ComboboxSelected>>", self._on_variant_change)
        if extra_builder:
            extra_builder(hbar)
        return hbar

    def _refresh_tier_options(self, fam: str):
        """Show only decoder tiers (analog / light / heavy) that actually exist for `fam`."""
        _ONNX_FAMILIES = {
            "cw", "hell", "hf300", "ifk", "mfsk16", "olivia",
            "pkt9600", "rtty", "ssb_voice", "sstv", "vhf1200", "wefax",
        }
        opts = ["analog"]
        if fam in _ONNX_FAMILIES:
            opts.extend(["light", "heavy"])
        if hasattr(self, "tier_cb") and self.tier_cb.winfo_exists():
            self.tier_cb["values"] = opts
        if self.tier_var.get() not in opts:
            self.tier_var.set(opts[-1])

    def _rebuild_dynamic_panel(self, mode: str):
        for w in self.dynamic_frame.winfo_children():
            w.destroy()

        backend_mode = self._backend_profile(mode)
        fam = profile_family(backend_mode)
        self._refresh_tier_options(fam)

        # 1. FULL WINLINK EMAIL + ATTACHMENTS + XARA/VARA TNC + ONLINE RMS NODE FINDER
        if fam == "winlink":
            self.dynamic_frame.config(text=f"WINLINK RADIO EMAIL, ATTACHMENTS, XARA/VARA & RMS NODE FINDER  —  {mode}")

            def _wl_opts(hbar):
                ttk.Label(hbar, text="Session:", style="Muted.TLabel").pack(side="left")
                ttk.Combobox(hbar, textvariable=self.wl_session_type, values=["Winlink RMS", "Peer-to-Peer (P2P)", "XARA / VARA TCP"], state="readonly", width=16).pack(side="left", padx=4)
                ttk.Label(hbar, text="Node:", style="Muted.TLabel").pack(side="left")
                ttk.Entry(hbar, textvariable=self.wl_target_var, width=10).pack(side="left", padx=4)
                ttk.Button(hbar, text="Connect", style="Sage.TButton", command=lambda: self._wl_action("CONNECT")).pack(side="left", padx=2)
                ttk.Button(hbar, text="Ping", command=lambda: self._wl_action("PING")).pack(side="left", padx=2)
                ttk.Button(hbar, text="Disc", style="Danger.TButton", command=lambda: self._wl_action("DISC")).pack(side="left", padx=2)
                ttk.Label(hbar, textvariable=self.wl_state_var, style="Card.TLabel", foreground=PALETTE["amber"], font=("Monospace", 9, "bold")).pack(side="right", padx=4)

            self._build_variant_header(fam, _wl_opts)
            wlnb = ttk.Notebook(self.dynamic_frame)
            wlnb.pack(fill="both", expand=True, padx=6, pady=(0, 6))

            # Tab A: Composer + Attachments
            t_comp = ttk.Frame(wlnb, style="Card.TFrame", padding=6)
            wlnb.add(t_comp, text="Compose Email & Attachments")
            hdr = ttk.Frame(t_comp, style="Card.TFrame")
            hdr.pack(fill="x", pady=(0, 4))
            ttk.Label(hdr, text="To:", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
            ttk.Entry(hdr, textvariable=self.wl_to_var).grid(row=0, column=1, sticky="ew", padx=4, pady=1)
            ttk.Label(hdr, text="Cc:", style="Muted.TLabel").grid(row=0, column=2, sticky="w")
            ttk.Entry(hdr, textvariable=self.wl_cc_var, width=22).grid(row=0, column=3, sticky="ew", padx=4, pady=1)
            ttk.Label(hdr, text="Subject:", style="Muted.TLabel").grid(row=1, column=0, sticky="w")
            ttk.Entry(hdr, textvariable=self.wl_subj_var).grid(row=1, column=1, columnspan=3, sticky="ew", padx=4, pady=1)
            hdr.columnconfigure(1, weight=1)
            self.wl_body = scrolledtext.ScrolledText(t_comp, height=7, bg=PALETTE["input"], fg=PALETTE["fg"], insertbackground=PALETTE["amber"], font=("Monospace", 9), relief="flat")
            self.wl_body.pack(fill="both", expand=True, pady=(0, 4))
            self.wl_att_lbl = ttk.Label(t_comp, text="Attachments: none (0 KB)", style="Muted.TLabel")
            self.wl_att_lbl.pack(anchor="w")
            mbar = ttk.Frame(t_comp, style="Card.TFrame")
            mbar.pack(fill="x", pady=(4, 0))
            ttk.Button(mbar, text="Attach File / Image...", command=self._wl_attach_files).pack(side="left", padx=2)
            tcb_wl = ttk.Combobox(mbar, textvariable=self.wl_tmpl_var, values=list(WINLINK_TEMPLATES.keys()), state="readonly", width=20)
            tcb_wl.pack(side="left", padx=4)
            tcb_wl.bind("<<ComboboxSelected>>", self._wl_apply_template)
            ttk.Button(mbar, text="Clear Attachments", command=self._wl_clear_attachments).pack(side="left", padx=2)
            self.wl_q_lbl = ttk.Label(mbar, text=f"Outbox: {len(self.wl_outbox)}", style="Muted.TLabel")
            self.wl_q_lbl.pack(side="left", padx=10)
            ttk.Button(mbar, text="Post to Outbox", command=self._wl_post_outbox).pack(side="right", padx=2)
            ttk.Button(mbar, text="Send Outbox", style="Accent.TButton", command=lambda: self._wl_action("SEND_OUTBOX")).pack(side="right", padx=2)

            # Tab B: Inbox / Received Files & Images
            t_in = ttk.Frame(wlnb, style="Card.TFrame", padding=6)
            wlnb.add(t_in, text="Inbox / Received")
            self.wl_inbox_tree = ttk.Treeview(t_in, columns=("utc", "from", "subj", "atts"), show="headings", height=6)
            for c, txt, w in [("utc", "UTC", 70), ("from", "From", 130), ("subj", "Subject", 250), ("atts", "Attachments", 120)]:
                self.wl_inbox_tree.heading(c, text=txt)
                self.wl_inbox_tree.column(c, width=w, anchor="w" if c in ("subj", "atts") else "center")
            self.wl_inbox_tree.pack(fill="both", expand=True, pady=(0, 4))
            ibtn = ttk.Frame(t_in, style="Card.TFrame")
            ibtn.pack(fill="x")
            ttk.Button(ibtn, text="Save Selected Attachments...", style="Sage.TButton", command=self._wl_save_selected_atts).pack(side="left", padx=2)
            ttk.Button(ibtn, text="Loopback Test Msg + Att", command=self._wl_loopback_inbox).pack(side="left", padx=4)

            # Tab C: Online RMS Node Finder
            t_nodes = ttk.Frame(wlnb, style="Card.TFrame", padding=6)
            wlnb.add(t_nodes, text="RMS Node Finder (Online)")
            nbar = ttk.Frame(t_nodes, style="Card.TFrame")
            nbar.pack(fill="x", pady=(0, 4))
            ttk.Label(nbar, text="Filter:", style="Muted.TLabel").pack(side="left")
            ttk.Combobox(nbar, textvariable=self.wl_node_filter_var, values=["All", "VARA HF", "VARA FM", "ARDOP", "Packet"], state="readonly", width=11).pack(side="left", padx=4)
            ttk.Button(nbar, text="Poll Nodes Online", style="Accent.TButton", command=self._wl_poll_nodes).pack(side="left", padx=4)
            self.wl_node_stat = ttk.Label(nbar, text="Set API key in Settings if api.winlink.org requires auth.", style="Muted.TLabel")
            self.wl_node_stat.pack(side="right")
            self.wl_node_tree = ttk.Treeview(t_nodes, columns=("call", "freq", "modes", "grid", "dist", "az", "hrs"), show="headings", height=9)
            for c, txt, w in [("call", "RMS Call", 90), ("freq", "Dial MHz", 84), ("modes", "Modes", 160), ("grid", "Grid", 58), ("dist", "km", 58), ("az", "Az°", 48), ("hrs", "Hours", 58)]:
                self.wl_node_tree.heading(c, text=txt)
                self.wl_node_tree.column(c, width=w, anchor="w" if c == "modes" else "center")
            self.wl_node_tree.pack(fill="both", expand=True)
            self.wl_node_tree.bind("<Double-1>", self._wl_use_node)

            # Tab D: ARQ / XARA TNC Log
            t_log = ttk.Frame(wlnb, style="Card.TFrame", padding=6)
            wlnb.add(t_log, text="ARQ / XARA TNC Log")
            xbar = ttk.Frame(t_log, style="Card.TFrame")
            xbar.pack(fill="x", pady=(0, 4))
            ttk.Label(xbar, text="XARA/VARA Host:Port:", style="Muted.TLabel").pack(side="left")
            ttk.Entry(xbar, textvariable=self.xara_host_var, width=14).pack(side="left", padx=2)
            ttk.Entry(xbar, textvariable=self.xara_port_var, width=6).pack(side="left", padx=2)
            ttk.Button(xbar, text="Connect XARA/VARA TNC", style="Sage.TButton", command=self._wl_connect_xara).pack(side="left", padx=4)
            ttk.Button(xbar, text="Disconnect TNC", command=lambda: self.xara_client.disconnect_tnc()).pack(side="left", padx=2)
            self.rx_log = scrolledtext.ScrolledText(t_log, height=9, bg=PALETTE["input"], fg=PALETTE["sage"], font=("Monospace", 9), relief="flat")
            self.rx_log.pack(fill="both", expand=True)
            self.rx_log.insert(tk.END, "Winlink ready (supports XARA/VARA TCP 8300/8301, MIME attachments & online RMS polling).\n")
            self._wl_refresh_inbox()
            return

        # 2. PACKET / APRS STRUCTURED CONSOLE (Unified 1200 / 300 / 9600)
        if fam in ("vhf1200", "hf300", "pkt9600"):
            self.dynamic_frame.config(text=f"AX.25 PACKET & APRS CONSOLE  —  {backend_mode} ({PROFILES[backend_mode].sr} Hz)")

            def _pkt_opts(hbar):
                cb_ap = ttk.Checkbutton(hbar, text="Auto Submode", variable=self.auto_pkt_var)
                cb_ap.pack(side="left", padx=(0, 8))
                ToolTip(cb_ap, "Automatically switch between VHF/UHF 1200, HF 300, and UHF 9600 based on incoming packet spectrum.")
                ttk.Label(hbar, text="Type:", style="Muted.TLabel").pack(side="left")
                ttk.Combobox(hbar, textvariable=self.pkt_type_var, values=["Status", "Message", "Position", "Raw"], state="readonly", width=8).pack(side="left", padx=3)
                ttk.Combobox(hbar, textvariable=self.aprs_sym_var, values=list(APRS_SYMBOLS.keys()), state="readonly", width=16).pack(side="left", padx=2)
                ttk.Label(hbar, text="Bcn min:", style="Muted.TLabel").pack(side="left", padx=(3, 1))
                ttk.Spinbox(hbar, from_=0, to=60, textvariable=self.aprs_beacon_min_var, width=3).pack(side="left", padx=1)
                ttk.Checkbutton(hbar, text="De-emph", variable=self.aprs_deemph_var).pack(side="left", padx=3)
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

            self.aprs_map = APRSMapWidget(pkt_split, qth_grid=self.my_grid_var.get(), qth_latlon=(self.my_lat, self.my_lon) if (self.my_lat is not None and self.my_lon is not None) else None)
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
            self.aprs_cnt_lbl = ttk.Label(tx, text="0/62", style="Muted.TLabel", width=7)
            self.aprs_cnt_lbl.pack(side="left", padx=(0, 4))
            def _upd_aprs_cnt(_e=None):
                if not hasattr(self, "aprs_cnt_lbl") or not self.aprs_cnt_lbl.winfo_exists():
                    return
                _t = self.pkt_type_var.get()
                _mx = APRS_LIMITS.get(_t, 256)
                _ln = len(self.tx_entry.get().strip())
                self.aprs_cnt_lbl.config(text=f"{_ln}/{_mx}", foreground=(PALETTE.get("danger", "#ff5555") if _ln > _mx else PALETTE.get("muted", "#aaaaaa")))
            self.tx_entry.bind("<KeyRelease>", _upd_aprs_cnt)
            self.pkt_type_var.trace_add("write", lambda *_: _upd_aprs_cnt())
            _upd_aprs_cnt()
            ttk.Button(tx, text="TX AX.25 Frame", style="Accent.TButton", command=self._tx_packet_frame).pack(side="left")
            return

        # 3A. QSSTV-STYLE FULL SSTV STUDIO (RX Auto-VIS + Custom Image Folder + QSO Templates)
        if fam == "sstv":
            self.dynamic_frame.config(text=f"QSSTV-STYLE SSTV STUDIO (RX Auto-VIS + Custom Image & Template TX)  —  {mode}")

            def _sstv_opts(hbar):
                self.sync_lbl = ttk.Label(hbar, text="AUTO VIS: SCANNING", style="Card.TLabel", foreground=PALETTE["amber"], font=("Monospace", 9, "bold"))
                self.sync_lbl.pack(side="left", padx=8)
                ttk.Button(hbar, text="Save RX PNG", style="Sage.TButton", command=self._save_rx_image).pack(side="right", padx=3)
                ttk.Checkbutton(hbar, text="Auto-Save", variable=self.sstv_autosave_var).pack(side="right", padx=2)
                ttk.Checkbutton(hbar, text="CW ID", variable=self.sstv_cwid_var).pack(side="right", padx=2)
                ttk.Button(hbar, text="→", width=2, command=lambda: self._sstv_nudge(8)).pack(side="right", padx=1)
                ttk.Button(hbar, text="←", width=2, command=lambda: self._sstv_nudge(-8)).pack(side="right", padx=1)
                ttk.Label(hbar, text="Slant:", style="Muted.TLabel").pack(side="right", padx=(6, 1))
                ttk.Spinbox(hbar, from_=-500, to=500, increment=10, textvariable=self.sstv_slant_ppm_var, width=5, command=self._apply_sstv_slant).pack(side="right", padx=1)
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

        # 3B. WEFAX STUDIO (AUTO-SCALED RX + SSTV-STYLE TX IMAGE GALLERY & TEMPLATES)
        if fam == "wefax":
            self.dynamic_frame.config(text=f"WEFAX STUDIO (Auto-Scaled RX + Custom Chart TX)  —  {mode}")

            def _wx_opts(hbar):
                self.sync_lbl = ttk.Label(hbar, text="SYNC: SCANNING", style="Card.TLabel", foreground=PALETTE["muted"], font=("Monospace", 9, "bold"))
                self.sync_lbl.pack(side="left", padx=8)
                ttk.Button(hbar, text="Save RX PNG", style="Sage.TButton", command=self._save_rx_image).pack(side="right", padx=3)
                ttk.Button(hbar, text="Clear RX", command=self._clear_rx).pack(side="right", padx=3)
                ttk.Button(hbar, text="TX Chart Image", style="Accent.TButton", command=self._tx_wefax_image).pack(side="right", padx=3)
                ttk.Button(hbar, text="NOAA", command=self._open_noaa_presets).pack(side="right", padx=2)
                ttk.Checkbutton(hbar, text="Auto-Save", variable=self.wefax_autosave_var).pack(side="right", padx=2)
                ttk.Button(hbar, text="→", width=2, command=lambda: self._wefax_nudge(8)).pack(side="right", padx=1)
                ttk.Button(hbar, text="←", width=2, command=lambda: self._wefax_nudge(-8)).pack(side="right", padx=1)

            self._build_variant_header(fam, _wx_opts)
            wx_nb = ttk.Notebook(self.dynamic_frame)
            wx_nb.pack(fill="both", expand=True, padx=6, pady=(0, 6))

            rx_t = ttk.Frame(wx_nb, style="Card.TFrame", padding=4)
            wx_nb.add(rx_t, text="RX Weather Chart (Auto-Scaled)")
            self.img_canvas = tk.Canvas(rx_t, width=600, height=320, bg=PALETTE["input"], highlightthickness=1, highlightbackground=PALETTE["border"])
            self.img_canvas.pack(fill="both", expand=True)
            self._wefax_rx_buf = np.zeros((192, 256, 3), dtype=np.uint8)
            self._wefax_rx_size = (256, 192)
            self.img_photo = tk.PhotoImage(width=256, height=192)
            self.img_item = self.img_canvas.create_image(300, 160, anchor="center", image=self.img_photo)
            self.img_canvas.bind("<Configure>", lambda _e: self._blit_wefax_rx())
            self.img_row = 0

            tx_t = ttk.Frame(wx_nb, style="Card.TFrame", padding=6)
            wx_nb.add(tx_t, text="TX Image Gallery & Overlays")
            lcol = ttk.Frame(tx_t, style="Card.TFrame")
            lcol.pack(side="left", fill="y", padx=(0, 8))
            tb = ttk.Frame(lcol, style="Card.TFrame")
            tb.pack(fill="x", pady=(0, 4))
            ttk.Button(tb, text="Import Image(s)...", style="Accent.TButton", command=self._import_sstv_images).pack(side="left", padx=2)
            ttk.Button(tb, text="Refresh", command=self._refresh_wefax_gallery).pack(side="left", padx=2)
            self.wefax_list = tk.Listbox(lcol, width=26, height=12, bg=PALETTE["input"], fg=PALETTE["fg"], selectbackground="#2b6cb0", relief="flat")
            self.wefax_list.pack(fill="both", expand=True)
            self.wefax_list.bind("<<ListboxSelect>>", lambda _e: self._render_wefax_preview())
            mcol = ttk.Frame(tx_t, style="Card.TFrame")
            mcol.pack(side="left", fill="both", expand=True, padx=(0, 8))
            self.wefax_tx_canvas = tk.Canvas(mcol, width=320, height=240, bg=PALETTE["input"], highlightthickness=1, highlightbackground=PALETTE["border"])
            self.wefax_tx_canvas.pack(fill="both", expand=True)
            self.wefax_tx_photo = tk.PhotoImage(width=320, height=240)
            self.wefax_tx_canvas.create_image(4, 4, anchor="nw", image=self.wefax_tx_photo)
            rcol = ttk.Frame(tx_t, style="Card.TFrame")
            rcol.pack(side="right", fill="y")
            ttk.Label(rcol, text="Header Text:", style="Muted.TLabel").pack(anchor="w")
            ttk.Entry(rcol, textvariable=self.wefax_top_var, width=24).pack(fill="x", pady=(2, 6))
            ttk.Label(rcol, text="Footer Text:", style="Muted.TLabel").pack(anchor="w")
            ttk.Entry(rcol, textvariable=self.wefax_bot_var, width=24).pack(fill="x", pady=(2, 8))
            ttk.Button(rcol, text="Preview", command=self._render_wefax_preview).pack(fill="x", pady=2)
            ttk.Button(rcol, text="TX WEFAX Image", style="Accent.TButton", command=self._tx_wefax_image).pack(fill="x", pady=6)
            self._refresh_wefax_gallery()
            return

        # 3C. FT8 / FT4 / FT2 UNIFIED WORKFLOW (SEMI/FULL-AUTO QSO + POTA / FD / WFD)
        if fam in ("ft8_js8", "ft4_ft2") and self.profile_var.get() != "JS8Call":
            self.dynamic_frame.config(text=f"FT8 / FT4 / FT2 QSO CONSOLE (Semi/Full-Auto • POTA • Field Day • WFD)")

            def _ft_opts(hbar):
                ttk.Label(hbar, text="Op Mode:", style="Muted.TLabel").pack(side="left")
                ttk.Combobox(hbar, textvariable=self.ft_op_mode_var, values=["Normal", "POTA", "ARRL Field Day", "Winter Field Day*"], state="readonly", width=16).pack(side="left", padx=4)
                ttk.Label(hbar, text="Auto:", style="Muted.TLabel").pack(side="left")
                ttk.Combobox(hbar, textvariable=self.ft_auto_mode_var, values=["Manual", "Semi-Auto", "Full-Auto"], state="readonly", width=10).pack(side="left", padx=4)
                ttk.Checkbutton(hbar, text="Enable Auto-TX", variable=self.ft_enable_tx_var).pack(side="left", padx=3)
                ttk.Checkbutton(hbar, text="TX Even", variable=self.ft_tx_even_var).pack(side="left", padx=3)
                ttk.Checkbutton(hbar, text="Split TX", variable=self.ft_split_var).pack(side="left", padx=3)
                ttk.Checkbutton(hbar, text="CQ Only", variable=self.ft_cq_only_var).pack(side="left", padx=3)
                ttk.Label(hbar, textvariable=self.ft_cycle_var, style="Card.TLabel", foreground=PALETTE["amber"], font=("Monospace", 9, "bold")).pack(side="right", padx=6)

            self._build_variant_header("ft_group", _ft_opts)
            self.ft_prog = ttk.Progressbar(self.dynamic_frame, maximum=100.0, mode="determinate")
            self.ft_prog.pack(fill="x", padx=6, pady=(0, 3))
            self._build_tx_freq_bar(self.dynamic_frame)
            ttk.Label(self.dynamic_frame, text="*Note: Winter Field Day 2026 rules exclude WSJT modes from contest credit; exchange template provided for testing/special ops.", style="Muted.TLabel").pack(anchor="w", padx=8, pady=(0, 2))

            ft_split = ttk.PanedWindow(self.dynamic_frame, orient="horizontal")
            ft_split.pack(fill="both", expand=True, padx=6, pady=(0, 4))
            lf_ba = ttk.LabelFrame(ft_split, text="BAND ACTIVITY (DOUBLE-CLICK TO WORK / START AUTO-QSO)")
            self.ft_band_tree = ttk.Treeview(lf_ba, columns=("utc", "snr", "dt", "hz", "msg"), show="headings", height=10)
            for c, txt, w in [("utc", "UTC", 56), ("snr", "dB", 38), ("dt", "DT", 40), ("hz", "Hz", 46), ("msg", "Message", 250)]:
                self.ft_band_tree.heading(c, text=txt)
                self.ft_band_tree.column(c, width=w, anchor="w" if c == "msg" else "center")
            self.ft_band_tree.pack(fill="both", expand=True, padx=3, pady=3)
            self.ft_band_tree.bind("<Double-1>", self._on_ft_decode_click)
            ft_split.add(lf_ba, weight=1)

            lf_rx = ttk.LabelFrame(ft_split, text="RX / ACTIVE QSO SEQUENCE & AUTO-LOG")
            self.rx_log = scrolledtext.ScrolledText(lf_rx, height=10, bg=PALETTE["input"], fg=PALETTE["fg"], font=("Monospace", 9), relief="flat")
            self.rx_log.pack(fill="both", expand=True, padx=3, pady=3)
            ft_split.add(lf_rx, weight=1)

            tx = ttk.Frame(self.dynamic_frame, style="Card.TFrame", padding=(4, 2))
            tx.pack(fill="x", padx=6, pady=(0, 6))
            ttk.Entry(tx, textvariable=self.ft_tx_msg_var).pack(side="left", fill="x", expand=True, padx=(0, 4))
            for lbl, stage in [("[F1] CQ", "CQ"), ("[F2] Reply", "REPLY"), ("[F3] Rpt", "RPT"), ("[F4] R-Rpt", "RRPT"), ("[F5] RR73", "RR73"), ("[F6] 73", "73")]:
                ttk.Button(tx, text=lbl, width=5, command=lambda st=stage: self._ft_stage_action(st)).pack(side="left", padx=1)
            ttk.Button(tx, text="Log QSO", style="Sage.TButton", command=self._ft_autolog_qso).pack(side="left", padx=2)
            ttk.Button(tx, text="Arm Next Slot", style="Accent.TButton", command=lambda: self._tx_text(self.ft_tx_msg_var.get())).pack(side="left", padx=2)
            ttk.Button(tx, text="Halt TX", style="Danger.TButton", command=self._halt_ws_tx).pack(side="left", padx=2)
            return

        # 3C2. DEDICATED JS8CALL KEYBOARD-TO-KEYBOARD WORKSPACE
        if fam == "js8" or self.profile_var.get() == "JS8Call":
            self.dynamic_frame.config(text="JS8CALL KEYBOARD-TO-KEYBOARD CONSOLE (Directed Commands • Heartbeat • Relay • Inbox)")

            def _js8_opts(hbar):
                ttk.Checkbutton(hbar, text="Auto-Reply", variable=self.js8_autoreply_var).pack(side="left", padx=4)
                ttk.Checkbutton(hbar, text="Auto-Relay", variable=self.js8_relay_var).pack(side="left", padx=4)
                ttk.Label(hbar, text="HB min:", style="Muted.TLabel").pack(side="left", padx=(6, 2))
                ttk.Spinbox(hbar, from_=5, to=60, textvariable=self.js8_hb_interval_var, width=4).pack(side="left")
                ttk.Label(hbar, text="Group:", style="Muted.TLabel").pack(side="left", padx=(6, 1))
                ttk.Combobox(hbar, textvariable=self.js8_group_var, values=["ALL", "@ALLCALL", "@EMCOMM", "@WX", "@POTA"], state="readonly", width=9).pack(side="left", padx=2)
                ttk.Label(hbar, textvariable=self.ft_cycle_var, style="Card.TLabel", foreground=PALETTE["amber"], font=("Monospace", 9, "bold")).pack(side="right", padx=6)

            self._build_variant_header("js8", _js8_opts)
            self.ft_prog = ttk.Progressbar(self.dynamic_frame, maximum=100.0, mode="determinate")
            self.ft_prog.pack(fill="x", padx=6, pady=(0, 4))

            self._build_tx_freq_bar(self.dynamic_frame)
            js_split = ttk.PanedWindow(self.dynamic_frame, orient="horizontal")
            js_split.pack(fill="both", expand=True, padx=6, pady=(0, 4))
            lf_ba = ttk.LabelFrame(js_split, text="BAND ACTIVITY / HEARD")
            self.ft_band_tree = ttk.Treeview(lf_ba, columns=("utc", "snr", "dt", "hz", "msg"), show="headings", height=9)
            for c, txt, w in [("utc", "UTC", 54), ("snr", "dB", 38), ("dt", "DT", 38), ("hz", "Hz", 44), ("msg", "Message", 230)]:
                self.ft_band_tree.heading(c, text=txt)
                self.ft_band_tree.column(c, width=w, anchor="w" if c == "msg" else "center")
            self.ft_band_tree.pack(fill="both", expand=True, padx=3, pady=3)
            js_split.add(lf_ba, weight=1)

            lf_rx = ttk.LabelFrame(js_split, text="DIRECTED QSO / CHAT TRANSCRIPT")
            self.rx_log = scrolledtext.ScrolledText(lf_rx, height=9, bg=PALETTE["input"], fg=PALETTE["fg"], font=("Monospace", 9), relief="flat")
            self.rx_log.pack(fill="both", expand=True, padx=3, pady=3)
            js_split.add(lf_rx, weight=1)

            # Directed command bar
            dbar = ttk.Frame(self.dynamic_frame, style="Card.TFrame")
            dbar.pack(fill="x", padx=6, pady=(0, 2))
            for cmd_lbl, tmpl in [
                ("@HB", "<MYCALL>: @HB HEARTBEAT <GRID>"),
                ("@ALLCALL", "@ALLCALL "),
                ("SNR?", "<CALL> SNR?"),
                ("GRID?", "<CALL> GRID?"),
                ("INFO?", "<CALL> INFO?"),
                ("STATUS?", "<CALL> STATUS?"),
                ("HEARING?", "<CALL> HEARING?"),
                ("MSG TO:", "<CALL> MSG TO:N0CALL "),
                ("RELAY>", "<CALL> > "),
                ("EMAIL", "@APRSIS EMAIL-2 "),
                ("APRS", "@APRSIS GRID <GRID>"),
            ]:
                ttk.Button(dbar, text=cmd_lbl, command=lambda t=tmpl: self._js8_insert(t)).pack(side="left", expand=True, fill="x", padx=1)

            tx = ttk.Frame(self.dynamic_frame, style="Card.TFrame", padding=(4, 2))
            tx.pack(fill="x", padx=6, pady=(0, 6))
            self.tx_entry = ttk.Entry(tx)
            self.tx_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
            self.tx_entry.bind("<Return>", lambda _e: self._tx_text(self.tx_entry.get()))
            ttk.Button(tx, text="Send JS8", style="Accent.TButton", command=lambda: self._tx_text(self.tx_entry.get())).pack(side="left")
            return

        # 3D. HELLSCHREIBER (AUTO-SCALED FULL-WIDTH SCROLLING PAPER-TAPE CONSOLE)
        if fam == "hell":
            self.dynamic_frame.config(text=f"HELLSCHREIBER VISUAL PAPER-TAPE CONSOLE (Auto-Scaled)  —  {mode}")

            def _hell_opts(hbar):
                ttk.Button(hbar, text="Clear Tape", command=self._clear_hell_tape).pack(side="right", padx=3)
                ttk.Button(hbar, text="Save Tape PNG", style="Sage.TButton", command=self._save_hell_tape).pack(side="right", padx=3)
                ttk.Checkbutton(hbar, text="Invert", variable=self.hell_invert_var, command=self._blit_hell_tape).pack(side="right", padx=4)
                ttk.Label(hbar, text="Slant:", style="Muted.TLabel").pack(side="right", padx=(6, 1))
                ttk.Spinbox(hbar, from_=-15, to=15, textvariable=self.hell_slant_var, width=4, command=self._blit_hell_tape).pack(side="right", padx=2)

            self._build_variant_header(fam, _hell_opts)
            self.hell_canvas = tk.Canvas(self.dynamic_frame, width=720, height=240, bg="#0b0e13", highlightthickness=1, highlightbackground=PALETTE["border"])
            self.hell_canvas.pack(fill="both", expand=True, padx=6, pady=(0, 6))
            self._hell_disp_size = (self.hell_w, 180)
            self.hell_photo = tk.PhotoImage(width=self.hell_w, height=180)
            self.hell_item = self.hell_canvas.create_image(360, 120, anchor="center", image=self.hell_photo)
            self.hell_canvas.bind("<Configure>", lambda _e: self._blit_hell_tape())

            tx = ttk.Frame(self.dynamic_frame, style="Card.TFrame")
            tx.pack(fill="x", padx=6, pady=(0, 6))
            self.tx_entry = ttk.Entry(tx)
            self.tx_entry.insert(0, "CQ CQ FELD HELL DE N0CALL FN31 K")
            self.tx_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
            self.tx_entry.bind("<Return>", lambda _e: self._tx_text(self.tx_entry.get()))
            ttk.Button(tx, text="TX Hellschreiber", style="Accent.TButton", command=lambda: self._tx_text(self.tx_entry.get())).pack(side="left")
            return

        # 3E. WSPR WEAK-SIGNAL PROPAGATION BEACON CONSOLE
        if fam == "wspr":
            self.dynamic_frame.config(text=f"WSPR PROPAGATION BEACON & SPOTTER (110.6s / 2-Min UTC Cycle)  —  {mode}")

            def _wspr_opts(hbar):
                ttk.Checkbutton(hbar, text="Enable Auto-TX (UTC)", variable=self.wspr_enable_tx_var).pack(side="left", padx=3)
                ttk.Button(hbar, text="TX 2-Min Now", style="Accent.TButton", command=lambda: self._tx_text("")).pack(side="left", padx=3)
                ttk.Label(hbar, text="Pwr dBm:", style="Muted.TLabel").pack(side="left", padx=(4, 1))
                ttk.Combobox(hbar, textvariable=self.wspr_pwr_var, values=WSPR_TX_POWERS_DBM, state="readonly", width=4).pack(side="left", padx=2)
                ttk.Label(hbar, text="TX%:", style="Muted.TLabel").pack(side="left", padx=(4, 1))
                ttk.Spinbox(hbar, from_=0, to=100, increment=10, textvariable=self.wspr_duty_var, width=4).pack(side="left", padx=1)
                ttk.Checkbutton(hbar, text="Band Hop", variable=self.wspr_hop_var).pack(side="left", padx=4)
                ttk.Button(hbar, text="Export ALL_WSPR.TXT", command=self._export_wspr_txt).pack(side="left", padx=3)
                ttk.Label(hbar, textvariable=self.wspr_cycle_var, style="Card.TLabel", foreground=PALETTE["amber"], font=("Monospace", 9, "bold")).pack(side="right", padx=6)

            self._build_variant_header(fam, _wspr_opts)
            self.wspr_prog = ttk.Progressbar(self.dynamic_frame, maximum=100.0, mode="determinate")
            self.wspr_prog.pack(fill="x", padx=6, pady=(0, 3))
            _me = (self.my_call_var.get() or "N0CALL").strip().upper()
            _gr = (self.my_grid_var.get() or "FN31").strip().upper()[:4]
            ttk.Label(
                self.dynamic_frame,
                text=f"Beacon payload: {_me} {_gr} {self.wspr_pwr_var.get()} dBm  •  Audio: 1400–1600 Hz (110.6 s frame, starts :00/:02/:04 UTC)",
                style="Muted.TLabel",
            ).pack(anchor="w", padx=8, pady=(0, 3))

            self.wspr_tree = ttk.Treeview(self.dynamic_frame, columns=("utc", "snr", "hz", "msg"), show="headings", height=12)
            for c, txt, w in [("utc", "UTC", 64), ("snr", "SNR dB", 68), ("hz", "Audio Hz", 78), ("msg", "WSPR Spot / Beacon", 420)]:
                self.wspr_tree.heading(c, text=txt)
                self.wspr_tree.column(c, width=w, anchor="w" if c == "msg" else "center")
            self.wspr_tree.pack(fill="both", expand=True, padx=6, pady=(0, 6))
            return

        # 3F. MSK144 METEOR-SCATTER PING CONSOLE
        if fam == "msk144":
            self.dynamic_frame.config(text=f"MSK144 METEOR-SCATTER CONSOLE (2000-Baud • 14.2s / 15s UTC Cycle)  —  {mode}")
            if not self.msk_tx_msg_var.get().strip() or "N0CALL" in self.msk_tx_msg_var.get().upper():
                self.msk_tx_msg_var.set(self._ft_build_exchange("CQ"))

            def _msk_opts(hbar):
                ttk.Checkbutton(hbar, text="Enable Auto-TX", variable=self.msk_enable_tx_var).pack(side="left", padx=3)
                ttk.Combobox(hbar, textvariable=self.msk_period_var, values=["Even 15s", "Odd 15s"], state="readonly", width=9).pack(side="left", padx=3)
                ttk.Button(hbar, text="TX 15s Now", style="Accent.TButton", command=lambda: self._tx_text(self.msk_tx_msg_var.get())).pack(side="left", padx=3)
                ttk.Button(hbar, text="Meteor Showers", command=self._show_meteor_showers).pack(side="left", padx=3)
                ttk.Button(hbar, text="Clear Pings", command=self._clear_rx).pack(side="right", padx=3)

            self._build_variant_header(fam, _msk_opts)
            mbar = ttk.Frame(self.dynamic_frame, style="Sub.TFrame", padding=(6, 3))
            mbar.pack(fill="x", padx=6, pady=(0, 4))
            ttk.Label(mbar, text="TX Msg:", style="Muted.TLabel").pack(side="left", padx=(0, 4))
            ttk.Entry(mbar, textvariable=self.msk_tx_msg_var, width=26, font=("Monospace", 9)).pack(side="left", padx=(0, 6))
            for stg in ("CQ", "REPLY", "RPT", "RRPT", "RR73", "73"):
                ttk.Button(mbar, text=stg, width=5, command=lambda s=stg: self.msk_tx_msg_var.set(self._ft_build_exchange(s))).pack(side="left", padx=1)
            self.msk_tree = ttk.Treeview(self.dynamic_frame, columns=("utc", "snr", "dur", "msg"), show="headings", height=12)
            for c, txt, w in [("utc", "UTC", 68), ("snr", "Peak dB", 72), ("dur", "Dur ms", 72), ("msg", "Meteor Scatter Ping Report", 420)]:
                self.msk_tree.heading(c, text=txt)
                self.msk_tree.column(c, width=w, anchor="w" if c == "msg" else "center")
            self.msk_tree.pack(fill="both", expand=True, padx=6, pady=(0, 6))
            return

        # 3G. JT65 / Q65 EXTREME WEAK-SIGNAL CONSOLE
        if fam in ("jt65", "q65"):
            self.dynamic_frame.config(text=f"{fam.upper()} WEAK-SIGNAL / EME / SCATTER CONSOLE  —  {mode}")
            if not self.jq_tx_msg_var.get().strip() or "N0CALL" in self.jq_tx_msg_var.get().upper():
                self.jq_tx_msg_var.set(self._ft_build_exchange("CQ"))

            def _jq_opts(hbar):
                ttk.Checkbutton(hbar, text="Enable Auto-TX", variable=self.jq_enable_tx_var).pack(side="left", padx=3)
                ttk.Checkbutton(hbar, text="TX Even/1st", variable=self.jq_tx_even_var).pack(side="left", padx=3)
                ttk.Button(hbar, text=f"TX {fam.upper()} Now", style="Accent.TButton", command=lambda: self._tx_text(self.jq_tx_msg_var.get())).pack(side="left", padx=4)
                ttk.Label(hbar, textvariable=self.ft_cycle_var, style="Card.TLabel", foreground=PALETTE["amber"], font=("Monospace", 9, "bold")).pack(side="right", padx=6)

            self._build_variant_header(fam, _jq_opts)
            self.ft_prog = ttk.Progressbar(self.dynamic_frame, maximum=100.0, mode="determinate")
            self.ft_prog.pack(fill="x", padx=6, pady=(0, 3))
            self._build_tx_freq_bar(self.dynamic_frame)
            qbar = ttk.Frame(self.dynamic_frame, style="Sub.TFrame", padding=(6, 3))
            qbar.pack(fill="x", padx=6, pady=(0, 4))
            ttk.Label(qbar, text="TX Msg:", style="Muted.TLabel").pack(side="left", padx=(0, 4))
            ttk.Entry(qbar, textvariable=self.jq_tx_msg_var, width=26, font=("Monospace", 9)).pack(side="left", padx=(0, 6))
            for stg in ("CQ", "REPLY", "RPT", "RRPT", "RR73", "73"):
                ttk.Button(qbar, text=stg, width=5, command=lambda s=stg: self.jq_tx_msg_var.set(self._ft_build_exchange(s))).pack(side="left", padx=1)
            self.ft_band_tree = ttk.Treeview(self.dynamic_frame, columns=("utc", "snr", "dt", "hz", "msg"), show="headings", height=11)
            for c, txt, w in [("utc", "UTC", 64), ("snr", "dB", 54), ("dt", "DT", 48), ("hz", "Hz", 62), ("msg", "FEC Decode / Sync", 440)]:
                self.ft_band_tree.heading(c, text=txt)
                self.ft_band_tree.column(c, width=w, anchor="w" if c == "msg" else "center")
            self.ft_band_tree.pack(fill="both", expand=True, padx=6, pady=(0, 6))
            self.ft_band_tree.bind("<Double-1>", self._on_jq_decode_double_click)
            return

        # 3H. FREEDV DIGITAL VOICE CONSOLE (ALL CODECS INCL. RADE V1 & RADE V2)
        if fam == "freedv":
            self.dynamic_frame.config(text=f"FREEDV DIGITAL VOICE CONSOLE (RADE V2 / V1 / Codec 2 / LPCNet)  —  {mode}")

            def _fdv_opts(hbar):
                ttk.Button(hbar, text="TX FreeDV Burst", style="Accent.TButton", command=lambda: self._tx_text("")).pack(side="left", padx=4)
                ttk.Checkbutton(hbar, text="Squelch", variable=self.bp_en_var).pack(side="left", padx=6)
                ttk.Label(hbar, text="[Hold SPACE = PTT]", style="Muted.TLabel").pack(side="right", padx=6)

            self._build_variant_header("freedv", _fdv_opts)
            info = FREEDV_CODECS.get(self.variant_var.get(), {})
            self.rx_log = scrolledtext.ScrolledText(self.dynamic_frame, height=11, bg=PALETTE["input"], fg=PALETTE["fg"], font=("Monospace", 9), relief="flat")
            self.rx_log.pack(fill="both", expand=True, padx=6, pady=(0, 6))
            self.rx_log.insert(tk.END, f"FreeDV active codec: {self.variant_var.get()}\nBW: {info.get('bw_hz', 1500)} Hz | Sideband: {info.get('sb', 'USB')} | {info.get('desc', '')}\n{("FreeDV native libcodec2 active (1600/700D/700E ready)." if find_libcodec2() else "Note: Install freedv-gui / libcodec2 externally for voice vocoder decoding.")}\n")
            return

        # 3I. DIGITAL VOICE: DMR / P25 PHASE 1 / M17 (48 kHz 4-FSK / C4FM)
        if fam in ("dmr", "p25", "m17"):
            self.dynamic_frame.config(text=f"{fam.upper()} DIGITAL VOICE CONSOLE (48 kHz 4-FSK / C4FM — Hold [SPACE] = PTT)")

            def _dv_opts(hbar):
                if fam == "dmr":
                    ttk.Label(hbar, text="ID:", style="Muted.TLabel").pack(side="left")
                    ttk.Entry(hbar, textvariable=self.dmr_radio_id_var, width=8).pack(side="left", padx=2)
                    ttk.Label(hbar, text="TG:", style="Muted.TLabel").pack(side="left")
                    ttk.Entry(hbar, textvariable=self.dmr_tg_var, width=7).pack(side="left", padx=2)
                    ttk.Combobox(hbar, textvariable=self.dmr_calltype_var, values=["Group", "Private"], state="readonly", width=7).pack(side="left", padx=2)
                    ttk.Label(hbar, text="CC:", style="Muted.TLabel").pack(side="left")
                    ttk.Spinbox(hbar, from_=0, to=15, textvariable=self.dmr_cc_var, width=3).pack(side="left", padx=2)
                    ttk.Label(hbar, text="TS:", style="Muted.TLabel").pack(side="left")
                    ttk.Combobox(hbar, textvariable=self.dmr_slot_var, values=["1", "2"], state="readonly", width=3).pack(side="left", padx=2)
                elif fam == "p25":
                    ttk.Label(hbar, text="NAC 0x:", style="Muted.TLabel").pack(side="left")
                    ttk.Entry(hbar, textvariable=self.p25_nac_var, width=5).pack(side="left", padx=2)
                    ttk.Label(hbar, text="SysID:", style="Muted.TLabel").pack(side="left")
                    ttk.Entry(hbar, textvariable=self.p25_sysid_var, width=6).pack(side="left", padx=2)
                    ttk.Label(hbar, text="TG:", style="Muted.TLabel").pack(side="left")
                    ttk.Entry(hbar, textvariable=self.p25_tg_var, width=7).pack(side="left", padx=2)
                else:
                    ttk.Label(hbar, text="SRC:", style="Muted.TLabel").pack(side="left")
                    ttk.Entry(hbar, textvariable=self.m17_src_var, width=8).pack(side="left", padx=2)
                    ttk.Label(hbar, text="DST/Ref:", style="Muted.TLabel").pack(side="left")
                    ttk.Entry(hbar, textvariable=self.m17_dst_var, width=9).pack(side="left", padx=2)
                    ttk.Label(hbar, text="CAN:", style="Muted.TLabel").pack(side="left")
                    ttk.Spinbox(hbar, from_=0, to=15, textvariable=self.m17_can_var, width=3).pack(side="left", padx=2)
                ttk.Button(hbar, text="Import Repeater CSV", command=self._import_repeater_csv).pack(side="left", padx=4)
                ttk.Button(hbar, text=f"TX {fam.upper()} Burst", style="Accent.TButton", command=lambda: self._tx_text("")).pack(side="left", padx=4)
                ttk.Combobox(hbar, textvariable=self._space_mode_var, values=["Hold", "Latch"], state="readonly", width=6).pack(side="right", padx=4)

            self._build_variant_header(fam, _dv_opts)
            self.dv_tree = ttk.Treeview(self.dynamic_frame, columns=("utc", "mode", "snr", "dur", "msg"), show="headings", height=10)
            for c, txt, w in [("utc", "UTC", 64), ("mode", "Mode", 64), ("snr", "Peak dB", 68), ("dur", "Dur ms", 68), ("msg", "4-FSK Burst Activity", 380)]:
                self.dv_tree.heading(c, text=txt)
                self.dv_tree.column(c, width=w, anchor="w" if c == "msg" else "center")
            self.dv_tree.pack(fill="both", expand=True, padx=6, pady=(0, 4))
            note = "M17 uses open-spec 4-FSK (connect external Codec 2 for live voice)." if fam == "m17" else f"{fam.upper()} proprietary AMBE+2/IMBE voice vocoders are NOT bundled — use external dsd-fme/MMDVM for voice audio."
            ttk.Label(self.dynamic_frame, text=note, style="Muted.TLabel").pack(anchor="w", padx=8, pady=(0, 6))
            return

        # 4. SSB / FM / AM VOICE CONSOLE (NOTES, HOTKEYS, PERIODIC AUTO-CQ TIMER, SQUELCH, WAV REC)
        if fam == "ssb_voice":
            self.dynamic_frame.config(text=f"VOICE PROCESSOR, DVK NOTES, HOTKEYS & AUTO-CQ TIMER  —  {mode}")

            def _ssb_opts(hbar):
                ttk.Label(hbar, text="Squelch:", style="Muted.TLabel").pack(side="left")
                ttk.Scale(hbar, from_=-60.0, to=-10.0, variable=self.squelch_db_var, length=100).pack(side="left", padx=(4, 10))
                ttk.Label(hbar, text="Max s (0=Man):", style="Muted.TLabel").pack(side="left")
                ttk.Spinbox(hbar, from_=0, to=120, increment=5, textvariable=self.dvk_max_sec_var, width=4).pack(side="left", padx=(2, 6))
                ttk.Label(hbar, text="Space:", style="Muted.TLabel").pack(side="left")
                ttk.Combobox(hbar, textvariable=self._space_mode_var, values=["Hold", "Latch"], state="readonly", width=6).pack(side="left", padx=(2, 6))
                self.dvk_stop_btn = ttk.Button(hbar, text="Stop Rec", style="Danger.TButton", state="disabled", command=self._dvk_stop_record)
                self.dvk_stop_btn.pack(side="left", padx=2)
                self.rec_btn = ttk.Button(hbar, text="Rec RX WAV", style="Danger.TButton", command=self._toggle_rx_rec)
                self.rec_btn.pack(side="right", padx=3)

            self._build_variant_header(fam, _ssb_opts)
            body = ttk.Frame(self.dynamic_frame, style="Card.TFrame", padding=8)
            body.pack(fill="both", expand=True, padx=6, pady=(0, 6))

            tbar = ttk.Frame(body, style="Sub.TFrame", padding=6)
            tbar.pack(fill="x", pady=(0, 6))
            ttk.Label(tbar, text="Auto-CQ Timer:", background=PALETTE["card"], foreground=PALETTE["amber"], font=("TkDefaultFont", 9, "bold")).pack(side="left", padx=(0, 6))
            ttk.Combobox(tbar, textvariable=self.dvk_timer_slot_var, values=["F1: CQ", "F2: ID", "F3: POTA", "F4: Reply"], state="readonly", width=11).pack(side="left", padx=4)
            ttk.Label(tbar, text="Every (s):", background=PALETTE["card"], foreground=PALETTE["muted"]).pack(side="left", padx=(6, 2))
            ttk.Spinbox(tbar, from_=5, to=300, increment=5, textvariable=self.dvk_timer_sec_var, width=5).pack(side="left", padx=2)
            self.dvk_timer_btn = ttk.Button(tbar, text="Start Auto-CQ", style="Sage.TButton", command=self._toggle_dvk_timer)
            self.dvk_timer_btn.pack(side="left", padx=6)
            ttk.Label(tbar, textvariable=self.dvk_timer_lbl_var, background=PALETTE["card"], foreground=PALETTE["fg"], font=("Monospace", 9)).pack(side="right", padx=6)

            dvk_row = ttk.Frame(body, style="Card.TFrame")
            dvk_row.pack(fill="both", expand=True, pady=2)
            self._dvk_note_widgets = {}
            self._dvk_slot_lbls = {}
            vu_bar = ttk.Frame(body, style="Sub.TFrame", padding=(6, 3))
            vu_bar.pack(fill="x", pady=(0, 4))
            ttk.Label(vu_bar, textvariable=self._dvk_live_var, background=PALETTE["card"], foreground=PALETTE["fg"], font=("Monospace", 8)).pack(side="left")
            self.dvk_vu_canvas = tk.Canvas(vu_bar, width=180, height=14, bg=PALETTE["input"], highlightthickness=1, highlightbackground=PALETTE["border"])
            self.dvk_vu_canvas.pack(side="right", padx=4)
            for slot in ("F1: CQ", "F2: ID", "F3: POTA", "F4: Reply"):
                card = ttk.Frame(dvk_row, style="Sub.TFrame", padding=6)
                card.pack(side="left", fill="both", expand=True, padx=3)
                hdr_c = ttk.Frame(card, style="Sub.TFrame")
                hdr_c.pack(fill="x", pady=(0, 3))
                ttk.Label(hdr_c, text=slot, background=PALETTE["card"], foreground=PALETTE["amber"], font=("TkDefaultFont", 9, "bold")).pack(side="left")
                slbl = ttk.Label(hdr_c, text=self._dvk_slot_status_text(slot), background=PALETTE["card"], foreground=PALETTE["muted"], font=("Monospace", 8))
                slbl.pack(side="right")
                self._dvk_slot_lbls[slot] = slbl
                nb = tk.Text(card, height=4, width=18, bg=PALETTE["input"], fg=PALETTE["fg"], insertbackground=PALETTE["amber"], font=("Monospace", 8), relief="flat")
                nb.pack(fill="both", expand=True, pady=(0, 4))
                nb.insert("1.0", self.dvk_notes.get(slot, f"Script / notes for {slot}..."))
                self._dvk_note_widgets[slot] = nb
                brow = ttk.Frame(card, style="Sub.TFrame")
                brow.pack(fill="x")
                ttk.Button(brow, text="Rec", command=lambda s=slot: self._dvk_record(s)).pack(side="left", expand=True, fill="x", padx=1)
                ttk.Button(brow, text="Prev", width=4, command=lambda s=slot: self._dvk_preview(s)).pack(side="left", padx=1)
                ttk.Button(brow, text="Clr", width=3, command=lambda s=slot: self._dvk_clear(s)).pack(side="left", padx=1)
                ttk.Button(brow, text="TX", style="Accent.TButton", command=lambda s=slot: self._dvk_play(s)).pack(side="left", expand=True, fill="x", padx=1)

            v_nb = ttk.Notebook(body)
            v_nb.pack(fill="both", expand=True, pady=(6, 0))
            t_stt = ttk.Frame(v_nb, style="Card.TFrame", padding=4)
            v_nb.add(t_stt, text="STT Voice QSO Logger")
            sbar = ttk.Frame(t_stt, style="Card.TFrame")
            sbar.pack(fill="x", pady=(0, 3))
            ttk.Checkbutton(sbar, text="Enable STT Logging", variable=self.stt_on_var, command=self._sync_rt).pack(side="left", padx=2)
            ttk.Combobox(sbar, textvariable=self.stt_backend_var, values=["auto", "faster-whisper", "vosk", "vad-only"], state="readonly", width=14).pack(side="left", padx=4)
            ttk.Combobox(sbar, textvariable=self.stt_model_var, values=["tiny.en", "base.en", "small.en"], state="readonly", width=9).pack(side="left", padx=2)
            ttk.Entry(sbar, textvariable=self.stt_search_var, width=14).pack(side="left", padx=(8, 2))
            ttk.Button(sbar, text="Search", command=self._stt_refresh_view).pack(side="left", padx=2)
            ttk.Button(sbar, text="Grab -> ADIF", style="Sage.TButton", command=self._stt_grab_to_log).pack(side="right", padx=2)
            ttk.Button(sbar, text="Export TXT", command=self._stt_export).pack(side="right", padx=2)
            ttk.Label(t_stt, textvariable=self.stt_status_var, style="Muted.TLabel").pack(anchor="w")
            self.stt_log = scrolledtext.ScrolledText(t_stt, height=6, bg=PALETTE["input"], fg=PALETTE["fg"], font=("Monospace", 9), relief="flat")
            self.stt_log.pack(fill="both", expand=True, pady=(2, 2))
            self._stt_refresh_view()

            t_notes = ttk.Frame(v_nb, style="Card.TFrame", padding=4)
            v_nb.add(t_notes, text="Voice Keyer Log / Notes")
            self.rx_log = scrolledtext.ScrolledText(t_notes, height=5, bg=PALETTE["input"], fg=PALETTE["fg"], font=("Monospace", 9), relief="flat")
            self.rx_log.pack(fill="both", expand=True)
            self.rx_log.insert(tk.END, "Hold [SPACE] to PTT (auto-releases on blur/Esc). Press F1–F4 for DVK clips, Ctrl+R to replay last 10s on speakers.\n")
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
                ttk.Checkbutton(hbar, text="Cut (5NN)", variable=self.cw_cut_var).pack(side="left", padx=3)
                ttk.Checkbutton(hbar, text="ESM", variable=self.cw_esm_var).pack(side="left", padx=3)
                ttk.Label(hbar, text="AutoCQ s:", style="Muted.TLabel").pack(side="left", padx=(4, 1))
                ttk.Spinbox(hbar, from_=0, to=120, increment=5, textvariable=self.cw_autocq_sec_var, width=4).pack(side="left", padx=1)
            elif fam == "rtty":
                ttk.Checkbutton(hbar, text="USOS", variable=self.rtty_usos_var, command=self._on_variant_change).pack(side="left", padx=4)
                ttk.Checkbutton(hbar, text="REV", variable=self.rtty_rev_var, command=self._on_variant_change).pack(side="left", padx=4)
                ttk.Checkbutton(hbar, text="AFC", variable=self.rtty_afc_var).pack(side="left", padx=3)
                ttk.Checkbutton(hbar, text="Didle", variable=self.rtty_didle_var).pack(side="left", padx=3)
                self.rtty_xy_canvas = tk.Canvas(hbar, width=44, height=44, bg=PALETTE["input"], highlightthickness=1, highlightbackground=PALETTE["border"])
                self.rtty_xy_canvas.pack(side="right", padx=4)
                self.rtty_tune_canvas = tk.Canvas(hbar, width=110, height=20, bg=PALETTE["input"], highlightthickness=1, highlightbackground=PALETTE["border"])
                self.rtty_tune_canvas.pack(side="right", padx=6)
                ttk.Label(hbar, text="M/S Tune:", style="Muted.TLabel").pack(side="right")
            else:
                ttk.Checkbutton(hbar, text="TxRSID", variable=self.tx_rsid_var).pack(side="left", padx=6)

        self._build_variant_header(fam, _dig_opts)
        self._build_tx_freq_bar(self.dynamic_frame)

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
        _me = (self.my_call_var.get() or "N0CALL").strip().upper()
        _gr = (self.my_grid_var.get() or "EL96").strip().upper()
        self.tx_entry.insert(0, f"CQ CQ DE {_me} {_gr} K")
        self.tx_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.tx_entry.bind("<Return>", lambda _e: self._tx_text(self.tx_entry.get()))
        ttk.Button(tx, text="Transmit", style="Accent.TButton", command=lambda: self._tx_text(self.tx_entry.get())).pack(side="left")

        mbar = ttk.Frame(self.dynamic_frame, style="Card.TFrame")
        mbar.pack(fill="x", padx=6, pady=(2, 6))
        for label, tmpl in DEFAULT_MACROS:
            b = ttk.Button(mbar, text=label, command=lambda t=tmpl: self._tx_macro(t))
            b.pack(side="left", expand=True, fill="x", padx=2)
            ToolTip(b, self._expand_macro(tmpl))
        ttk.Button(mbar, text="F7: TUNE", command=self._tx_tune).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(mbar, text="F8: CLR", command=self._clear_rx).pack(side="left", expand=True, fill="x", padx=2)

    def _bind_hotkeys(self):
        for i, (_, tmpl) in enumerate(DEFAULT_MACROS, start=1):
            self.root.bind(f"<F{i}>", lambda _e, idx=i - 1, t=tmpl: self._tx_macro_idx(idx, t))
        self.root.bind("<F7>", lambda _e: self._safe_call("F7 Tune", self._tx_tune))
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
        self.root.bind("<Control-comma>", lambda _e: SettingsDialog(self))
        self.root.bind("<F11>", lambda _e: self.root.attributes("-fullscreen", not bool(self.root.attributes("-fullscreen"))))
        self.root.bind("<Control-q>", lambda _e: self._on_close())
        self.root.bind("<Control-r>", lambda _e: self._replay_last_10s())
        self.root.bind("<KeyPress-space>", self._on_space_ptt_press)
        self.root.bind("<KeyRelease-space>", self._on_space_ptt_release)
        self.root.bind("<FocusOut>", self._on_root_focus_out)

    # --- MODE-SPECIFIC HANDLERS ---

    def _save_config(self):
        cfg = {
            "my_call": self.my_call_var.get(),
            "my_grid": self.my_grid_var.get(),
            "my_lat": self.my_lat,
            "my_lon": self.my_lon,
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
            "stop_tx_eot": bool(self.stop_tx_eot_var.get()),
            "enabled_bands": self.enabled_bands,
            "gpsd_enabled": bool(self.gpsd_enabled_var.get()),
            "gpsd_host": self.gpsd_host_var.get(),
            "gpsd_port": self.gpsd_port_var.get(),
            "wl_api_url": self.wl_api_url_var.get(),
            "xara_host": self.xara_host_var.get(),
            "xara_port": self.xara_port_var.get(),
            "fd_class": self.fd_class_var.get(),
            "fd_sect": self.fd_sect_var.get(),
            "hw_cfg": get_runtime_hw_config(),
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
            if cfg.get("my_lat") is not None and cfg.get("my_lon") is not None:
                self.my_lat = float(cfg["my_lat"])
                self.my_lon = float(cfg["my_lon"])
            if cfg.get("tier") in ("analog", "light", "heavy"):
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
            if "stop_tx_eot" in cfg:
                self.stop_tx_eot_var.set(bool(cfg["stop_tx_eot"]))
            if cfg.get("enabled_bands"):
                self.enabled_bands = list(cfg["enabled_bands"]); self._rebuild_band_bar()
            if cfg.get("gpsd_host"):
                self.gpsd_host_var.set(str(cfg["gpsd_host"]))
            if cfg.get("gpsd_port"):
                self.gpsd_port_var.set(str(cfg["gpsd_port"]))
            if cfg.get("gpsd_enabled"):
                self.gpsd_enabled_var.set(True); self.gpsd.configure(True, self.gpsd_host_var.get(), int(self.gpsd_port_var.get() or 2947))
            if cfg.get("wl_api_url"):
                self.wl_api_url_var.set(str(cfg["wl_api_url"]))
            if cfg.get("xara_host"):
                self.xara_host_var.set(str(cfg["xara_host"]))
            if cfg.get("xara_port"):
                self.xara_port_var.set(str(cfg["xara_port"]))
            if cfg.get("fd_class"):
                self.fd_class_var.set(str(cfg["fd_class"]))
            if cfg.get("fd_sect"):
                self.fd_sect_var.set(str(cfg["fd_sect"]))
            if isinstance(cfg.get("hw_cfg"), dict):
                set_runtime_hw_config(cfg["hw_cfg"])
            self._on_location_updated()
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
            if self.sstv_cwid_var.get():
                cwid = encode_cw_text(f"DE {self.my_call_var.get() or 'N0CALL'}", sr=sr, freq_hz=1500.0, wpm=18.0)
                wav = np.concatenate([wav, np.zeros(int(sr * 0.25), dtype=np.float32), cwid * 0.7])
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

    def _rebuild_band_bar(self):
        if not hasattr(self, "band_btn_frame"):
            return
        for w in self.band_btn_frame.winfo_children():
            w.destroy()
        ttk.Label(self.band_btn_frame, text="Bands:", style="Muted.TLabel").pack(side="left", padx=(0, 4))
        for bname, _, _, _ in BAND_PLAN:
            if bname not in self.enabled_bands:
                continue
            lbl = ".70m" if bname == "70cm" else bname
            btn = ttk.Button(self.band_btn_frame, text=lbl, width=5, command=lambda bn=bname: self._jump_band(bn))
            btn.pack(side="left", padx=1)

    def _on_location_updated(self, recenter: bool = False):
        g = self.my_grid_var.get().strip().upper() or "FN31"
        if hasattr(self, "qth_btn") and self.qth_btn.winfo_exists():
            self.qth_btn.config(text=f"QTH: {g}")
        if hasattr(self, "aprs_map") and self.aprs_map.winfo_exists():
            ll = (self.my_lat, self.my_lon) if (self.my_lat is not None and self.my_lon is not None) else None
            self.aprs_map.set_qth(g, latlon=ll, recenter=recenter)
        self.wwv_prop_ms_var.set(estimate_prop_delay_ms(g, self.wwv_dec.station if self.wwv_dec.station == "WWVH" else "WWV"))

    def _on_gpsd_fix(self, fix: dict):
        if self._closing:
            return
        def _upd():
            moved = (
                fix["grid"] != self.my_grid_var.get().strip().upper()
                or self.my_lat is None
                or abs(fix["lat"] - self.my_lat) > 0.002
                or abs(fix["lon"] - self.my_lon) > 0.002
            )
            if moved:
                self.my_grid_var.set(fix["grid"])
                self.my_lat = float(fix["lat"])
                self.my_lon = float(fix["lon"])
                self._on_location_updated(recenter=True)
                self.status_var.set(f"GPSD updated locator -> {fix['grid']} ({fix['lat']:.4f}, {fix['lon']:.4f})")
        self.root.after(0, _upd)

    def _blit_hell_tape(self):
        if not hasattr(self, "hell_canvas") or not self.hell_canvas.winfo_exists():
            return
        cw = max(240, int(self.hell_canvas.winfo_width()))
        ch = max(90, int(self.hell_canvas.winfo_height()))
        scale_i = max(2, min(6, (ch - 12) // max(1, self.hell_tape.shape[0])))
        th = self.hell_tape.shape[0] * scale_i
        vis_cols = max(48, min(self.hell_w, (cw - 12) // scale_i))
        tw = vis_cols * scale_i
        if getattr(self, "_hell_disp_size", None) != (tw, th):
            self._hell_disp_size = (tw, th)
            self.hell_photo = tk.PhotoImage(width=tw, height=th)
            if hasattr(self, "hell_item"):
                self.hell_canvas.itemconfig(self.hell_item, image=self.hell_photo)
        if hasattr(self, "hell_item"):
            self.hell_canvas.coords(self.hell_item, cw // 2, ch // 2)
        tape = self.hell_tape[:, -vis_cols:].copy()
        sl = int(self.hell_slant_var.get() or 0)
        if sl != 0:
            for r_i in range(tape.shape[0]):
                tape[r_i] = np.roll(tape[r_i], int(round(sl * (r_i - tape.shape[0] / 2.0) / 4.0)))
        if self.hell_invert_var.get():
            tape = 255 - tape
        tape_up = np.repeat(np.repeat(tape, scale_i, axis=0), scale_i, axis=1)
        up = np.stack([tape_up, (tape_up * 0.82).astype(np.uint8), (tape_up * 0.35).astype(np.uint8)], axis=-1)
        self._put_rgb_photo(self.hell_photo, up)

    def _blit_wefax_rx(self):
        if not hasattr(self, "img_canvas") or not self.img_canvas.winfo_exists() or not hasattr(self, "_wefax_rx_buf"):
            return
        cw = max(260, int(self.img_canvas.winfo_width()))
        ch = max(180, int(self.img_canvas.winfo_height()))
        scale = min((cw - 12) / 256.0, (ch - 12) / 192.0)
        tw, th = max(160, int(round(256 * scale))), max(120, int(round(192 * scale)))
        if getattr(self, "_wefax_rx_size", None) != (tw, th):
            self._wefax_rx_size = (tw, th)
            self.img_photo = tk.PhotoImage(width=tw, height=th)
            if hasattr(self, "img_item"):
                self.img_canvas.itemconfig(self.img_item, image=self.img_photo)
        if hasattr(self, "img_item"):
            self.img_canvas.coords(self.img_item, cw // 2, ch // 2)
        self._put_rgb_photo(self.img_photo, self._scale_rgb(self._wefax_rx_buf, tw, th))

    def _refresh_wefax_gallery(self):
        if not hasattr(self, "wefax_list") or not self.wefax_list.winfo_exists():
            return
        self.wefax_list.delete(0, tk.END)
        d = self.sstv_dir_var.get()
        if not os.path.isdir(d):
            return
        files = sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        for f in files:
            self.wefax_list.insert(tk.END, f)
        if files:
            self.wefax_list.selection_set(0)
            self._render_wefax_preview()

    def _render_wefax_preview(self):
        if hasattr(self, "wefax_list") and self.wefax_list.curselection():
            self.wefax_img_path = os.path.join(self.sstv_dir_var.get(), self.wefax_list.get(self.wefax_list.curselection()[0]))
        tokens = {"MYCALL": self.my_call_var.get(), "GRID": self.my_grid_var.get(), "UTC": time.strftime("%H:%M", time.gmtime())}
        rgb = render_sstv_composite(self.wefax_img_path, self.wefax_top_var.get(), self.wefax_bot_var.get(), tokens, size=(320, 240))
        self._wefax_comp_rgb = rgb
        if hasattr(self, "wefax_tx_photo"):
            self._put_rgb_photo(self.wefax_tx_photo, rgb)

    def _tx_wefax_image(self):
        self._render_wefax_preview()
        sr = int(PROFILES[self._backend_profile()].sr)
        var = self.variant_var.get()
        rgb = getattr(self, "_wefax_comp_rgb", np.full((192, 256, 3), 200, dtype=np.uint8))
        threading.Thread(target=lambda: self._play_tx_wav((encode_wefax_rgb_image(rgb, sr=sr, variant=var) * 0.4).astype(np.float32), sr, f"TX WEFAX ({var})"), daemon=True).start()

    def _toggle_dvk_timer(self):
        self.dvk_timer_active = not self.dvk_timer_active
        fam_now = profile_family(self._backend_profile())
        if fam_now == "cw" and int(self.cw_autocq_sec_var.get() or 0) >= 5 and not self._tx_active:
            if self._cw_next_cq_ts == 0.0:
                self._cw_next_cq_ts = now_t + float(self.cw_autocq_sec_var.get())
            elif now_t >= self._cw_next_cq_ts:
                self._cw_next_cq_ts = now_t + float(self.cw_autocq_sec_var.get())
                self._tx_text(self._expand_macro("CQ CQ TEST DE <MYCALL> <MYCALL> K"))
        if fam_now == "js8" and self.ft_hb_var.get() and not self._tx_active:
            iv = max(300.0, float(self.js8_hb_interval_var.get() or 15) * 60.0)
            if self._js8_next_hb_ts == 0.0:
                self._js8_next_hb_ts = now_t + 10.0
            elif now_t >= self._js8_next_hb_ts:
                self._js8_next_hb_ts = now_t + iv
                self._tx_text(self._expand_macro("<MYCALL>: @HB HEARTBEAT <GRID>"))
        if fam_now in ("vhf1200", "hf300", "pkt9600") and int(self.aprs_beacon_min_var.get() or 0) >= 1 and not self._tx_active:
            iv_b = float(self.aprs_beacon_min_var.get()) * 60.0
            if self._aprs_next_beacon_ts == 0.0:
                self._aprs_next_beacon_ts = now_t + iv_b
            elif now_t >= self._aprs_next_beacon_ts:
                self._aprs_next_beacon_ts = now_t + iv_b
                tbl, sym = APRS_SYMBOLS.get(self.aprs_sym_var.get(), ("/", "-"))
                from shack.rig_rotor import grid_to_latlon
                ll = grid_to_latlon(self.my_grid_var.get()) or (26.07, -80.25)
                lat_d, lat_m = int(abs(ll[0])), (abs(ll[0]) % 1) * 60.0
                lon_d, lon_m = int(abs(ll[1])), (abs(ll[1]) % 1) * 60.0
                ns, ew = ("N" if ll[0] >= 0 else "S"), ("E" if ll[1] >= 0 else "W")
                b_pay = f"!{lat_d:02d}{lat_m:05.2f}{ns}{tbl}{lon_d:03d}{lon_m:05.2f}{ew}{sym}Beacon {self.my_grid_var.get()}"
                wav_b = encode_ax25_packet(self.pkt_from_var.get(), "APRS", self.pkt_path_var.get(), b_pay, sr=int(PROFILES[self._backend_profile()].sr), family=fam_now)
                self._play_tx_wav((wav_b * 0.4).astype(np.float32), int(PROFILES[self._backend_profile()].sr), f"APRS Beacon ({self.my_grid_var.get()})")
        if self.dvk_timer_active:
            self.dvk_next_fire_ts = time.time() + 1.0
            self.dvk_timer_btn.config(text="Stop Auto-CQ", style="Danger.TButton")
        else:
            self.dvk_timer_btn.config(text="Start Auto-CQ", style="Sage.TButton")
            self.dvk_timer_lbl_var.set("Timer: OFF")

    def _dvk_save_notes(self):
        if hasattr(self, "_dvk_note_widgets"):
            for s, w in self._dvk_note_widgets.items():
                if w.winfo_exists():
                    self.dvk_notes[s] = w.get("1.0", tk.END).strip()

    def _wl_attach_files(self):
        files = filedialog.askopenfilenames(title="Attach File(s) / Image(s) to Winlink Email")
        for fp in files:
            try:
                with open(fp, "rb") as f:
                    data = f.read()
                self.wl_attachments.append({
                    "name": os.path.basename(fp),
                    "mime": mimetypes.guess_type(fp)[0] or "application/octet-stream",
                    "b64": base64.b64encode(data).decode("ascii"),
                    "size": len(data),
                })
            except Exception:
                pass
        tot_kb = sum(a["size"] for a in self.wl_attachments) / 1024.0
        names = ", ".join(a["name"] for a in self.wl_attachments) or "none"
        warn = "  [HF >120 KB — SLOW!]" if (tot_kb > 120.0 and "HF" in self.variant_var.get()) else ""
        self.wl_att_lbl.config(text=f"Attachments: {names} ({tot_kb:.1f} KB){warn}")

    def _wl_clear_attachments(self):
        self.wl_attachments.clear()
        self.wl_att_lbl.config(text="Attachments: none (0 KB)")

    def _wl_refresh_inbox(self):
        if not hasattr(self, "wl_inbox_tree") or not self.wl_inbox_tree.winfo_exists():
            return
        for i in self.wl_inbox_tree.get_children():
            self.wl_inbox_tree.delete(i)
        for idx, m in enumerate(self.wl_inbox):
            self.wl_inbox_tree.insert("", "end", iid=str(idx), values=(m["utc"], m["from"], m["subject"], f"{len(m['attachments'])} file(s)"))

    def _wl_loopback_inbox(self):
        self.wl_inbox.insert(0, {
            "utc": time.strftime("%H:%M", time.gmtime()),
            "from": self.my_call_var.get() or "N0CALL",
            "subject": self.wl_subj_var.get() or "Loopback",
            "body": self.wl_body.get("1.0", tk.END).strip() if hasattr(self, "wl_body") else "",
            "attachments": list(self.wl_attachments),
        })
        self._wl_refresh_inbox()

    def _wl_save_selected_atts(self):
        sel = self.wl_inbox_tree.selection()
        if not sel:
            return
        msg = self.wl_inbox[int(sel[0])]
        if not msg["attachments"]:
            self.status_var.set("No attachments on selected message.")
            return
        out_dir = filedialog.askdirectory(title="Save Winlink Attachments To...")
        if not out_dir:
            return
        for a in msg["attachments"]:
            with open(os.path.join(out_dir, a["name"]), "wb") as f:
                f.write(base64.b64decode(a["b64"].encode("ascii")))
        self.status_var.set(f"Saved {len(msg['attachments'])} attachment(s) -> {out_dir}")

    def _wl_poll_nodes(self):
        self.wl_node_stat.config(text="Polling online...")
        def _work():
            ok, nodes, msg = fetch_winlink_nodes(
                api_url=self.wl_api_url_var.get(), api_key=self.wl_api_key_var.get(), my_grid=self.my_grid_var.get(),
            )
            def _apply():
                self.wl_node_stat.config(text=msg[:64])
                if not ok or not hasattr(self, "wl_node_tree"):
                    return
                self.wl_nodes = nodes
                for i in self.wl_node_tree.get_children():
                    self.wl_node_tree.delete(i)
                flt = self.wl_node_filter_var.get().lower()
                shown = 0
                for n in nodes:
                    if flt != "all" and flt not in n["modes"].lower():
                        continue
                    self.wl_node_tree.insert("", "end", values=(n["call"], f"{n['freq_hz']/1e6:.4f}", n["modes"][:28], n["grid"], f"{n['dist_km']:.0f}", f"{n['az']:.0f}°", n["hours"]))
                    shown += 1
                    if shown >= 200:
                        break
            self.root.after(0, _apply)
        threading.Thread(target=_work, daemon=True).start()

    def _wl_use_node(self, _e=None):
        sel = self.wl_node_tree.selection()
        if not sel:
            return
        vals = self.wl_node_tree.item(sel[0], "values")
        if vals:
            self.wl_target_var.set(vals[0])
            try:
                self._set_rig_freq(float(vals[1]) * 1e6)
            except Exception:
                pass
            self.status_var.set(f"Selected Winlink RMS {vals[0]} @ {vals[1]} MHz")

    def _wl_connect_xara(self):
        bw = "500" if "500" in self.variant_var.get() else "2300"
        ok, msg = self.xara_client.connect_tnc(self.xara_host_var.get(), int(self.xara_port_var.get() or 8300), self.my_call_var.get(), bw=bw)
        self.status_var.set(msg)
        if hasattr(self, "rx_log") and self.rx_log.winfo_exists():
            self.rx_log.insert(tk.END, msg + "\n")
            self.rx_log.see(tk.END)

    def _on_xara_status(self, line: str):
        if self._closing:
            return
        self.root.after(0, lambda: (
            self.wl_state_var.set(self.xara_client.link_state),
            (self.rx_log.insert(tk.END, line + "\n"), self.rx_log.see(tk.END)) if hasattr(self, "rx_log") and self.rx_log.winfo_exists() else None,
        ))

    def _on_xara_data(self, raw: bytes):
        if hasattr(self, 'wl_b2f') and self.wl_b2f is not None and self.wl_b2f.state != 'DISCONNECTED':
            try:
                self.wl_b2f.feed(raw)
            except Exception:
                pass
        if self._closing:
            return
        txt = raw.decode("utf-8", errors="replace")
        self.root.after(0, lambda: (self.rx_log.insert(tk.END, f"[RX] {txt}"), self.rx_log.see(tk.END)) if hasattr(self, "rx_log") and self.rx_log.winfo_exists() else None)



    def _ft_autolog_qso(self):
        call = self.ft_qso_call or self.qso_call_var.get().strip().upper()
        if not call:
            return
        self.qso_call_var.set(call)
        om = self.ft_op_mode_var.get()
        if om == "POTA":
            self.qso_sig_var.set("POTA")
        elif "Field Day" in om:
            self.qso_notes_var.set(f"{om}: {self.fd_class_var.get()} {self.fd_sect_var.get()}")
        self._log_qso()
        self.ft_qso_stage = "IDLE"
        self.ft_qso_call = ""

    def _js8_insert(self, tmpl: str):
        msg = self._expand_macro(tmpl)
        if hasattr(self, "tx_entry") and self.tx_entry.winfo_exists():
            self.tx_entry.delete(0, tk.END)
            self.tx_entry.insert(0, msg)
            self.tx_entry.focus_set()

    def _replay_last_10s(self):
        wav, sr = self.replay_buf.read_last(10.0)
        if len(wav) < 100:
            self.status_var.set("Replay buffer empty — start audio stream first.")
            return
        self._play_monitor_wav(wav * 0.85, sr, f"Replaying last {len(wav)/sr:.1f}s on system monitor speaker (PTT off)...")

    def _on_waterfall_split_tx(self, event):
        hz = 300.0 + (np.clip(event.x, 0, self.wf_w) / float(self.wf_w)) * 2700.0
        self.ft_tx_hz_var.set(float(hz))
        self.ft_split_var.set(True)
        self.status_var.set(f"Split TX cursor set to {int(hz)} Hz (green line)")

    def _update_contest_stats(self):
        st = self.stats_tracker.compute(self.logger.records)
        self.stats_lbl_var.set(f"QSOs: {st['total']} | Rate: {st['rate_10m']}/hr (60m:{st['rate_60m']}) | Grids: {st['unique_grids']}")

    def _export_cabrillo(self):
        path = filedialog.asksaveasfilename(defaultextension=".log", initialfile=f"{self.contest_id_var.get().lower()}.log", filetypes=[("Cabrillo Log", "*.log *.cbr")])
        if not path:
            return
        cnt = export_cabrillo(
            self.logger.records, path, contest_id=self.contest_id_var.get(),
            my_call=self.my_call_var.get(), my_class=self.fd_class_var.get(),
            my_sect=self.fd_sect_var.get(), my_grid=self.my_grid_var.get(),
        )
        self.status_var.set(f"Exported {cnt} QSO(s) in Cabrillo 3.0 -> {path}")

    def _on_stt_entry(self, entry: dict):
        if hasattr(self, "stt_log") and self.stt_log.winfo_exists():
            self._stt_refresh_view()
        if entry.get("calls"):
            self.status_var.set(f"STT heard {entry['calls'][0]}: {entry['text'][:48]}")

    def _stt_refresh_view(self):
        if not hasattr(self, "stt_log") or not self.stt_log.winfo_exists():
            return
        rows = self.stt_logger.search(self.stt_search_var.get())
        self.stt_log.delete("1.0", tk.END)
        for e in rows[-60:]:
            c_tag = ",".join(e.get("calls", []))
            self.stt_log.insert(tk.END, f"[{e['utc'][11:19]}] {e['side']} ({c_tag or '--'}) {e['text']}\n")
        self.stt_log.see(tk.END)

    def _stt_grab_to_log(self):
        for e in reversed(self.stt_logger.entries):
            if e.get("calls"):
                self.qso_call_var.set(e["calls"][0])
                if e.get("rst"):
                    self.qso_rst_r_var.set(e["rst"][0])
                if e.get("grids"):
                    self.qso_grid_var.set(e["grids"][0])
                if e.get("refs"):
                    self.qso_sig_var.set("POTA")
                    self.qso_sig_info_var.set(e["refs"][0])
                self.qso_notes_var.set(e.get("text", "")[:80])
                self.status_var.set(f"Grabbed {e['calls'][0]} from STT transcript into ADIF logger.")
                return
        self.status_var.set("No callsigns detected in recent STT transcripts yet.")

    def _stt_export(self):
        path = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="ssb_qso_transcript.txt", filetypes=[("Text", "*.txt")])
        if path:
            n = self.stt_logger.export_qso_transcript(self.qso_call_var.get(), path)
            self.status_var.set(f"Exported {n} transcript line(s) -> {path}")

    def _apply_sstv_slant(self):
        self.decoder.sstv_dec.slant_ppm = float(self.sstv_slant_ppm_var.get() or 0.0)

    def _sstv_nudge(self, px: int):
        self.decoder.sstv_dec.phase_nudge(px)
        self._blit_sstv_rx()

    def _wefax_nudge(self, px: int):
        if hasattr(self, "_wefax_rx_buf"):
            self._wefax_rx_buf = np.roll(self._wefax_rx_buf, int(px), axis=1)
            self._blit_wefax_rx()

    def _open_noaa_presets(self):
        win = tk.Toplevel(self.root)
        win.title("US NWS/NOAA HF Marine WEFAX Presets (USB Dial)")
        win.geometry("380x280")
        win.configure(bg=PALETTE["bg"])
        ttk.Label(win, text="Double-click a station to QSY (verify current NWS chart):", style="Muted.TLabel").pack(anchor="w", padx=8, pady=6)
        lb = tk.Listbox(win, bg=PALETTE["input"], fg=PALETTE["fg"], selectbackground="#2b6cb0")
        lb.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        for lbl, hz in WEFAX_NOAA_CHANNELS:
            lb.insert(tk.END, lbl)
        def _sel(_e=None):
            if lb.curselection():
                lbl, hz = WEFAX_NOAA_CHANNELS[lb.curselection()[0]]
                self.rig.set_mode("USB")
                self._set_rig_freq(hz)
                self.status_var.set(f"WEFAX QSY -> {lbl} (USB)")
                win.destroy()
        lb.bind("<Double-1>", _sel)

    def _save_hell_tape(self):
        if not hasattr(self, "hell_photo"):
            return
        os.makedirs("captures", exist_ok=True)
        fn = f"captures/hell_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        try:
            self.hell_photo.write(fn, format="png")
            self.status_var.set(f"Saved Hellschreiber tape -> {fn}")
        except Exception as e:
            self.status_var.set(f"Save Hell tape failed: {e}")

    def _export_wspr_txt(self):
        if not hasattr(self, "wspr_tree"):
            return
        path = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="ALL_WSPR.TXT")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            for iid in self.wspr_tree.get_children():
                f.write(" ".join(str(v) for v in self.wspr_tree.item(iid, "values")) + "\n")
        self.status_var.set(f"Exported WSPR spots -> {path}")

    def _show_meteor_showers(self):
        txt = "\n".join(f"• {n:14s}  {dt:10s}  ({zhr})" for n, dt, zhr in METEOR_SHOWERS)
        messagebox.showinfo("Major Annual Meteor Showers (MSK144)", txt + "\n\nTip: 6m 50.260 MHz / 2m 144.150 MHz USB.")

    def _wl_apply_template(self, _e=None):
        tmpl = WINLINK_TEMPLATES.get(self.wl_tmpl_var.get(), "")
        if not hasattr(self, "wl_body"):
            return
        msg = self._expand_macro(tmpl).replace("<UTC>", time.strftime("%Y-%m-%d %H:%M", time.gmtime()))
        self.wl_body.delete("1.0", tk.END)
        self.wl_body.insert("1.0", msg)

    def _wl_post_outbox(self):
        msg = {
            "to": self.wl_to_var.get().strip(),
            "cc": self.wl_cc_var.get().strip(),
            "subject": self.wl_subj_var.get().strip(),
            "body": self.wl_body.get("1.0", tk.END).strip(),
            "attachments": list(self.wl_attachments),
        }
        self.wl_outbox.append(msg)
        self.wl_q_lbl.config(text=f"Outbox: {len(self.wl_outbox)} msg(s)")
        self.rx_log.insert(tk.END, f"[{time.strftime('%H:%M:%S', time.gmtime())}] Queued Winlink msg to {msg['to']} ('{msg['subject']}').\n")
        self.rx_log.see(tk.END)

    def _wl_ensure_b2f(self):
        if not hasattr(self, "wl_b2f") or self.wl_b2f is None:
            def _b2f_log(msg: str):
                utc = time.strftime("%H:%M:%S", time.gmtime())
                self.root.after(0, lambda m=msg, u=utc: (
                    self.rx_log.insert(tk.END, f"[{u}] {m}\n"),
                    self.rx_log.see(tk.END),
                ))
            def _b2f_state(st: str):
                self.root.after(0, lambda s=st: self.wl_state_var.set(s))
            self.wl_b2f = WinlinkB2FSession(
                my_call=self.my_call_var.get(),
                send_bytes=lambda b: self.xara_client.send_bytes(b) if hasattr(self, "xara_client") and self.xara_client.connected_tnc else None,
                on_log=_b2f_log,
                on_state=_b2f_state,
            )
        else:
            self.wl_b2f.my_call = (self.my_call_var.get() or "N0CALL").strip().upper()
        return self.wl_b2f

    def _wl_action(self, action: str):
        var = self.variant_var.get()
        dest = self.wl_target_var.get().strip().upper() or "W1AW-10"
        src = self.my_call_var.get().strip().upper() or "N0CALL"
        utc = time.strftime("%H:%M:%S", time.gmtime())
        tnc_up = bool(hasattr(self, "xara_client") and self.xara_client.connected_tnc)
        b2f = self._wl_ensure_b2f()

        if action == "DISC":
            if tnc_up:
                self.xara_client.hangup()
            b2f.reset()
            self.rx_log.insert(tk.END, f"[{utc}] [WL] Disconnected from {dest}.\n")
            self.rx_log.see(tk.END)
            return

        if not tnc_up:
            self.wl_state_var.set("NO TNC")
            self.rx_log.insert(
                tk.END,
                f"[{utc}] [WL] {action} blocked: no XARA/VARA TCP TNC connected (connect TNC on ports 8300/8301 first).\n",
            )
            self.rx_log.see(tk.END)
            self.status_var.set("Winlink: connect XARA/VARA TNC first (no active TNC socket).")
            return

        if action == "PING":
            self.xara_client.ping(dest)
            self.rx_log.insert(tk.END, f"[{utc}] [WL] Sent TNC PING -> {dest}\n")
            self.rx_log.see(tk.END)
            return

        if action == "CONNECT":
            self.wl_state_var.set("CALLING")
            self.xara_client.dial(src, dest)
            b2f.start(list(self.wl_outbox))
            self.rx_log.insert(tk.END, f"[{utc}] [WL] Dialing {dest} via TNC ({var}, {len(self.wl_outbox)} outbox msg).\n")
            self.rx_log.see(tk.END)
            return

        if action in ("SEND", "POLL", "TX"):
            if b2f.state == "DISCONNECTED":
                self.rx_log.insert(tk.END, f"[{utc}] [WL] Not connected to {dest}; click Connect first.\n")
            else:
                b2f.start(list(self.wl_outbox))
            self.rx_log.see(tk.END)

    def _tx_packet_frame(self):
        mode = self._backend_profile()
        fam = profile_family(mode)
        sr = int(PROFILES[mode].sr)
        payload = self.tx_entry.get().strip()
        ptype = self.pkt_type_var.get()
        if ptype == "Position" and not payload.startswith("!"):
            payload = f"!2604.00N/08014.00W-{payload}"
        payload, aprs_warns = sanitize_aprs_payload(ptype, payload, to_call=self.pkt_to_var.get())
        if aprs_warns:
            self.status_var.set("APRS: " + " ".join(aprs_warns))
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
        if wav is None or len(wav) == 0:
            self.status_var.set("Packet TX error: encoder returned empty buffer.")
            return
        if not self._check_tx_allowed():
            self.status_var.set("Packet TX blocked by TX interlock/guard.")
            return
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
        self._refresh_allowed_variants()

    def _toggle_ptt(self):
        new_state = not self.rig.ptt
        if new_state and not self._check_tx_allowed():
            return
        self.rig.set_ptt(new_state)
        self.ptt_btn.config(text="PTT ON" if new_state else "PTT OFF", style="Danger.TButton" if new_state else "TButton")

    def _is_text_widget_focused(self) -> bool:
        w = self.root.focus_get()
        if w is None:
            return False
        return isinstance(w, (tk.Entry, ttk.Entry, ttk.Spinbox, tk.Text, scrolledtext.ScrolledText))

    def _check_tx_allowed(self) -> bool:
        band = freq_to_band(self.rig.freq_hz)
        fam = getattr(self, "_active_variant_fam", profile_family(self._backend_profile()))
        var = self.variant_var.get()
        if "[DISALLOWED" in var:
            self.status_var.set(f"TX blocked: {fam.upper()} is not allowed on {band}.")
            return False
        ok, reason = is_variant_allowed(band, fam, var)
        if not ok:
            self.status_var.set(f"TX blocked: {reason}")
            return False
        return True

    def _refresh_allowed_variants(self):
        if self._updating_band_rules or not hasattr(self, "_active_variant_cb") or not self._active_variant_cb.winfo_exists():
            return
        self._updating_band_rules = True
        try:
            fam = getattr(self, "_active_variant_fam", profile_family(self._backend_profile()))
            all_vars = list(MODE_VARIANTS.get(fam, ["Standard"]))
            band = freq_to_band(self.rig.freq_hz)
            allowed = filter_allowed_variants(band, fam, all_vars) if band != "OOB" else all_vars
            new_vals = allowed if allowed else [f"[DISALLOWED on {band}]"]
            self._active_variant_cb["values"] = new_vals
            cur = self.variant_var.get()
            if cur not in new_vals:
                self.variant_var.set(new_vals[0])
                if allowed:
                    self._on_variant_change()
                    self.status_var.set(f"Band {band}: auto-switched to allowed variant '{new_vals[0]}' (prev '{cur}' restricted).")
                else:
                    ok, reason = is_variant_allowed(band, fam, all_vars[0])
                    self.status_var.set(reason or f"{fam.upper()} not allowed on {band} — TX disabled.")
        finally:
            self._updating_band_rules = False



    def _release_space_ptt(self):
        self._space_rel_job = None
        if not getattr(self, "_space_ptt_down", False):
            return
        self._space_ptt_down = False
        if getattr(self, "rig", None) is not None and self.rig.ptt:
            self.rig.set_ptt(False)
        if hasattr(self, "ptt_btn") and self.ptt_btn.winfo_exists():
            self.ptt_btn.config(text="PTT OFF", style="TButton")
        if hasattr(self, "status_var"):
            self.status_var.set("Spacebar PTT OFF — back to RX")

    def _play_monitor_wav(self, wav: np.ndarray, sr: int, label: str):
        """Play RX replay audio strictly to system default speaker WITHOUT keying PTT or radio TX output."""
        arr = np.ascontiguousarray(wav, dtype=np.float32).reshape(-1)
        def _worker():
            self._ui_evt_q.put_nowait(("status", label))
            try:
                with sd.OutputStream(samplerate=sr, channels=1, dtype="float32", device=None) as mon:
                    for i in range(0, len(arr), 2048):
                        if self._closing:
                            break
                        mon.write(np.ascontiguousarray(arr[i:i + 2048])[:, None])
            except Exception as e:
                self._ui_evt_q.put_nowait(("status", f"Monitor replay error: {e}"))
            else:
                self._ui_evt_q.put_nowait(("status", "Replay finished (PTT untouched)."))
        threading.Thread(target=_worker, daemon=True).start()

    def _abort_tx(self):
        self._release_space_ptt()
        with self._tx_lock:
            self._tx_active = False
            self._tx_buf = np.zeros(0, dtype=np.float32)
            self._tx_pos = 0
        self.dvk_timer_active = False
        if hasattr(self, "dvk_timer_btn") and self.dvk_timer_btn.winfo_exists():
            self.dvk_timer_btn.config(text="Start Auto-CQ", style="Sage.TButton")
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
        hist = self.stats_tracker.compute(self.logger.records)["history"].get(c)
        if hist:
            if hist.get("grid") and not self.qso_grid_var.get().strip():
                self.qso_grid_var.set(hist["grid"])
            if hist.get("name") and not self.qso_name_var.get().strip():
                self.qso_name_var.set(hist["name"])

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
        self.contest_serial_var.set(int(self.contest_serial_var.get()) + 1)
        self._update_contest_stats()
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
        elif disp == "FT8 / FT4 / FT2":
            if not preserve_variant or self.variant_var.get() not in MODE_VARIANTS["ft_group"]:
                self.variant_var.set(MODE_VARIANTS["ft_group"][0])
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
        if tier == "analog" or not is_ml_supported(profile_name):
            return None, "analog"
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
        win_scale = float(np.sum(np.hanning(n_fft)))
        _, _, Z = sp_stft(wav.astype(np.float32), fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
        x_ri = (np.stack([Z.real, Z.imag], axis=0)[None, ...] * win_scale).astype(np.float32)
        y_ri = sess.run(None, {"spec_ri": x_ri})[0][0] / win_scale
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
                .replace("<SER>", format_cw_serial(self.contest_serial_var.get(), use_cut=self.cw_cut_var.get()))
                .replace("<RST>", format_cw_rst(self.qso_rst_s_var.get(), use_cut=(self.cw_cut_var.get() and profile_family(self._backend_profile()) == "cw")))
        )

    def _tx_macro(self, tmpl: str):
        if profile_family(self._backend_profile()) == "ssb_voice":
            if "CQ CQ" in tmpl:
                self._dvk_play("F1: CQ")
                return
            if "UR RST" in tmpl:
                self._dvk_play("F2: ID")
                return
            if "TU" in tmpl:
                self._dvk_play("F3: POTA")
                return
            self._dvk_play("F4: Reply")
            return
        msg = self._expand_macro(tmpl)
        if hasattr(self, "tx_entry") and self.tx_entry.winfo_exists():
            self.tx_entry.delete(0, tk.END)
            self.tx_entry.insert(0, msg)
        self._tx_text(msg)

    def _tx_tune(self):
        sr = int(PROFILES[self._backend_profile()].sr)
        hz = self._get_tx_audio_hz()
        t = np.arange(int(sr * 1.5), dtype=np.float32) / float(sr)
        self._play_tx_wav((0.35 * np.sin(2.0 * np.pi * hz * t)).astype(np.float32), sr, f"TUNE @ {int(hz)} Hz")

    def _tx_text(self, text: str, _immediate: bool = False):
        mode = self._backend_profile()
        fam = profile_family(mode)
        var = self.variant_var.get()
        if not _immediate and fam in ("ft8_js8", "ft4_ft2", "js8", "wspr", "jt65", "q65", "msk144"):
            now_u = time.time() + float(getattr(self, "wwv_clock_offset_sec", 0.0) or 0.0)
            if fam == "wspr":
                cyc, want_even = 120.0, None
                armed_ok = bool(self.wspr_enable_tx_var.get())
            elif fam == "msk144":
                cyc = 15.0
                want_even = ("Even" in (self.msk_period_var.get() or "Even"))
                armed_ok = bool(self.msk_enable_tx_var.get())
            elif fam in ("jt65", "q65"):
                cyc = float(self.decoder.jt_q65_dec.cycle_sec) if hasattr(self.decoder, "jt_q65_dec") else 60.0
                want_even = bool(self.jq_tx_even_var.get())
                armed_ok = bool(self.jq_enable_tx_var.get())
            else:
                cyc = float(getattr(self.decoder.ft_dec, "cycle_sec", 15.0) or 15.0)
                is_js8 = (fam == "js8" or self.profile_var.get() == "JS8Call")
                want_even = None if is_js8 else bool(self.ft_tx_even_var.get())
                armed_ok = bool(self.ft_enable_tx_var.get())
            if armed_ok and (now_u % cyc) >= 1.5:
                self._ws_armed_tx = {"fam": fam, "cyc": cyc, "want_even": want_even, "text": text}
                self.status_var.set(f"ARMED {fam.upper()} TX — waiting for next UTC slot ({cyc - (now_u % cyc):.1f}s)")
                return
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
            wav = encode_ifk_text(text or "CQ DE N0CALL", sr=sr, center_hz=hz, variant=var)
        elif fam == "mfsk16":
            wav = encode_mfsk_text(text or "CQ DE N0CALL", sr=sr, center_hz=hz, variant=var)
        elif fam == "mt63":
            wav = encode_mt63_text(text or "CQ DE N0CALL", sr=sr, center_hz=hz, variant=var)
        elif fam == "olivia":
            wav = encode_olivia_text(text or "CQ DE N0CALL", sr=sr, center_hz=hz, variant=var)
        elif fam in ("ft8_js8", "js8"):
            tx_msg = (text or self.ft_tx_msg_var.get() or self._ft_build_exchange("CQ")).strip()
            tx_hz = self._get_tx_audio_hz()
            if fam == "js8" or "JS8" in var.upper() or self.profile_var.get() == "JS8Call":
                wav = encode_js8_message(tx_msg, sr=sr, base_hz=tx_hz, variant=var)
            else:
                wav = encode_ft8_message(tx_msg, sr=sr, base_hz=tx_hz)
        elif fam == "ft4_ft2":
            tx_msg = (text or self.ft_tx_msg_var.get() or self._ft_build_exchange("CQ")).strip()
            wav = encode_ft4_message(tx_msg, sr=sr, base_hz=self._get_tx_audio_hz(), variant=var)
        elif fam == "hell":
            wav = encode_hell_text(text or "CQ DE N0CALL", sr=sr, center_hz=hz, variant=var)
        elif fam == "jt65":
            tx_msg = (text or self.jq_tx_msg_var.get() or self._ft_build_exchange("CQ")).strip()
            wav = encode_jt65_message(tx_msg, sr=sr, base_hz=self._get_tx_audio_hz(), variant=var)
        elif fam == "q65":
            tx_msg = (text or self.jq_tx_msg_var.get() or self._ft_build_exchange("CQ")).strip()
            wav = encode_q65_message(tx_msg, sr=sr, base_hz=self._get_tx_audio_hz(), variant=var)
        elif fam == "dmr":
            wav = make_dmr_signal(int(sr * 1.2), sr=sr, variant=var, color_code=self._safe_int(self.dmr_cc_var, 1), tg=self._safe_int(self.dmr_tg_var, 91), slot=self._safe_int(self.dmr_slot_var, 1))
        elif fam == "p25":
            nac_v = int(self.p25_nac_var.get().strip() or "293", 16) if all(c in "0123456789abcdefABCDEF" for c in (self.p25_nac_var.get().strip() or "293")) else 0x293
            wav = make_p25_signal(int(sr * 1.2), sr=sr, variant=var, nac=nac_v, tg=self._safe_int(self.p25_tg_var, 1))
        elif fam == "m17":
            wav = make_m17_signal(int(sr * 1.2), sr=sr, dst=self.m17_dst_var.get() or "ALL", src=self.my_call_var.get() or "N0CALL", can=self._safe_int(self.m17_can_var, 0), stream=("Packet" not in var))
        elif fam == "freedv":
            wav = make_freedv_signal(int(sr * 2.5), sr=sr, variant=var, center_hz=hz)
        elif fam == "wspr":
            me = (self.my_call_var.get() or "N0CALL").strip().upper()
            gr = (self.my_grid_var.get() or "FN31").strip().upper()[:4]
            pwr = self._safe_int(self.wspr_pwr_var, 23)
            w_hz = float(np.clip(hz, 1410.0, 1590.0)) if (1400.0 <= hz <= 1600.0) else 1500.0
            wav = encode_wspr_message(me, gr, pwr, sr=sr, base_hz=w_hz)
            text = f"{me} {gr} {pwr}dBm"
        elif fam == "msk144":
            tx_msg = (text or self.msk_tx_msg_var.get() or self._ft_build_exchange("CQ")).strip()
            wav = encode_msk144_message(tx_msg, sr=sr, center_hz=1500.0, duration_sec=14.2)
            text = tx_msg
        else:
            wav = encode_cw_text(text or "CQ", sr=sr, freq_hz=hz)

        if self.tx_rsid_var.get() and fam in ("psk31", "olivia", "mt63", "ifk", "mfsk16"):
            rsid_wav = make_rsid_preamble(lookup_rsid_code(var), sr=sr, center_hz=hz)
            wav = np.concatenate([rsid_wav, np.zeros(int(sr * 0.15), dtype=np.float32), wav])
        self._play_tx_wav((wav * 0.4).astype(np.float32), sr, f"TX {var}: {text[:36]}")

    def _play_tx_wav(self, wav: np.ndarray, sr: int, label: str):
        """Glitch-free, thread-safe TX playback. Uses the active sd.Stream directly to prevent PortAudio tcache crashes."""
        if not self._check_tx_allowed():
            return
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

    def _stop_audio_safe(self):
        """Crash-proof shutdown: halt DSP worker & callback first, drain queues, then close PortAudio."""
        self._audio_stopping.set()
        self._release_space_ptt()
        with self._tx_lock:
            self._tx_active = False
            self._tx_buf = np.zeros(0, dtype=np.float32)
            self._tx_pos = 0

        # Wake & join dedicated RX DSP thread before closing audio resources
        try:
            self._rx_q.put_nowait(None)
        except queue.Full:
            pass
        dsp_t = self._rx_dsp_thread
        self._rx_dsp_thread = None
        if dsp_t is not None and dsp_t.is_alive():
            dsp_t.join(timeout=0.75)

        deadline = time.time() + 0.30
        while self._cb_in_flight.is_set() and time.time() < deadline:
            time.sleep(0.005)

        stream = self.stream
        self.stream = None
        self._active_sr = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        for q_obj in (self._rx_q, self.audio_q, self._ui_evt_q):
            while True:
                try:
                    q_obj.get_nowait()
                except queue.Empty:
                    break
        if not self._closing and hasattr(self, "start_btn") and self.start_btn.winfo_exists():
            self.start_btn.config(text="Start Audio", style="Sage.TButton")
            self.status_var.set("Audio stopped cleanly.")

    def _process_rx_chunk(self, mono: np.ndarray, sr: int, frames: int):
        """Run RX prefilter (Analog/Light/Heavy), DSP, STT, WWV & decoding off PortAudio's thread."""
        rt = self._rt
        if rt["auto"] and not rt["lock_auto"] and not self._tx_active and self.detector.available():
            det = self.detector.update(mono, sr=sr)
            if det:
                tprof = MODE_TO_PROFILE_KEY.get(det)
                if tprof and tprof in PROFILES and tprof != rt["profile"]:
                    rt["profile"] = tprof
                    try:
                        self._ui_evt_q.put_nowait(("auto_mode", tprof))
                    except queue.Full:
                        pass

        sess, _ = self._get_session(rt["profile"], rt["tier"])
        if rt["bypass"]:
            out = mono
        elif rt["tier"] == "analog" or not is_ml_supported(rt["profile"]):
            out = self.analog_dsp.process(
                mono, sr, profile_family(rt["profile"]), self.variant_var.get(),
                center_hz=(float(self.cw_pitch_var.get()) if profile_family(rt["profile"]) == "cw" else float(self.decoder.selected_hz)),
                enable_nb=rt["analog_nb"], enable_nr=rt["analog_nr"],
                enable_agc=rt["analog_agc"], deemph=rt["deemph"],
            )
        elif sess is None:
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
            n_mix = min(len(mono), len(den))
            out = (w * den[:n_mix] + (1.0 - w) * mono[:n_mix]).astype(np.float32)

        n = min(len(out), frames)
        chunk_out = out[:n]
        if rt["squelch_db"] > -59.5:
            rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(chunk_out ** 2))) + 1e-9)
            if rms_db < rt["squelch_db"]:
                chunk_out = np.zeros_like(chunk_out)

        if self._dvk_rec_active and self._dvk_rec_stream is None:
            self._dvk_rec_frames.append(mono[:frames].copy())
            self._dvk_vu_peak = max(float(np.max(np.abs(mono[:frames]))), self._dvk_vu_peak * 0.7)
        if rt["recording"]:
            self.rx_rec_frames.append(chunk_out.copy())
        if rt["bp_en"] or rt["notch_en"]:
            self.pb_filter.configure(sr, rt["bp_en"], 300.0, 2800.0, rt["notch_en"], rt["notch_hz"])
            chunk_out = self.pb_filter.process(chunk_out)

        self.replay_buf.ensure_sr(sr)
        self.replay_buf.write(chunk_out)
        if rt["stt_on"] and profile_family(rt["profile"]) in ("ssb_voice", "freedv"):
            self.stt_logger.feed(
                chunk_out, sr, side="RX",
                meta={"freq_hz": self.rig.freq_hz, "band": freq_to_band(self.rig.freq_hz), "mode": profile_family(rt["profile"]).upper()},
            )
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
            try:
                self.audio_q.put_nowait((mono.copy(), chunk_out.copy(), dec, sr))
            except queue.Full:
                pass

    def _rx_dsp_loop(self):
        while not self._closing and not self._audio_stopping.is_set():
            try:
                item = self._rx_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                break
            mono, sr, frames = item
            try:
                self._process_rx_chunk(mono, sr, frames)
            except Exception:
                pass

    def _start_audio_safe(self):
        if self.stream is not None or self._closing:
            return
        self._sync_rt()
        self._audio_stopping.clear()
        sr = int(PROFILES[self._rt["profile"]].sr)
        in_dev = self._parse_dev_idx(self.in_dev_var.get())
        out_dev = self._parse_dev_idx(self.out_dev_var.get())
        use_dsp_thread = bool(get_runtime_hw_config().get("dedicated_dsp_thread", True))

        if use_dsp_thread:
            self._rx_dsp_thread = threading.Thread(target=self._rx_dsp_loop, name="rx_dsp", daemon=True)
            self._rx_dsp_thread.start()

        def callback(indata, outdata, frames, _time_info, _status):
            # Default strictly to silence (TX-only output — never plays received audio)
            outdata.fill(0.0)
            if self._closing or self._audio_stopping.is_set():
                return
            self._cb_in_flight.set()
            try:
                # 1. Serve active TX buffer directly
                tx_done = False
                with self._tx_lock:
                    if self._tx_active:
                        rem = len(self._tx_buf) - self._tx_pos
                        take = min(frames, rem)
                        if take > 0:
                            outdata[:take, 0] = self._tx_buf[self._tx_pos:self._tx_pos + take]
                            self._tx_pos += take
                        if self._tx_pos >= len(self._tx_buf):
                            self._tx_active = False
                            tx_done = True
                if tx_done:
                    try:
                        self._ui_evt_q.put_nowait(("tx_done", None))
                    except queue.Full:
                        pass

                # 2. Hand RX audio to dedicated DSP/ML worker thread (non-blocking)
                mono = indata[:, 0].astype(np.float32, copy=True)
                if use_dsp_thread:
                    try:
                        self._rx_q.put_nowait((mono, sr, frames))
                    except queue.Full:
                        # Drop oldest frame rather than stalling PortAudio
                        try:
                            self._rx_q.get_nowait()
                            self._rx_q.put_nowait((mono, sr, frames))
                        except Exception:
                            pass
                else:
                    self._process_rx_chunk(mono, sr, frames)
            except Exception:
                pass
            finally:
                self._cb_in_flight.clear()

        try:
            self.stream = sd.Stream(
                device=(in_dev, out_dev), samplerate=sr, blocksize=2048,
                channels=1, dtype="float32", callback=callback,
            )
            self.stream.start()
            self._active_sr = sr
            self.start_btn.config(text="Stop Audio", style="Danger.TButton")
            t_mode = "DSP-thread" if use_dsp_thread else "inline"
            self.status_var.set(f"Streaming @ {sr} Hz [{t_mode}] (TX output silent until transmitting).")
        except Exception as e:
            self._audio_stopping.set()
            if self._rx_dsp_thread is not None:
                try:
                    self._rx_q.put_nowait(None)
                except queue.Full:
                    pass
                self._rx_dsp_thread = None
            self.stream = None
            self._active_sr = None
            messagebox.showerror("Audio Stream Error", str(e))

    def _toggle_audio(self):
        if self.stream is not None:
            self._stop_audio_safe()
        else:
            self._start_audio_safe()

    def _ui_tick(self):
        if self._closing:
            return
        while True:
            try:
                ek, ev = self._ui_evt_q.get_nowait()
                if ek == "status" and ev:
                    self.status_var.set(ev)
                elif ek == "auto_mode" and ev:
                    self._apply_auto_profile(ev)
                elif ek == "tx_done":
                    if self.stop_tx_eot_var.get() and not self._space_ptt_down:
                        if self.rig.connected:
                            self.rig.set_ptt(False)
                        self.status_var.set("TX complete (EOT) — back to RX.")
                    else:
                        self.status_var.set("Message finished — holding PTT/TX (Esc or release Space to RX).")
            except queue.Empty:
                break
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
            _fam_clk = profile_family(self._backend_profile())
            cyc = self.decoder.jt_q65_dec.cycle_sec if _fam_clk in ("jt65", "q65") else self.decoder.ft_dec.cycle_sec
            el = now_t % cyc
            self.ft_prog["value"] = (el / cyc) * 100.0
            if _fam_clk == "js8" or self.profile_var.get() == "JS8Call":
                self.ft_cycle_var.set(f"JS8  {el:4.1f} / {cyc:.1f}s")
            else:
                slot_lbl = "EVEN" if (int(now_t // cyc) % 2 == 0) else "ODD"
                self.ft_cycle_var.set(f"{slot_lbl}  {el:4.1f} / {cyc:.1f}s")
        try:
            raw, den, dec, sr = self.audio_q.get_nowait()
            in_pk = float(np.max(np.abs(raw)) + 1e-9)
            out_pk = float(np.max(np.abs(den)) + 1e-9)
            conf = getattr(self.detector, "last_conf", 0.0) * 100.0
            clip = " CLIP!" if in_pk >= 0.98 else ""
            if self.tier_var.get() == "analog":
                ep_tag = "DSP"
            elif not is_ml_supported(self._backend_profile()):
                ep_tag = "Linear(no-ML)"
            else:
                ep_tag = short_ep_name(get_last_active_ep())
            rec_tag = f" | EP:{ep_tag}" + (f" | Rec:{self.recorder.saved_count}" if self.auto_rec_var.get() else "")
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
            _lo, _hi, _ = get_analog_bandpass(profile_family(self._backend_profile()), self.variant_var.get(), self.offset_hz_var.get(), sr)
            bx0 = ((max(300.0, _lo) - 300.0) / 2700.0) * self.wf_w
            bx1 = ((min(3000.0, _hi) - 300.0) / 2700.0) * self.wf_w
            self.wf_canvas.create_line(bx0, 0, bx0, self.wf_h, fill="#68b684", dash=(2, 4), tags="overlay")
            self.wf_canvas.create_line(bx1, 0, bx1, self.wf_h, fill="#68b684", dash=(2, 4), tags="overlay")
            if self.ft_split_var.get():
                txx = ((self.ft_tx_hz_var.get() - 300.0) / 2700.0) * self.wf_w
                self.wf_canvas.create_line(txx, 0, txx, self.wf_h, fill="#22c55e", width=2, tags="overlay")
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
                if hasattr(self, "rtty_xy_canvas") and self.rtty_xy_canvas.winfo_exists():
                    self.rtty_xy_canvas.delete("all")
                    rx_m = max(4, min(18, int((m / tot) * 32)))
                    ry_s = max(4, min(18, int((s / tot) * 32)))
                    self.rtty_xy_canvas.create_oval(22 - rx_m, 22 - 4, 22 + rx_m, 22 + 4, outline=PALETTE["amber"])
                    self.rtty_xy_canvas.create_oval(22 - 4, 22 - ry_s, 22 + 4, 22 + ry_s, outline=PALETTE["sage"])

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
                    if self.sstv_autosave_var.get() and sres.get("progress", 0.0) >= 0.98:
                        self._save_rx_image()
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
                self._blit_hell_tape()

            if dec.get("wspr_decodes") and hasattr(self, "wspr_tree") and self.wspr_tree.winfo_exists():
                for wd in dec["wspr_decodes"]:
                    self.wspr_tree.insert("", 0, values=(wd["utc"], f"{wd['snr']:+d}", str(wd["hz"]), wd["msg"]))
            if dec.get("dv_events") and hasattr(self, "dv_tree") and self.dv_tree.winfo_exists():
                for ev in dec["dv_events"]:
                    self.dv_tree.insert("", 0, values=(ev["utc"], ev["mode"], f"{ev['snr']:+d}", str(ev["dur_ms"]), ev["msg"]))
            if dec.get("msk_pings") and hasattr(self, "msk_tree") and self.msk_tree.winfo_exists():
                for mp_item in dec["msk_pings"]:
                    self.msk_tree.insert("", 0, values=(mp_item["utc"], f"{mp_item['snr']:+d}", str(mp_item["dur_ms"]), mp_item["msg"]))
            if dec.get("ft_decodes") and hasattr(self, "ft_band_tree") and self.ft_band_tree.winfo_exists():
                self.ft_band_tree.tag_configure("CALLING_ME", foreground="#ff7b72")
                self.ft_band_tree.tag_configure("NEW_GRID", foreground="#68b684")
                self.ft_band_tree.tag_configure("DUPE", foreground="#6b7280")
                self.ft_band_tree.tag_configure("CQ", foreground="#e0a458")
                for fd in dec["ft_decodes"]:
                    if hasattr(self, "jt_seq") and self.jt_seq is not None and self.ft_auto_mode_var.get() != "Manual":
                        _m = str(fd.get("msg", "")).strip()
                        _s = int(round(float(fd.get("snr", -8) or -8)))
                        _cyc = float(getattr(self.decoder.ft_dec, "cycle_sec", 15.0) or 15.0)
                        _rx_even = (int(time.time() // _cyc) % 2 == 0)
                        _log_q, _nxt = self.jt_seq.process_rx(_m, snr=_s, rx_was_even=_rx_even)
                        if _nxt:
                            self.ft_tx_even_var.set(bool(self.jt_seq.tx_even))
                            self.ft_qso_stage = _nxt
                            self.ft_tx_msg_var.set(self._ft_build_exchange(_nxt))
                        if _log_q:
                            self.status_var.set(f"QSO with {self.jt_seq.dx_call} complete — ready to log.")
                    if self.ft_cq_only_var.get() and not fd["msg"].upper().startswith("CQ"):
                        continue
                    tag = classify_ft_message(fd["msg"], self.my_call_var.get(), freq_to_band(self.rig.freq_hz), self.logger.records)
                    self.ft_band_tree.insert("", 0, values=(fd["utc"], f"{fd['snr']:+d}", f"{fd['dt']:+.1f}", str(fd["hz"]), fd["msg"]), tags=(tag,))
                # Trim table to last 120 rows
                kids = self.ft_band_tree.get_children()
                for k_id in kids[120:]:
                    self.ft_band_tree.delete(k_id)

            if dec["scanline"] is not None and hasattr(self, "_wefax_rx_buf"):
                y_r = self.img_row % 192
                self._wefax_rx_buf[y_r, :, 0] = dec["scanline"]
                self._wefax_rx_buf[y_r, :, 1] = dec["scanline"]
                self._wefax_rx_buf[y_r, :, 2] = dec["scanline"]
                self.img_row += 1
                self._blit_wefax_rx()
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


    def _sort_display_modes(self):
        order = [
            # Voice & Digital Voice
            "SSB Voice (HF Denoiser)", "FreeDV", "DMR", "P25", "M17",
            # Weak-Signal & Synchronous
            "FT8 / FT4 / FT2", "WSPR", "JT65", "Q65", "MSK144",
            # Keyboard-to-Keyboard & Chat
            "JS8Call", "CW (Morse OOK)", "RTTY (45.45 baud 170Hz)", "PSK31 (HF Denoiser)",
            "Olivia (MFSK Denoiser)", "MT63 (HF Denoiser)", "IFK (DominoEX / THOR)",
            "MFSK16 (HF Denoiser)", "Hellschreiber",
            # Image & Weather Fax
            "SSTV (Multi-Mode HF)", "WEFAX (120 LPM HF)",
            # Packet, APRS & Radio Email
            "Winlink (HF Denoiser)",
        ]
        rank = {k: i for i, k in enumerate(order)}
        def _key(name: str):
            if name in rank:
                return (0, rank[name], name)
            if "packet" in name.lower() or "aprs" in name.lower():
                return (0, len(order) - 1, name)
            return (1, 999, name)
        self.display_modes = sorted(dict.fromkeys(self.display_modes), key=_key)

    def _safe_int(self, var, default: int = 0) -> int:
        try:
            raw = str(var.get()).strip()
            return int(float(raw)) if raw else default
        except Exception:
            return default

    def _safe_call(self, label: str, fn):
        try:
            fn()
        except Exception as e:
            self._log_hotkey_error(label, e)

    def _log_hotkey_error(self, label: str, exc: Exception):
        os.makedirs("logs", exist_ok=True)
        try:
            with open("logs/last_crash.log", "a", encoding="utf-8") as lf:
                lf.write(f"\n=== [{time.strftime('%Y-%m-%d %H:%M:%S')}] {label} ===\n")
                lf.write(traceback.format_exc())
        except Exception:
            pass
        if hasattr(self, "status_var"):
            self.status_var.set(f"{label} error: {exc} (saved logs/last_crash.log)")

    def _sync_callsign_fields(self):
        me = (self.my_call_var.get() or "").strip().upper() or "N0CALL"
        if hasattr(self, "wl_from_var"):
            self.wl_from_var.set(me)
        if hasattr(self, "pkt_from_var") and (not self.pkt_from_var.get().strip() or self.pkt_from_var.get().strip().upper().startswith("N0CALL")):
            self.pkt_from_var.set(me)
        # Update FT8/4/2 TX box when it holds a placeholder or stale CQ line
        if hasattr(self, "ft_tx_msg_var"):
            cur = (self.ft_tx_msg_var.get() or "").strip()
            if not cur or "N0CALL" in cur.upper():
                self.ft_tx_msg_var.set(self._ft_build_exchange("CQ"))
        for attr in ("jq_tx_msg_var", "msk_tx_msg_var"):
            if hasattr(self, attr):
                v = getattr(self, attr)
                cur = (v.get() or "").strip()
                if not cur or "N0CALL" in cur.upper():
                    v.set(self._ft_build_exchange("CQ"))
        if hasattr(self, "tx_entry") and self.tx_entry.winfo_exists():
            cur_e = (self.tx_entry.get() or "").strip()
            if "N0CALL" in cur_e.upper():
                self.tx_entry.delete(0, tk.END)
                self.tx_entry.insert(0, re.sub(r"N0CALL", me, cur_e, flags=re.I))

    def _get_tx_audio_hz(self) -> float:
        fam = profile_family(self._backend_profile())
        if fam in ("ft8_js8", "ft4_ft2") and self.profile_var.get() != "JS8Call":
            if self.ft_split_var.get():
                return float(self.ft_tx_hz_var.get() or 1500.0)
        if hasattr(self, "ft_tx_hz_var") and self.ft_split_var.get():
            return float(self.ft_tx_hz_var.get() or 1500.0)
        return float(self.offset_hz_var.get() or 1500.0)

    def _build_tx_freq_bar(self, parent):
        f = ttk.Frame(parent, style="Sub.TFrame", padding=(6, 2))
        f.pack(fill="x", padx=6, pady=(0, 3))
        ttk.Label(f, text="TX Hz:", background=PALETTE["card"], foreground=PALETTE["amber"], font=("TkDefaultFont", 8, "bold")).pack(side="left", padx=(0, 2))
        ttk.Button(f, text="-10", width=3, command=lambda: self._nudge_tx_hz(-10.0)).pack(side="left", padx=1)
        sp = ttk.Spinbox(f, from_=300, to=2700, increment=10, textvariable=self.ft_tx_hz_var, width=6, justify="center", command=lambda: self.ft_split_var.set(True))
        sp.pack(side="left", padx=2)
        ttk.Button(f, text="+10", width=3, command=lambda: self._nudge_tx_hz(10.0)).pack(side="left", padx=1)
        ttk.Button(f, text="Sync RX", command=self._sync_tx_to_rx_hz).pack(side="left", padx=(6, 2))
        ttk.Checkbutton(f, text="Split TX", variable=self.ft_split_var).pack(side="left", padx=4)
        ttk.Label(f, text="(Shift+Click waterfall to pick TX channel)", background=PALETTE["card"], foreground=PALETTE["muted"], font=("TkDefaultFont", 8)).pack(side="right", padx=4)

    def _nudge_tx_hz(self, delta: float):
        v = float(np.clip((self.ft_tx_hz_var.get() or 1500.0) + delta, 300.0, 2700.0))
        self.ft_tx_hz_var.set(v)
        self.ft_split_var.set(True)

    def _sync_tx_to_rx_hz(self):
        self.ft_tx_hz_var.set(float(self.offset_hz_var.get() or 1500.0))
        self.ft_split_var.set(False)
        self.status_var.set(f"TX Hz synced to RX ({int(self.ft_tx_hz_var.get())} Hz).")

    def _on_jq_decode_double_click(self, _event=None):
        if not hasattr(self, "ft_band_tree"):
            return
        sel = self.ft_band_tree.selection()
        if not sel:
            return
        vals = self.ft_band_tree.item(sel[0], "values")
        if len(vals) < 5:
            return
        msg = str(vals[4]).strip()
        parts = msg.split()
        dx = parts[1] if (len(parts) >= 2 and parts[0].upper() == "CQ") else (parts[0] if parts else "")
        if dx and dx.isalnum() and not dx.startswith("["):
            self.ft_qso_call = dx.upper()
            if hasattr(self, "qso_call_var"):
                self.qso_call_var.set(dx.upper())
            self.jq_tx_msg_var.set(self._ft_build_exchange("REPLY"))
            # Reply in the opposite Even/Odd UTC slot
            self.jq_tx_even_var.set(not bool(self.jq_tx_even_var.get()))
            self.status_var.set(f"Armed reply to {dx.upper()} ({'Even/1st' if self.jq_tx_even_var.get() else 'Odd/2nd'} slot).")

    def _import_repeater_csv(self):
        import csv
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Import RepeaterBook / RadioReference CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        imported = 0
        utc = time.strftime("%H:%M:%S", time.gmtime())
        try:
            with open(path, "r", encoding="utf-8-sig", errors="ignore") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    freq = row.get("Frequency") or row.get("Downlink") or row.get("RX Freq") or row.get("Output") or ""
                    call = row.get("Callsign") or row.get("Alpha Tag") or row.get("Description") or row.get("Name") or "RPT"
                    cc = row.get("Color Code") or row.get("CC") or row.get("NAC") or ""
                    loc = row.get("Location") or row.get("City") or row.get("County") or ""
                    if not freq:
                        continue
                    msg = f"{call.strip()}  {freq.strip()} MHz  {('CC/NAC=' + cc.strip()) if cc else ''}  {loc.strip()}".strip()
                    if hasattr(self, "dv_tree") and self.dv_tree.winfo_exists():
                        self.dv_tree.insert("", 0, values=(utc, "CSV", "--", "--", msg))
                    imported += 1
                    if imported >= 200:
                        break
            self.status_var.set(f"Imported {imported} repeater(s) from {os.path.basename(path)}.")
        except Exception as e:
            self.status_var.set(f"Repeater CSV import failed: {e}")

    def _halt_ws_tx(self):
        """Cancel any armed/queued weak-signal TX and disable Auto-TX immediately."""
        self._ws_armed_tx = None
        self._js8_tx_queue.clear()
        for vname in ("ft_enable_tx_var", "wspr_enable_tx_var", "msk_enable_tx_var", "jq_enable_tx_var"):
            if hasattr(self, vname):
                getattr(self, vname).set(False)
        if hasattr(self, "jt_seq"):
            self.jt_seq.enable_tx = False
        self.status_var.set("Weak-signal TX halted (armed slot cleared).")

    def _weak_sig_utc_tick(self):
        if getattr(self, "_closing", False):
            return
        try:
            fam = profile_family(self._backend_profile())
            now = time.time() + float(getattr(self, "wwv_clock_offset_sec", 0.0) or 0.0)
            tx_busy = bool(getattr(self, "_tx_active", False))

            # Keep Auto-Seq identity synced with Settings
            self.jt_seq.set_identity(self.my_call_var.get(), self.my_grid_var.get())

            # 1. Fire any manually-armed one-shot TX right on the next exact UTC boundary
            if self._ws_armed_tx is not None and not tx_busy:
                arm = self._ws_armed_tx
                cyc = float(arm["cyc"])
                want_even = arm.get("want_even")
                slot = int(now // cyc)
                rem = now % cyc
                slot_ok = (want_even is None) or ((slot % 2 == 0) == bool(want_even))
                if slot_ok and rem <= 0.65 and self._ws_last_tx_slot.get(arm["fam"]) != slot:
                    self._ws_last_tx_slot[arm["fam"]] = slot
                    self._ws_armed_tx = None
                    self._tx_text(arm["text"], _immediate=True)
                    tx_busy = True

            # 2. FT8 / FT4 / FT2 / JS8Call strict UTC slot scheduler
            if fam in ("ft8_js8", "ft4_ft2", "js8") and not tx_busy:
                is_js8 = (fam == "js8" or self.profile_var.get() == "JS8Call")
                cyc = float(getattr(self.decoder.ft_dec, "cycle_sec", 15.0) or 15.0)
                if is_js8:
                    if self.ft_enable_tx_var.get():
                        slot = int(now // cyc)
                        rem = now % cyc
                        if rem <= 0.65 and self._ws_last_tx_slot.get("js8") != slot:
                            self._ws_last_tx_slot["js8"] = slot
                            msg = (self.tx_entry.get().strip() if hasattr(self, "tx_entry") else "")
                            if msg:
                                self._tx_text(msg, _immediate=True)
                else:
                    self.jt_seq.enable_tx = bool(self.ft_enable_tx_var.get())
                    self.jt_seq.tx_even = bool(self.ft_tx_even_var.get())
                    fire, slot = self.jt_seq.should_tx_now(now, cyc, max_late_sec=0.65)
                    if fire:
                        msg = self.ft_tx_msg_var.get().strip() or self._ft_build_exchange(self.jt_seq.stage)
                        self.ft_tx_msg_var.set(msg)
                        self._tx_text(msg, _immediate=True)
                        # Halt after sending final 73
                        if self.jt_seq.qso_complete and self.jt_seq.stage == "73":
                            self.ft_enable_tx_var.set(False)
                            self.jt_seq.enable_tx = False

            # 3. WSPR 2-minute exact UTC boundary
            elif fam == "wspr" and self.wspr_enable_tx_var.get() and not tx_busy:
                slot = int(now // 120.0)
                rem = now % 120.0
                if rem <= 0.90 and self._ws_last_tx_slot.get("wspr") != slot:
                    self._ws_last_tx_slot["wspr"] = slot
                    duty = float(self.wspr_duty_var.get() or 0.0)
                    if duty >= 100.0 or (duty > 0.0 and float(np.random.default_rng().random() * 100.0) < duty):
                        self._tx_text("", _immediate=True)

            # 4. MSK144 15-second exact UTC boundary
            elif fam == "msk144" and self.msk_enable_tx_var.get() and not tx_busy:
                self.jt_seq.enable_tx = True
                self.jt_seq.tx_even = ("Even" in (self.msk_period_var.get() or "Even"))
                fire, slot = self.jt_seq.should_tx_now(now, 15.0, max_late_sec=0.65)
                if fire:
                    self._tx_text(self.msk_tx_msg_var.get(), _immediate=True)

            # 5. JT65 (60s) / Q65 (submode T/R period) exact UTC boundary
            elif fam in ("jt65", "q65") and self.jq_enable_tx_var.get() and not tx_busy:
                if fam == "q65":
                    tr_s, _, _ = parse_q65_submode(self.variant_var.get())
                    cyc = float(tr_s)
                else:
                    cyc = 60.0
                self.jt_seq.enable_tx = True
                self.jt_seq.tx_even = bool(self.jq_tx_even_var.get())
                fire, slot = self.jt_seq.should_tx_now(now, cyc, max_late_sec=0.65)
                if fire:
                    self._tx_text(self.jq_tx_msg_var.get(), _immediate=True)
        except Exception:
            pass
        finally:
            self.root.after(200, self._weak_sig_utc_tick)

    def _ft_build_exchange(self, stage: str) -> str:
        me = (self.my_call_var.get() or "").strip().upper() or "N0CALL"
        them = (getattr(self, "ft_qso_call", "") or self.qso_call_var.get() or "").strip().upper()
        grid = ((self.my_grid_var.get() or "FN31").strip().upper())[:4]
        om = self.ft_op_mode_var.get() if hasattr(self, "ft_op_mode_var") else "Normal"
        if "Field Day" in om:
            ex = f"{(self.fd_class_var.get() or '1D').upper()} {(self.fd_sect_var.get() or 'NFL').upper()}"
        else:
            ex = grid
        st = (stage or "CQ").upper()
        if st == "CQ":
            pfx = "POTA " if om == "POTA" else ("FD " if "Field Day" in om else "")
            return f"CQ {pfx}{me} {ex}"
        target = them if them else "<DXCALL>"
        if st == "REPLY":
            return f"{target} {me} {ex}"
        if st == "RPT":
            return f"{target} {me} -08"
        if st == "RRPT":
            return f"{target} {me} R-08"
        if st == "RR73":
            return f"{target} {me} RR73"
        return f"{target} {me} 73"

    def _ft_stage_action(self, stage: str):
        try:
            self.ft_qso_stage = stage
            msg = self._ft_build_exchange(stage)
            self.ft_tx_msg_var.set(msg)
            if stage.upper() != "CQ" and "<DXCALL>" in msg:
                self.status_var.set(f"Set DX Callsign (or double-click a decoded row) before sending {stage}.")
                return
            if self.ft_auto_mode_var.get() != "Manual":
                self._tx_text(msg)
        except Exception as e:
            self._log_hotkey_error(f"FT Stage {stage}", e)

    def _tx_macro_idx(self, idx: int, default_tmpl: str):
        """Crash-proof, mode-aware F1–F6 hotkey handler."""
        try:
            prof = self._backend_profile()
            fam = profile_family(prof)
            if fam in ("ft8_js8", "ft4_ft2") and self.profile_var.get() != "JS8Call":
                stages = ("CQ", "REPLY", "RPT", "RRPT", "RR73", "73")
                st = stages[min(max(0, idx), len(stages) - 1)]
                self._ft_stage_action(st)
                if self.ft_auto_mode_var.get() == "Manual" and "<DXCALL>" not in self.ft_tx_msg_var.get():
                    self._tx_text(self.ft_tx_msg_var.get())
                return
            if fam in ("ssb_voice", "freedv", "dmr", "p25", "m17"):
                slots = ("F1: CQ", "F2: ID", "F3: POTA", "F4: Reply")
                if idx < len(slots):
                    self._dvk_play(slots[idx])
                else:
                    self._toggle_ptt()
                return
            if fam == "js8" or self.profile_var.get() == "JS8Call":
                js_tmpls = (
                    "<MYCALL>: @HB HEARTBEAT <GRID>",
                    "<CALL> DE <MYCALL> TNX FER CALL",
                    "<CALL> SNR?",
                    "<CALL> GRID?",
                    "<CALL> MSG TO:<MYCALL> ",
                    "<CALL> 73 DE <MYCALL> K",
                )
                msg = self._expand_macro(js_tmpls[min(idx, len(js_tmpls) - 1)])
                self._tx_text(msg)
                return
            msg = self._expand_macro(default_tmpl)
            self._tx_text(msg)
        except Exception as e:
            self._log_hotkey_error(f"F{idx + 1}", e)

    def _dvk_slot_status_text(self, slot: str) -> str:
        buf = getattr(self, "dvk_buffers", {}).get(slot)
        if buf is None or len(buf) == 0:
            return "empty"
        sr = int(PROFILES[self._backend_profile()].sr) if self._backend_profile() in PROFILES else 12000
        return f"{len(buf) / float(max(1, sr)):.1f}s ready"

    def _dvk_refresh_labels(self):
        lbls = getattr(self, "_dvk_slot_lbls", {})
        for slot, lbl in lbls.items():
            if lbl.winfo_exists():
                if self._dvk_rec_active and self._dvk_rec_slot == slot:
                    lbl.config(text="● RECORDING...", foreground=PALETTE["red"])
                else:
                    txt = self._dvk_slot_status_text(slot)
                    lbl.config(text=txt, foreground=PALETTE["sage"] if "ready" in txt else PALETTE["muted"])

    def _dvk_record(self, slot: str):
        """Toggle variable-length DVK recording with live VU feedback and optional Max-sec cap."""
        if self._dvk_rec_active:
            if self._dvk_rec_slot == slot:
                self._dvk_stop_record()
                return
            self._dvk_stop_record()

        sr = int(PROFILES[self._backend_profile()].sr) if self._backend_profile() in PROFILES else 12000
        self._dvk_rec_active = True
        self._dvk_rec_slot = slot
        self._dvk_rec_frames = []
        self._dvk_rec_sr = sr
        self._dvk_rec_start_ts = time.time()
        self._dvk_vu_peak = 0.0
        self._dvk_live_var.set(f"● REC [{slot}] 0.0s — click Stop Rec when finished.")
        self._dvk_refresh_labels()
        if hasattr(self, "dvk_stop_btn") and self.dvk_stop_btn.winfo_exists():
            self.dvk_stop_btn.config(state="normal")

        # If main audio stream is NOT running, capture directly from selected input device
        if self.stream is None:
            in_dev = self._parse_dev_idx(self.in_dev_var.get())
            def _tmp_cb(indata, _frames, _t, _st):
                if not self._dvk_rec_active:
                    return
                c = indata[:, 0].astype(np.float32, copy=True)
                self._dvk_rec_frames.append(c)
                pk = float(np.max(np.abs(c)))
                self._dvk_vu_peak = max(pk, self._dvk_vu_peak * 0.7)
            try:
                self._dvk_rec_stream = sd.InputStream(device=in_dev, samplerate=sr, channels=1, dtype="float32", blocksize=1024, callback=_tmp_cb)
                self._dvk_rec_stream.start()
            except Exception as e:
                self._dvk_rec_active = False
                self._dvk_rec_stream = None
                self._dvk_live_var.set(f"Mic record failed: {e}")
                self._dvk_refresh_labels()

    def _dvk_stop_record(self):
        if not self._dvk_rec_active:
            return
        slot = self._dvk_rec_slot
        self._dvk_rec_active = False
        tmp_s = self._dvk_rec_stream
        self._dvk_rec_stream = None
        if tmp_s is not None:
            try:
                tmp_s.stop()
                tmp_s.close()
            except Exception:
                pass
        if self._dvk_rec_frames:
            wav = np.concatenate(self._dvk_rec_frames).astype(np.float32)
            pk = float(np.max(np.abs(wav)) + 1e-6)
            if pk > 0.01:
                wav = np.clip(wav / pk * 0.85, -1.0, 1.0)
            self.dvk_buffers[slot] = wav
            dur = len(wav) / float(max(1, self._dvk_rec_sr))
            self._dvk_live_var.set(f"Saved [{slot}] ({dur:.1f}s, peak {20*np.log10(pk):.1f} dBFS).")
        else:
            self._dvk_live_var.set(f"No audio captured for [{slot}] — check In device.")
        self._dvk_rec_frames = []
        if hasattr(self, "dvk_stop_btn") and self.dvk_stop_btn.winfo_exists():
            self.dvk_stop_btn.config(state="disabled")
        self._dvk_refresh_labels()

    def _dvk_preview(self, slot: str):
        buf = self.dvk_buffers.get(slot)
        if buf is None or len(buf) < 64:
            self._dvk_live_var.set(f"[{slot}] is empty — record a clip first.")
            return
        sr = int(PROFILES[self._backend_profile()].sr) if self._backend_profile() in PROFILES else 12000
        self._play_monitor_wav(buf * 0.8, sr, f"Previewing [{slot}] on system speaker (PTT off)...")

    def _dvk_clear(self, slot: str):
        self.dvk_buffers.pop(slot, None)
        self._dvk_live_var.set(f"Cleared [{slot}].")
        self._dvk_refresh_labels()

    def _dvk_play(self, slot: str):
        try:
            buf = self.dvk_buffers.get(slot)
            if buf is None or len(buf) < 64:
                self.status_var.set(f"DVK slot [{slot}] is empty — click Rec first.")
                return
            if not self._check_tx_allowed():
                return
            sr = int(PROFILES[self._backend_profile()].sr) if self._backend_profile() in PROFILES else 12000
            self._dvk_save_notes()
            if self.stt_on_var.get():
                self.stt_logger.log_manual_or_tx(
                    self.dvk_notes.get(slot, slot), side="TX", freq_hz=self.rig.freq_hz,
                    band=freq_to_band(self.rig.freq_hz), mode="SSB", call_hint=self.qso_call_var.get(),
                )
            self._play_tx_wav((buf * 0.85).astype(np.float32), sr, f"TX DVK Clip: {slot}")
        except Exception as e:
            self._log_hotkey_error(f"DVK {slot}", e)

    def _on_space_ptt_press(self, event=None):
        if self._is_text_widget_focused():
            return
        if profile_family(self._backend_profile()) not in ("ssb_voice", "freedv", "dmr", "p25", "m17"):
            return
        # Ignore OS auto-repeat events while already keyed in Hold mode
        if self._space_rel_job is not None:
            try:
                self.root.after_cancel(self._space_rel_job)
            except Exception:
                pass
            self._space_rel_job = None
        if self._space_mode_var.get() == "Latch":
            if not getattr(self, "_space_ptt_down", False):
                self._toggle_ptt()
                self._space_ptt_down = True
            return "break"
        if not getattr(self, "_space_ptt_down", False):
            if not self._check_tx_allowed():
                return "break"
            self._space_ptt_down = True
            if not self.rig.ptt:
                self.rig.set_ptt(True)
            if hasattr(self, "ptt_btn") and self.ptt_btn.winfo_exists():
                self.ptt_btn.config(text="PTT ON [SPACE]", style="Danger.TButton")
            self.status_var.set("Spacebar PTT ON (release Space to RX)")
        return "break"

    def _on_space_ptt_release(self, _event=None):
        if self._is_text_widget_focused():
            return
        if self._space_mode_var.get() == "Latch":
            self._space_ptt_down = False
            return "break"
        if not getattr(self, "_space_ptt_down", False):
            return
        if self._space_rel_job is not None:
            try:
                self.root.after_cancel(self._space_rel_job)
            except Exception:
                pass
        # 140 ms debounce handles slow X11/Wayland/USB keyboard auto-repeat gaps cleanly
        self._space_rel_job = self.root.after(140, self._release_space_ptt)
        return "break"

    def _on_root_focus_out(self, event=None):
        # Ignore synthetic NotifyGrab / sub-widget focus moves inside the same window
        if event is not None and event.widget is not self.root:
            return
        try:
            if self.root.focus_displayof() is not None:
                return
        except Exception:
            pass
        if self._space_mode_var.get() != "Latch":
            self._release_space_ptt()



if __name__ == "__main__":
    root = tk.Tk()
    ShackConsoleGUI(root)
    root.mainloop()
