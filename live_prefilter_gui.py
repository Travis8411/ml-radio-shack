# Copyright (C) 2026 Travis Rodriguez
# SPDX-License-Identifier: GPL-3.0-or-later
from common.profiles import get_fm_unscale
from shack.hw_accel import create_accelerated_ort_session
from shack.analog_dsp import AnalogDSPChain
import os
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import onnxruntime as ort
from scipy.signal import stft as sp_stft, istft as sp_istft
import sounddevice as sd
from scipy.signal import hilbert

from common.profiles import PROFILES, resolve_model_path
from auto_mode_detector import AutoModeDetector, MODE_TO_PROFILE_KEY

DEFAULT_SR = 12000


def audio_to_iq_features(audio: np.ndarray) -> np.ndarray:
    analytic = hilbert(audio)
    i = np.real(analytic).astype(np.float32)
    q = np.imag(analytic).astype(np.float32)
    amp = np.sqrt(i * i + q * q + 1e-12)
    scale = float(np.percentile(amp, 90)) + 1e-6
    return np.stack([i / scale, q / scale, np.clip(amp / scale, 0.0, 4.0)], axis=0)



class _ToolTip:
    """Lightweight Tkinter hover tooltip."""

    def __init__(self, widget, text: str, delay_ms: int = 350):
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id = None
        self._tip = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event=None):
        self._cancel()
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _cancel(self):
        if self._after_id is not None:
            self.widget.after_cancel(self._after_id)
            self._after_id = None

    def _show(self):
        if self._tip or not self.widget.winfo_exists():
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self._tip = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        lbl = tk.Label(
            tw,
            text=self.text,
            justify="left",
            background="#1e222a",
            foreground="#f0f2f5",
            relief="solid",
            borderwidth=1,
            padx=8,
            pady=5,
            wraplength=280,
            font=("TkDefaultFont", 9),
        )
        lbl.pack()

    def _hide(self, _event=None):
        self._cancel()
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None


class LivePrefilterGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("ML Radio Pre-Filter (15-Mode + Auto-Detect)")
        self.root.geometry("640x360")

        self.running = False
        self.stream = None
        self.active_sr = DEFAULT_SR
        self.active_block_size = 4096

        self.profile_names = list(PROFILES.keys())
        self.current_profile_name = tk.StringVar(value=self.profile_names[0])
        self.auto_detect_var = tk.BooleanVar(value=False)
        self.bypass_var = tk.BooleanVar(value=False)
        self.test_tone_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Idle")
        self.auto_status_var = tk.StringVar(value="Classifier: checking...")

        if not hasattr(self, "bypass_var"):
            self.bypass_var = tk.BooleanVar(value=False)
        if not hasattr(self, "lock_auto_var"):
            self.lock_auto_var = tk.BooleanVar(value=False)
        if not hasattr(self, "wet_var"):
            self.wet_var = tk.DoubleVar(value=100.0)
        if not hasattr(self, "meter_var"):
            self.meter_var = tk.StringVar(value="IN: -inf dB | OUT: -inf dB | Conf: --")
        if not hasattr(self, "_ola_tail"):
            self._ola_tail = None
        self.sessions: dict[tuple[str, str], ort.InferenceSession] = {}
        self.session_tiers: dict[tuple[str, str], str] = {}
        self.tier_var = tk.StringVar(value='light')
        self.active_lock = threading.Lock()
        self.detector = AutoModeDetector(
            "mode_classifier_v1.onnx",
            sr=DEFAULT_SR,
            interval_sec=0.5,
            min_conf=0.75,
            streak_needed=3,
        )
        self.phase_acc = 0.0

        self._build_ui()
        # Lightweight Tier Selector bar (Light = Field/Battery, Heavy = Shack/GPU)
        tier_bar = ttk.Frame(self.root if hasattr(self, "root") else self)
        tier_bar.pack(fill="x", padx=8, pady=(4, 0))
        ttk.Label(tier_bar, text="Model Tier:").pack(side="left", padx=(0, 6))
        self.tier_combo = ttk.Combobox(
            tier_bar, textvariable=self.tier_var, values=["analog", "light", "heavy"],
            state="readonly", width=10
        )
        self.tier_combo.pack(side="left")
        self.tier_combo.bind("<<ComboboxSelected>>", self._on_tier_change)
        _ToolTip(
            self.tier_combo,
            "Model Tier:\n• light: Fast CPU-only V1/V2 models for field/battery use.\n• heavy: Higher-capacity V3 STFT/TCN+BiGRU models (uses CUDA if available, falls back to light if missing).",
        )
        _bypass_cb = ttk.Checkbutton(tier_bar, text="Bypass", variable=self.bypass_var)
        _bypass_cb.pack(side="left", padx=(12, 4))
        _ToolTip(
            _bypass_cb,
            "Bypass:\nPasses raw receiver audio straight through without AI denoising so you can instantly A/B compare.",
        )
        _lock_cb = ttk.Checkbutton(tier_bar, text="Lock Auto", variable=self.lock_auto_var)
        _lock_cb.pack(side="left", padx=(4, 10))
        _ToolTip(
            _lock_cb,
            "Lock Auto:\nFreezes automatic mode switching so a decoder (DireWolf, QSSTV, etc.) isn't interrupted mid-frame.",
        )
        _wet_lbl = ttk.Label(tier_bar, text="Wet:")
        _wet_lbl.pack(side="left")
        _wet_scale = ttk.Scale(tier_bar, from_=0.0, to=100.0, variable=self.wet_var, length=100)
        _wet_scale.pack(side="left", padx=(2, 10))
        _wet_tip = (
            "Wet / Dry Mix:\n100% = pure AI-denoised audio.\n0% = raw receiver audio.\n"
            "Try ~80% on weak voice/CW if 100% sounds slightly underwater."
        )
        _ToolTip(_wet_lbl, _wet_tip)
        _ToolTip(_wet_scale, _wet_tip)
        _meter_lbl = ttk.Label(tier_bar, textvariable=self.meter_var, font=("Monospace", 9))
        _meter_lbl.pack(side="right", padx=(6, 0))
        _ToolTip(
            _meter_lbl,
            "Live Levels & Classifier:\nIN / OUT: Peak audio level in dBFS (aim for -6 to -3 dB; CLIP! means reduce AF gain).\nConf: Mode classifier confidence.",
        )

        self._load_devices()
        self._update_classifier_label()

    def _build_ui(self):
        pad = {"padx": 10, "pady": 6}
        frm = ttk.Frame(self.root, padding=12)
        frm.pack(fill=tk.BOTH, expand=True)

        # Mode selection + Auto-Detect
        ttk.Label(frm, text="Active Mode:").grid(row=0, column=0, sticky="w", **pad)
        self.mode_cb = ttk.Combobox(
            frm,
            textvariable=self.current_profile_name,
            values=self.profile_names,
            state="readonly",
            width=34,
        )
        self.mode_cb.grid(row=0, column=1, sticky="we", **pad)
        self.mode_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_manual_mode())

        self.auto_chk = ttk.Checkbutton(
            frm, text="Auto-Detect (3-hit)", variable=self.auto_detect_var
        )
        self.auto_chk.grid(row=0, column=2, sticky="w", **pad)

        # Audio devices
        ttk.Label(frm, text="Input Device:").grid(row=1, column=0, sticky="w", **pad)
        self.in_cb = ttk.Combobox(frm, state="readonly", width=44)
        self.in_cb.grid(row=1, column=1, columnspan=2, sticky="we", **pad)

        ttk.Label(frm, text="Output Device:").grid(row=2, column=0, sticky="w", **pad)
        self.out_cb = ttk.Combobox(frm, state="readonly", width=44)
        self.out_cb.grid(row=2, column=1, columnspan=2, sticky="we", **pad)

        # Toggles
        opt_frm = ttk.Frame(frm)
        opt_frm.grid(row=3, column=0, columnspan=3, sticky="w", **pad)
        ttk.Checkbutton(opt_frm, text="Bypass Filter", variable=self.bypass_var).pack(
            side=tk.LEFT, padx=(0, 18)
        )
        ttk.Checkbutton(
            opt_frm, text="Test Tone (1500 Hz)", variable=self.test_tone_var
        ).pack(side=tk.LEFT)

        # Buttons
        btn_frm = ttk.Frame(frm)
        btn_frm.grid(row=4, column=0, columnspan=3, sticky="we", **pad)
        self.start_btn = ttk.Button(
            btn_frm, text="Start Audio", command=self.toggle_audio
        )
        self.start_btn.pack(side=tk.LEFT, padx=(0, 10))

        # Status labels
        ttk.Separator(frm, orient=tk.HORIZONTAL).grid(
            row=5, column=0, columnspan=3, sticky="we", pady=8
        )
        ttk.Label(
            frm, textvariable=self.status_var, font=("TkDefaultFont", 10, "bold")
        ).grid(row=6, column=0, columnspan=3, sticky="w", padx=10)
        ttk.Label(frm, textvariable=self.auto_status_var).grid(
            row=7, column=0, columnspan=3, sticky="w", padx=10, pady=2
        )

        frm.columnconfigure(1, weight=1)

    def _update_classifier_label(self):
        if self.detector.available:
            self.auto_status_var.set(
                "Auto-Detect ready (mode_classifier_v1.onnx + 48 kHz pkt9600 HF check)"
            )
        else:
            self.auto_status_var.set(
                "Auto-Detect partial: mode_classifier_v1.onnx not found (48 kHz pkt9600 check still available)"
            )

    def _load_devices(self):
        devs = sd.query_devices()
        in_list = [
            f"{i}: {d['name']}" for i, d in enumerate(devs) if d["max_input_channels"] > 0
        ]
        out_list = [
            f"{i}: {d['name']}"
            for i, d in enumerate(devs)
            if d["max_output_channels"] > 0
        ]
        self.in_cb["values"] = in_list
        self.out_cb["values"] = out_list
        if in_list:
            self.in_cb.current(0)
        if out_list:
            self.out_cb.current(0)

    def _get_session(self, profile_name: str) -> ort.InferenceSession | None:
        tier = self.tier_var.get()
        self._ola_tail = None if hasattr(self, "tier_var") else "light"
        key = (profile_name, tier)
        if key in self.sessions:
            return self.sessions[key]
        profile = PROFILES[profile_name]
        model_path, active_tier = resolve_model_path(profile.onnx_file, tier=tier)
        if not os.path.exists(model_path):
            return None
        avail = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if (active_tier == "heavy" and "CUDAExecutionProvider" in avail)
            else ["CPUExecutionProvider"]
        )
        try:
            sess = create_accelerated_ort_session(model_path)[0]
        except Exception:
            sess = create_accelerated_ort_session(model_path)[0]
        self.sessions[key] = sess
        self.session_tiers[key] = active_tier
        return sess

    def _on_tier_change(self, *_args):
        tier = self.tier_var.get()
        if hasattr(self, "detector") and hasattr(self.detector, "set_tier"):
            cls_tier = self.detector.set_tier(tier)
        else:
            cls_tier = tier
        name = self.profile_var.get() if hasattr(self, "profile_var") else self.profile_names[0]
        if name in PROFILES:
            model_path, active_tier = resolve_model_path(PROFILES[name].onnx_file, tier=tier)
            self.status_var.set(f"Tier: {tier.upper()} -> {name} [{active_tier}] ({os.path.basename(model_path)})")
        else:
            self.status_var.set(f"Tier set to {tier.upper()}")

    def _run_tf_stft(self, sess: ort.InferenceSession, wav: np.ndarray, sr: int) -> np.ndarray:
        """Run a heavy STFT-domain ONNX denoiser ([1, 2, F, T] -> [1, 2, F, T])."""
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
        # 25% edge crossfade against previous chunk tail
        ov = min(len(out) // 4, 256)
        if ov > 0 and self._ola_tail is not None and len(self._ola_tail) == ov:
            fade_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)
            out[:ov] = self._ola_tail * (1.0 - fade_in) + out[:ov] * fade_in
        self._ola_tail = out[-ov:].copy() if ov > 0 else None
        return out


    def _open_stream(self, profile_name: str):
        in_idx = int(self.in_cb.get().split(":", 1)[0])
        out_idx = int(self.out_cb.get().split(":", 1)[0])
        profile = PROFILES[profile_name]

        self.active_sr = int(profile.sr)
        self.active_block_size = int(profile.block_size)
        self.phase_acc = 0.0

        self.stream = sd.Stream(
            samplerate=self.active_sr,
            blocksize=self.active_block_size,
            device=(in_idx, out_idx),
            channels=1,
            dtype="float32",
            callback=self._audio_callback,
        )
        self.stream.start()
        self.running = True
        self.start_btn.config(text="Stop Audio")
        self.status_var.set(f"Running: {profile_name} ({self.active_sr} Hz)")

    def _stop_stream(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self.running = False
        self.start_btn.config(text="Start Audio")

    def _restart_stream_if_needed(self, target_profile: str):
        if not self.running:
            return
        prof = PROFILES[target_profile]
        if int(prof.sr) == self.active_sr and int(prof.block_size) == self.active_block_size:
            self.status_var.set(f"Running: {target_profile} ({self.active_sr} Hz)")
            return
        try:
            self._stop_stream()
            self._open_stream(target_profile)
        except Exception as e:
            self.status_var.set(f"Stream restart failed ({prof.sr} Hz): {e}")

    def _on_manual_mode(self):
        if self.auto_detect_var.get():
            self.auto_detect_var.set(False)
        name = self.current_profile_name.get()
        if self.running:
            self._restart_stream_if_needed(name)
        else:
            _mp, _at = resolve_model_path(PROFILES[name].onnx_file, tier=self.tier_var.get())
            self.status_var.set(f"Manual mode: {name} [{_at}] ({PROFILES[name].sr} Hz)")

    def _apply_auto_switch(self, mode_key: str):
        target_profile = MODE_TO_PROFILE_KEY.get(mode_key)
        if getattr(self, 'lock_auto_var', None) and self.lock_auto_var.get():
            return
        if not target_profile or target_profile not in PROFILES:
            return
        if target_profile == self.current_profile_name.get():
            return
        _mp, _at = resolve_model_path(PROFILES[target_profile].onnx_file, tier=self.tier_var.get())
        if not os.path.exists(_mp):
            self.auto_status_var.set(
                f"Detected {mode_key} (ONNX missing: {PROFILES[target_profile].onnx_file})"
            )
            return
        with self.active_lock:
            self.current_profile_name.set(target_profile)
        self._restart_stream_if_needed(target_profile)
        self.status_var.set(
            f"Auto-switched -> {target_profile} ({PROFILES[target_profile].sr} Hz)"
        )

    def _process_block(self, audio: np.ndarray, profile_name: str) -> np.ndarray:
        if self.bypass_var.get():
            return audio

        sess = self._get_session(profile_name)
        if sess is None:
            return audio

        profile = PROFILES[profile_name]
        n = len(audio)
        if profile.post_mode == "waveform_passthrough":
            in_name = sess.get_inputs()[0].name
            scale = float(np.sqrt(np.mean(audio * audio) + 1e-12)) + 1e-6
            inp = (audio / (3.0 * scale)).astype(np.float32)[None, None, :]
            if in_name == "spec_ri":
                # Heavy STFT-domain TF denoiser expects [1, 2, F, T]
                wav_in = inp[0, 0, :] if inp.ndim == 3 else inp.reshape(-1)
                sr_in = int(profile.sr) if "profile" in locals() else 12000
                out = self._run_tf_stft(sess, wav_in, sr_in)
            else:
                out = sess.run(None, {in_name: inp})[0][0, 0, :]
            # Apply Bypass & Dry/Wet mix + peak dBFS telemetry
            _dry = inp[0, 0, :] if inp.ndim == 3 else inp.reshape(-1)
            _n = min(len(_dry), len(out))
            if self.bypass_var.get():
                out = _dry[:_n].astype(np.float32)
            else:
                _w = float(self.wet_var.get()) / 100.0
                out = (_w * out[:_n] + (1.0 - _w) * _dry[:_n]).astype(np.float32)
            _in_pk = float(np.max(np.abs(_dry[:_n])) + 1e-9)
            _out_pk = float(np.max(np.abs(out)) + 1e-9)
            _in_db = 20.0 * np.log10(_in_pk)
            _out_db = 20.0 * np.log10(_out_pk)
            _clip = " CLIP!" if _in_pk >= 0.98 else ""
            _conf = getattr(getattr(self, "detector", None), "last_conf", 0.0)
            self.meter_var.set(f"IN: {_in_db:5.1f} dB | OUT: {_out_db:5.1f} dB{_clip} | Conf: {_conf*100:4.0f}%")
            return (out * (3.0 * scale)).astype(np.float32)

        iq = audio_to_iq_features(audio)[None, :, :]
        main_out, gate_logit = sess.run(None, {"iq_amp": iq})
        p_gate = 1.0 / (1.0 + np.exp(-gate_logit[0, 0, :n]))

        if profile.post_mode == "sstv_fm":
            out0_name = sess.get_outputs()[0].name
            is_heavy_fm = (out0_name == "pred")
            fm_scale, fm_offset = get_fm_unscale(profile.onnx_file, tier="heavy" if is_heavy_fm else "light")
            freqs = main_out[0, 0, :n] * fm_scale + fm_offset
            # Smooth squelch probability (~5.4 ms @ 12 kHz) to suppress brief dead-air blips
            if len(p_gate) >= 65:
                gate_open = np.convolve(p_gate, np.ones(65, dtype=np.float32) / 65.0, mode="same") > 0.5
            else:
                gate_open = p_gate > 0.5
            dphi = 2.0 * np.pi * freqs / float(profile.sr)
            phase = self.phase_acc + np.cumsum(dphi)
            self.phase_acc = float(phase[-1] % (2.0 * np.pi))
            return (0.7 * np.sin(phase) * gate_open).astype(np.float32)

        # afsk_fsk (soft-probability crossfade)
        p_mark = 1.0 / (1.0 + np.exp(-main_out[0, 0, :n]))
        if profile.mark_hz > 0.0 and profile.space_hz >= 0.0:
            freqs = p_mark * profile.mark_hz + (1.0 - p_mark) * profile.space_hz
            dphi = 2.0 * np.pi * freqs / float(profile.sr)
            phase = self.phase_acc + np.cumsum(dphi)
            self.phase_acc = float(phase[-1] % (2.0 * np.pi))
            return (0.7 * np.sin(phase) * (p_gate > 0.5)).astype(np.float32)

        # Baseband FSK (e.g. pkt9600 G3RUH): bipolar soft output gated by squelch
        return ((p_mark * 2.0 - 1.0) * 0.85 * (p_gate > 0.5)).astype(np.float32)

    def _audio_callback(self, indata, outdata, frames, _time_info, _status):
        if self.test_tone_var.get():
            t = np.arange(frames, dtype=np.float32) / float(self.active_sr)
            x = (0.5 * np.sin(2.0 * np.pi * 1500.0 * t)).astype(np.float32)
        else:
            x = indata[:, 0].astype(np.float32)

        with self.active_lock:
            prof_name = self.current_profile_name.get()
        prof_sr = int(PROFILES[prof_name].sr)

        if self.auto_detect_var.get():
            switched = self.detector.push_and_check(x, sr=prof_sr)
            lbl = (
                f"Auto [{prof_sr} Hz]: {self.detector.last_label} "
                f"({self.detector.last_conf * 100:.0f}%) [{self.detector.streak}/3]"
            )
            self.root.after(0, self.auto_status_var.set, lbl)
            if switched:
                self.root.after(0, self._apply_auto_switch, switched)

        y = self._process_block(x, prof_name)
        outdata[:, 0] = np.clip(y[:frames], -1.0, 1.0)

    def toggle_audio(self):
        if self.running:
            self._stop_stream()
            self.status_var.set("Stopped")
            return

        if not self.in_cb.get() or not self.out_cb.get():
            messagebox.showerror(
                "Device Error", "Select both an input and output audio device."
            )
            return

        try:
            self._open_stream(self.current_profile_name.get())
        except Exception as e:
            messagebox.showerror("Audio Error", f"Failed to open audio stream:\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = LivePrefilterGUI(root)
    root.mainloop()
