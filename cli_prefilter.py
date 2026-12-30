# Copyright (C) 2026 Travis Rodriguez
# SPDX-License-Identifier: GPL-3.0-or-later
from common.profiles import is_ml_supported
from shack.hw_accel import EP_CHOICES, set_runtime_hw_config, configure_math_env_defaults, format_hw_summary
import argparse
import os
import sys
import time
import numpy as np
import sounddevice as sd
from scipy.signal import stft as sp_stft, istft as sp_istft

from common.profiles import PROFILES, resolve_model_path
from auto_mode_detector import AutoModeDetector, MODE_TO_PROFILE_KEY
from shack.decoders import create_ort_session, MultiChannelDecoder, profile_family
from shack.analog_dsp import AnalogDSPChain


class CLIPrefilter:
    def __init__(self, args):
        self.args = args
        self.profile_name = args.mode
        self.tier = args.tier
        self.wet = max(0.0, min(1.0, args.wet / 100.0))
        self.bypass = args.bypass
        self.lock_auto = args.lock_auto
        self._ola_tail = None
        self.sessions = {}
        self.session_tiers = {}

        self.detector = AutoModeDetector("mode_classifier_v1.onnx", streak_needed=3)
        cls_tier = self.detector.set_tier(self.tier)
        self.analog_dsp = AnalogDSPChain(sr=int(PROFILES[self.profile_name].sr))
        self.decoder = MultiChannelDecoder(sr=int(PROFILES[self.profile_name].sr))
        self.decoder.set_mode(self.profile_name, int(PROFILES[self.profile_name].sr))
        print(f"[INIT] Tier={self.tier} | Classifier={cls_tier} | Mode={self.profile_name}")
        if args.auto:
            print("[INIT] Auto-mode switching ENABLED" + (" (locked)" if self.lock_auto else ""))

    def _get_session(self, profile_name: str):
        key = (profile_name, self.tier)
        if self.tier == "analog" or not is_ml_supported(self.profile_name):
            return None, "analog"
        if key in self.sessions:
            return self.sessions[key], self.session_tiers[key]
        prof = PROFILES[profile_name]
        model_path, active_tier = resolve_model_path(prof.onnx_file, tier=self.tier)
        if not os.path.exists(model_path):
            return None, "missing"
        sess = create_ort_session(model_path, active_tier=active_tier)
        self.sessions[key] = sess
        self.session_tiers[key] = active_tier
        return sess, active_tier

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

    def process_chunk(self, mono: np.ndarray, sr: int) -> tuple[np.ndarray, str, str]:
        if self.args.auto and not self.lock_auto and self.detector.available():
            det = self.detector.update(mono)
            if det:
                target = MODE_TO_PROFILE_KEY.get(det)
                if target and target in PROFILES and target != self.profile_name:
                    self.profile_name = target
                    self._ola_tail = None
                    self.decoder.set_mode(target, sr)

        sess, active_tier = self._get_session(self.profile_name)
        in_pk = float(np.max(np.abs(mono)) + 1e-9)

        if (self.tier == "analog" or not is_ml_supported(self.profile_name)) and not self.bypass:
            denoised = self.analog_dsp.process(mono, sr, profile_family(self.profile_name))
            n = min(len(mono), len(denoised))
            out = (self.wet * denoised[:n] + (1.0 - self.wet) * mono[:n]).astype(np.float32)
        elif self.bypass or sess is None:
            out = mono.astype(np.float32)
        else:
            in_name = sess.get_inputs()[0].name
            if in_name == "spec_ri":
                denoised = self._run_tf_stft(sess, mono, sr)
            elif in_name == "iq_amp":
                denoised = mono.astype(np.float32)
            else:
                denoised = sess.run(None, {in_name: mono[None, None, :].astype(np.float32)})[0][0, 0, :]
            n = min(len(mono), len(denoised))
            out = (self.wet * denoised[:n] + (1.0 - self.wet) * mono[:n]).astype(np.float32)

        dec_msg = ""
        if self.args.decode:
            d = self.decoder.process(out, multi=self.args.multi)
            for f_bin, snr, txt in d["multi_lines"]:
                dec_msg += f"\n[DEC {f_bin}Hz {snr:+.0f}dB] {txt}"
            for pkt in d["packets"]:
                dec_msg += f"\n[PKT] {pkt}"

        out_pk = float(np.max(np.abs(out)) + 1e-9)
        in_db, out_db = 20.0 * np.log10(in_pk), 20.0 * np.log10(out_pk)
        clip = " CLIP!" if in_pk >= 0.98 else ""
        conf = getattr(self.detector, "last_conf", 0.0) * 100.0
        status = (
            f"\r[{self.profile_name:<12} | {active_tier:<16}] "
            f"IN:{in_db:5.1f}dB OUT:{out_db:5.1f}dB{clip} | Wet:{self.wet*100:3.0f}% | Conf:{conf:3.0f}%  "
        )
        return out, status, dec_msg


def main():
    profile_keys = list(PROFILES.keys())
    parser = argparse.ArgumentParser(description="Headless CLI ML Radio Prefilter")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    parser.add_argument("--in-dev", default=None, help="Input device index or name")
    parser.add_argument("--out-dev", default=None, help="Output device index or name")
    parser.add_argument("--mode", default=profile_keys[0], choices=profile_keys)
    parser.add_argument("--ep", choices=EP_CHOICES, default="auto", help="ONNX Runtime hardware Execution Provider")
    parser.add_argument("--threads", type=int, default=0, help="ORT intra-op threads (0=auto)")
    parser.add_argument("--workers", type=int, default=0, help="Background worker pool threads (0=auto)")
    parser.add_argument("--tier", default="light", choices=["analog", "light", "heavy"])
    parser.add_argument("--wet", type=float, default=100.0, help="Wet/Dry mix 0-100%%")
    parser.add_argument("--bypass", action="store_true", help="Pass raw audio through")
    parser.add_argument("--auto", action="store_true", help="Enable auto mode detection")
    parser.add_argument("--lock-auto", action="store_true", help="Freeze auto mode switching")
    parser.add_argument("--decode", action="store_true", help="Print live decoded text/packets")
    parser.add_argument("--multi", action="store_true", help="Enable multi-channel decoding")
    parser.add_argument("--blocksize", type=int, default=2048)
    args = parser.parse_args()
    set_runtime_hw_config({'ep': args.ep, 'intra_threads': args.threads, 'worker_threads': args.workers})
    configure_math_env_defaults(args.threads if args.threads > 0 else None)
    print(format_hw_summary())

    if args.list_devices:
        print(sd.query_devices())
        return

    sr = int(PROFILES[args.mode].sr)
    engine = CLIPrefilter(args)

    def callback(indata, outdata, frames, _time_info, _status):
        mono = indata[:, 0].astype(np.float32)
        out, line, dec_msg = engine.process_chunk(mono, sr)
        n = min(len(out), frames)
        outdata[:n, 0] = out[:n]
        if n < frames:
            outdata[n:, 0] = 0.0
        if dec_msg:
            sys.stdout.write(dec_msg + "\n")
        sys.stdout.write(line)
        sys.stdout.flush()

    print(f"[RUN] Streaming @ {sr} Hz (blocksize={args.blocksize}). Press Ctrl+C to stop.")
    with sd.Stream(
        device=(args.in_dev, args.out_dev),
        samplerate=sr,
        blocksize=args.blocksize,
        channels=1,
        dtype="float32",
        callback=callback,
    ):
        try:
            while True:
                time.sleep(0.25)
        except KeyboardInterrupt:
            print("\n[EXIT] Stopped cleanly.")


if __name__ == "__main__":
    main()
