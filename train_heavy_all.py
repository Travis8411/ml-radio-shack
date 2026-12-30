# Copyright (C) 2026 Travis Rodriguez
# SPDX-License-Identifier: GPL-3.0-or-later
from modes.dv_digital_mode import make_dmr_signal, make_p25_signal, make_m17_signal
from shack.hw_accel import TORCH_DEVICE_CHOICES, select_torch_device, select_torch_backend, configure_torch_threads
from modes.jt_freedv_mode import make_jt65_signal, make_q65_signal, make_freedv_signal
from modes.wspr_msk_mode import make_wspr_signal, make_msk144_signal
from modes.ft_js8_mode import make_ft8_js8_signal, make_ft4_ft2_signal
from modes.hell_mode import make_hell_segment
import argparse
import os
import numpy as np
from scipy.signal import hilbert, iirnotch, lfilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader

from heavy_models import (
    HeavyTFDenoiser,
    HeavySeqTracker,
    HeavyFMTracker,
    HeavyModeClassifier,
)
from sstv_core.channel_sim import simulate_hf_ssb
from modes.cw_mode import make_cw_key_mask, synth_cw
from modes.mfsk_modes import make_dominoex_signal, make_thor_signal, make_mfsk16_signal
from modes.mt63_mode import make_mt63_signal
from modes.olivia_mode import make_olivia_signal
from modes.packet9600_mode import make_packet9600_segment
from modes.packet_afsk import make_ax25_mark_mask, _synth_afsk
from modes.psk_mode import make_psk31_signal
from modes.rtty_mode import make_rtty_mark_mask, synth_rtty
from modes.ssb_voice_mode import make_ssb_voice_segment
from modes.sstv_mode import make_sstv_martin1_segment
from modes.train_packet import audio_to_iq_features
from modes.wefax_mode import make_wefax_segment
from modes.winlink_mode import make_winlink_signal


MODE_SPECS = {
    # Waveform / Complex STFT denoisers
    "ifk":       {"arch": "tf", "n_fft": 512,  "hop": 128, "sr": 12000, "win_len": 12288},
    "mfsk16":    {"arch": "tf", "n_fft": 512,  "hop": 128, "sr": 12000, "win_len": 12288},
    "psk31":     {"arch": "tf", "n_fft": 512,  "hop": 128, "sr": 12000, "win_len": 12288},
    "winlink":   {"arch": "tf", "n_fft": 512,  "hop": 128, "sr": 12000, "win_len": 12288},
    "ssb_voice": {"arch": "tf", "n_fft": 512,  "hop": 128, "sr": 12000, "win_len": 12288},
    "olivia":    {"arch": "tf", "n_fft": 1024, "hop": 256, "sr": 12000, "win_len": 12288},
    "mt63":      {"arch": "tf", "n_fft": 1024, "hop": 256, "sr": 12000, "win_len": 12288},
    # Binary / OOK / FSK trackers
    "cw":        {"arch": "seq", "sr": 12000, "win_len": 8192},
    "rtty":      {"arch": "seq", "sr": 12000, "win_len": 8192},
    "hf300":     {"arch": "seq", "sr": 12000, "win_len": 8192},
    "vhf1200":   {"arch": "seq", "sr": 12000, "win_len": 8192},
    "pkt9600":   {"arch": "seq", "sr": 48000, "win_len": 16384},
    # Analog FM trackers
    "sstv":      {"arch": "fm",  "sr": 12000, "win_len": 12288},
    "wefax":     {"arch": "fm",  "sr": 12000, "win_len": 12288},
}

MODE_SPECS["ft8_js8"] = {**MODE_SPECS["olivia"], "n_fft": 2048, "hop": 512, "sr": 12000, "win_len": 16384}
MODE_SPECS["ft4_ft2"] = {**MODE_SPECS["olivia"], "n_fft": 1024, "hop": 256, "sr": 12000, "win_len": 12288}
MODE_SPECS["hell"]    = {**MODE_SPECS["cw"],     "sr": 12000, "win_len": 8192}
MODE_SPECS["wspr"]    = {**MODE_SPECS["olivia"], "n_fft": 2048, "hop": 512, "sr": 12000, "win_len": 16384}
MODE_SPECS["msk144"]  = {**MODE_SPECS["psk31"],  "n_fft": 512,  "hop": 128, "sr": 12000, "win_len": 8192}
MODE_SPECS["jt65"]   = {**MODE_SPECS["olivia"], "n_fft": 2048, "hop": 512, "sr": 12000, "win_len": 16384}
MODE_SPECS["q65"]    = {**MODE_SPECS["olivia"], "n_fft": 2048, "hop": 512, "sr": 12000, "win_len": 16384}
MODE_SPECS["freedv"] = {**MODE_SPECS["psk31"],  "n_fft": 512,  "hop": 128, "sr": 12000, "win_len": 12288}
MODE_SPECS["jtty"]   = {**MODE_SPECS["psk31"],  "n_fft": 512,  "hop": 128, "sr": 12000, "win_len": 12288}

_dv_base = MODE_SPECS.get("pkt9600", MODE_SPECS.get("rtty", next(iter(MODE_SPECS.values()))))
for _dv_k in ("dmr", "p25", "m17"):
    if _dv_k not in MODE_SPECS:
        MODE_SPECS[_dv_k] = {**_dv_base, "sr": 48000, "win_len": 16384}


from auto_mode_detector import CLASSES as CLASSIFIER_MODES


def _freq_shift(x: np.ndarray, sr: int, drift_hz_per_sec: float, offset_hz: float) -> np.ndarray:
    t = np.arange(len(x), dtype=np.float64) / float(sr)
    phase = 2.0 * np.pi * (offset_hz * t + 0.5 * drift_hz_per_sec * t * t)
    analytic = hilbert(x.astype(np.float64))
    return (np.real(analytic * np.exp(1j * phase))).astype(np.float32)


def _apply_selective_notch(x: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    f0 = float(rng.uniform(400.0, min(2400.0, sr * 0.42)))
    q = float(rng.uniform(8.0, 22.0))
    b, a = iirnotch(f0 / (sr * 0.5), Q=q)
    return lfilter(b, a, x).astype(np.float32)


def _add_qrm(
    noisy: np.ndarray,
    sr: int,
    t: np.ndarray,
    rng: np.random.Generator,
    prob: float = 0.45,
    exclude_mode: str | None = None,
) -> np.ndarray:
    x = noisy.astype(np.float32, copy=True)

    # 1. Off-frequency CW / carrier QRM
    if rng.random() < prob:
        f_qrm = float(rng.uniform(250.0, min(2800.0, sr * 0.42)))
        amp_qrm = float(rng.uniform(0.10, 0.85))
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        x += (amp_qrm * np.sin(2.0 * np.pi * f_qrm * t + phi)).astype(np.float32)

    # 2. Cross-mode adjacent-channel QRM (overlapping ham station)
    if sr == 12000 and rng.random() < 0.30:
        pool = [m for m in ("ifk", "mfsk16", "psk31", "olivia", "ssb_voice", "cw", "rtty") if m != exclude_mode]
        qrm_mode = str(rng.choice(pool))
        try:
            if qrm_mode == "cw":
                qrm_sig = synth_cw(make_cw_key_mask(len(x), sr, rng=rng), sr, rng=rng)
            elif qrm_mode == "rtty":
                qrm_sig = synth_rtty(make_rtty_mark_mask(len(x), sr, rng=rng), sr, rng=rng)
            else:
                qrm_sig = synth_clean_waveform(qrm_mode, len(x), sr, rng)
            qrm_sig = np.asarray(qrm_sig, dtype=np.float32)
            # Random SNR scaling relative to current buffer (-6 to +8 dB)
            x_rms = float(np.sqrt(np.mean(x ** 2)) + 1e-6)
            q_rms = float(np.sqrt(np.mean(qrm_sig ** 2)) + 1e-6)
            scale = (x_rms / q_rms) * float(10.0 ** (rng.uniform(-6.0, 8.0) / 20.0))
            x += qrm_sig * scale
        except Exception:
            pass

    # 3. Periodic SMPS / solar-inverter comb buzz (60/120 Hz harmonics)
    if rng.random() < 0.25:
        f0 = 60.0 if rng.random() < 0.5 else 120.0
        amp = float(rng.uniform(0.03, 0.15))
        comb = np.zeros_like(x)
        for h in range(1, 8):
            if h * f0 < sr * 0.45:
                comb += (np.sin(2.0 * np.pi * (h * f0) * t) / h).astype(np.float32)
        x += amp * comb

    # 4. Impulse lightning / static crashes (QRN) with brief AGC gain duck
    if rng.random() < 0.30:
        n_spikes = int(rng.integers(1, 5))
        rms = float(np.sqrt(np.mean(x ** 2)) + 1e-6)
        for _ in range(n_spikes):
            idx = int(rng.integers(0, max(1, len(x) - 16)))
            width = int(rng.integers(2, 16))
            spike = rng.standard_normal(width).astype(np.float32) * rms * float(rng.uniform(3.0, 8.0))
            x[idx:idx + width] += spike
            duck_len = min(len(x) - (idx + width), int(sr * rng.uniform(0.04, 0.12)))
            if duck_len > 0:
                env = np.linspace(0.35, 1.0, duck_len, dtype=np.float32)
                x[idx + width:idx + width + duck_len] *= env

    # 5. Selective multipath notch fading (cancels one tone)
    if rng.random() < 0.25:
        x = _apply_selective_notch(x, sr, rng)

    # 6. Slow AGC pumping envelope
    if rng.random() < 0.25:
        f_agc = float(rng.uniform(0.3, 1.8))
        depth = float(rng.uniform(0.15, 0.45))
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        x *= (1.0 - depth * 0.5 * (1.0 + np.sin(2.0 * np.pi * f_agc * t + phi))).astype(np.float32)

    # 7. Mild receiver / soundcard soft-clipping
    if rng.random() < 0.20:
        gain = float(rng.uniform(1.2, 2.2))
        x = (np.tanh(x * gain) / gain).astype(np.float32)

    return x


def _add_multipath_reverb(x: np.ndarray, sr: int, rng: np.random.Generator, prob: float = 0.35) -> np.ndarray:
    """Apply realistic 5-20 ms HF/acoustic multipath echo to noisy input for dereverb training."""
    if rng.random() >= prob or len(x) < 64:
        return x
    delay_ms = float(rng.uniform(5.0, 20.0))
    d = max(1, min(len(x) - 1, int(round(sr * delay_ms / 1000.0))))
    gain = float(rng.uniform(0.15, 0.42))
    out = x.astype(np.float32, copy=True)
    out[d:] += gain * x[:-d]
    pk = float(np.max(np.abs(out)) + 1e-8)
    if pk > 0.98:
        out = out * (0.95 / pk)
    return out


def _fit_len(wav: np.ndarray, win_len: int, rng: np.random.Generator, target_rms: float = 0.30) -> np.ndarray:
    w = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(w) == 0:
        return np.zeros(win_len, dtype=np.float32)
    if len(w) < win_len:
        reps = int(np.ceil(win_len / float(len(w))))
        w = np.tile(w, reps)
    if len(w) > win_len:
        off = int(rng.integers(0, len(w) - win_len + 1))
        w = w[off:off + win_len]
    rms = float(np.sqrt(np.mean(w * w)) + 1e-8)
    if rms > 1e-5:
        w = w * (target_rms / rms)
    pk = float(np.max(np.abs(w)) + 1e-8)
    if pk > 0.95:
        w = w * (0.95 / pk)
    return np.ascontiguousarray(w, dtype=np.float32)


_HAM_SNIPS = ("CQ DE KQ4VQC", "73 DE W1AW", "RST 599 EL98", "TEST K4UCF K", "CQ DX N0CALL", "QTH ORLANDO")


def _rand_ham_snip(rng: np.random.Generator, max_chars: int = 8) -> str:
    s = _HAM_SNIPS[int(rng.integers(0, len(_HAM_SNIPS)))]
    return s[:max_chars]


def _load_state_partial(model: nn.Module, state_dict: dict) -> tuple[bool, int]:
    """Load matching weights and slice-transfer expanded output heads (e.g. 23 -> 24 classes)."""
    cur = model.state_dict()
    exact = True
    transferred = 0
    new_sd = {}
    for k, target_p in cur.items():
        if k not in state_dict:
            exact = False
            new_sd[k] = target_p
            continue
        src_p = state_dict[k]
        if src_p.shape == target_p.shape:
            new_sd[k] = src_p
            transferred += 1
        elif src_p.ndim == target_p.ndim and all(a <= b for a, b in zip(src_p.shape, target_p.shape)):
            exact = False
            patched = target_p.clone()
            slices = tuple(slice(0, a) for a in src_p.shape)
            patched[slices] = src_p.to(dtype=target_p.dtype, device=target_p.device)
            new_sd[k] = patched
            transferred += 1
        else:
            exact = False
            new_sd[k] = target_p
    model.load_state_dict(new_sd, strict=True)
    return exact, transferred


def synth_clean_waveform(mode: str, win_len: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    if mode == "ifk":
        r = rng.random()
        if r < 0.35:
            return make_dominoex_signal(win_len, sr, rng=rng)
        if r < 0.65:
            return make_thor_signal(win_len, sr, rng=rng)
        from shack.chat_modems import encode_ifk_text
        var = ("FSQ-2 (2 baud)", "FSQ-3 (3 baud)", "FSQ-4.5 (4.5 baud)", "FSQ-6 (6 baud)",
               "DominoEX 8", "DominoEX 11", "DominoEX 16", "DominoEX 22",
               "THOR 11", "THOR 16", "THOR 22")[int(rng.integers(0, 11))]
        cf = float(rng.uniform(900.0, 2000.0))
        snip = _rand_ham_snip(rng, 4 if "FSQ" in var else 8)
        return _fit_len(encode_ifk_text(snip, sr=sr, center_hz=cf, variant=var), win_len, rng)
    if mode == "mfsk16":
        if rng.random() < 0.45:
            return make_mfsk16_signal(win_len, sr, rng=rng)
        from shack.chat_modems import encode_mfsk_text
        var = ("MFSK8 (Weak Signal)", "MFSK16 (Standard)", "MFSK32 (Fast)", "MFSK64 (Bulletin)")[int(rng.integers(0, 4))]
        cf = float(rng.uniform(950.0, 1950.0))
        return _fit_len(encode_mfsk_text(_rand_ham_snip(rng, 8), sr=sr, center_hz=cf, variant=var), win_len, rng)
    if mode == "psk31":
        if rng.random() < 0.45:
            return make_psk31_signal(win_len, sr, rng=rng)
        from shack.decoders import encode_psk_text
        var = ("BPSK31 (31.25 baud)", "BPSK63 (62.5 baud)", "BPSK125 (125 baud)", "QPSK31 (FEC)", "QPSK63 (FEC)")[int(rng.integers(0, 5))]
        cf = float(rng.uniform(700.0, 2200.0))
        return _fit_len(encode_psk_text(_rand_ham_snip(rng, 8), sr=sr, center_hz=cf, variant=var), win_len, rng)
    if mode == "mt63":
        if rng.random() < 0.45:
            return make_mt63_signal(win_len, sr, rng=rng)
        from shack.chat_modems import encode_mt63_text
        var = ("MT63-500L", "MT63-1000S", "MT63-1000L", "MT63-2000S", "MT63-2000L")[int(rng.integers(0, 5))]
        cf = 1500.0 if "2000" in var else float(rng.uniform(1100.0, 1850.0))
        return _fit_len(encode_mt63_text(_rand_ham_snip(rng, 6), sr=sr, center_hz=cf, variant=var), win_len, rng)
    if mode == "olivia":
        if rng.random() < 0.40:
            return make_olivia_signal(win_len, sr, rng=rng)
        from shack.chat_modems import encode_olivia_text
        var = ("Olivia 8/250", "Olivia 8/500", "Olivia 16/500", "Olivia 16/1000", "Olivia 32/1000",
               "Contestia 4/250", "Contestia 8/250", "Contestia 8/500", "Contestia 16/500", "Contestia 16/1000")[int(rng.integers(0, 10))]
        cf = float(rng.uniform(1000.0, 1900.0))
        return _fit_len(encode_olivia_text(_rand_ham_snip(rng, 6), sr=sr, center_hz=cf, variant=var), win_len, rng)
    if mode == "jtty":
        from shack.jtty import encode_jtty_text
        cf = float(rng.uniform(750.0, 2150.0))
        return _fit_len(encode_jtty_text(_rand_ham_snip(rng, 8), sr=sr, center_hz=cf), win_len, rng)
    if mode == "winlink":
        return make_winlink_signal(win_len, sr, rng=rng)
    if mode == "ssb_voice":
        return make_ssb_voice_segment(win_len, sr, rng=rng)
    elif mode == "ft8_js8":
        return make_ft8_js8_signal(win_len, sr, variant="FT8" if rng.random() < 0.5 else "JS8", rng=rng)
    elif mode == "ft4_ft2":
        return make_ft4_ft2_signal(win_len, sr, variant="FT4" if rng.random() < 0.5 else "FT2", rng=rng)
    elif mode == "wspr":
        return make_wspr_signal(win_len, sr, rng=rng)
    elif mode == "msk144":
        return make_msk144_signal(win_len, sr, rng=rng)
    elif mode == "jt65":
        return make_jt65_signal(win_len, sr, rng=rng)
    elif mode == "q65":
        return make_q65_signal(win_len, sr, rng=rng)
    elif mode == "freedv":
        return make_freedv_signal(win_len, sr, rng=rng)
    raise ValueError(f"Unknown waveform mode: {mode}")


class HeavyModeDataset(IterableDataset):
    def __init__(self, mode: str, sr: int, win_len: int):
        super().__init__()
        self.mode = mode
        self.sr = sr
        self.win_len = win_len
        self.arch = MODE_SPECS[mode]["arch"]

    def __iter__(self):
        rng = np.random.default_rng()
        t = np.arange(self.win_len, dtype=np.float32) / float(self.sr)

        while True:
            snr_db = float(rng.uniform(-8.0, 14.0))

            if self.arch == "tf":
                clean = np.asarray(synth_clean_waveform(self.mode, self.win_len, self.sr, rng), dtype=np.float32)
                noisy = simulate_hf_ssb(clean, self.sr, snr_db=snr_db)
                noisy = _add_qrm(noisy, self.sr, t, rng, prob=0.45, exclude_mode=self.mode)
                noisy = _add_multipath_reverb(noisy, self.sr, rng, prob=0.35)
                yield torch.from_numpy(noisy), torch.from_numpy(clean)
                continue

            if self.arch == "seq":
                # 20% pure-noise negatives so squelch gate learns to stay shut on dead air
                if rng.random() < 0.20:
                    noise_only = simulate_hf_ssb(np.zeros(self.win_len, dtype=np.float32), self.sr, snr_db=snr_db)
                    yield (
                        torch.from_numpy(audio_to_iq_features(noise_only)),
                        torch.zeros((1, self.win_len), dtype=torch.float32),
                        torch.zeros((1, self.win_len), dtype=torch.float32),
                    )
                    continue

                if self.mode == "cw":
                    target = make_cw_key_mask(self.win_len, self.sr, rng=rng)
                    clean = synth_cw(target, self.sr, rng=rng)
                elif self.mode == "rtty":
                    target = make_rtty_mark_mask(self.win_len, self.sr, rng=rng)
                    clean = synth_rtty(target, self.sr, rng=rng)
                elif self.mode == "hf300":
                    target = make_ax25_mark_mask(self.win_len, self.sr, 300.0, rng)
                    f_m, f_s = (1600.0, 1800.0) if rng.random() < 0.6 else (2110.0, 2310.0)
                    clean = _synth_afsk(target, self.sr, f_m, f_s, rng)
                elif self.mode == "vhf1200":
                    target = make_ax25_mark_mask(self.win_len, self.sr, 1200.0, rng)
                    clean = _synth_afsk(target, self.sr, 1200.0, 2200.0, rng)
                elif self.mode == "pkt9600":
                    clean, target = make_packet9600_segment(self.win_len, sr=self.sr, baud=9600.0, rng=rng)
                elif self.mode == "hell":
                    clean, target = make_hell_segment(self.win_len, sr=self.sr, rng=rng)
                elif self.mode == "dmr":
                    clean = make_dmr_signal(self.win_len, sr=self.sr, rng=rng); target = (np.abs(clean) > 0.15).astype(np.float32)
                elif self.mode == "p25":
                    clean = make_p25_signal(self.win_len, sr=self.sr, rng=rng); target = (np.abs(clean) > 0.15).astype(np.float32)
                elif self.mode == "m17":
                    clean = make_m17_signal(self.win_len, sr=self.sr, rng=rng); target = (np.abs(clean) > 0.15).astype(np.float32)
                else:
                    raise ValueError(self.mode)

                noisy = simulate_hf_ssb(np.asarray(clean, dtype=np.float32), self.sr, snr_db=snr_db)
                noisy = _add_qrm(noisy, self.sr, t, rng, prob=0.30, exclude_mode=self.mode)
                noisy = _add_multipath_reverb(noisy, self.sr, rng, prob=0.25)
                yield (
                    torch.from_numpy(audio_to_iq_features(noisy)),
                    torch.from_numpy(np.asarray(target, dtype=np.float32)[None, :]),
                    torch.ones((1, self.win_len), dtype=torch.float32),
                )
                continue

            if self.arch == "fm":
                # 20% pure-noise negatives so SSTV/WEFAX squelch gate closes on dead air
                if rng.random() < 0.20:
                    noise_only = simulate_hf_ssb(np.zeros(self.win_len, dtype=np.float32), self.sr, snr_db=snr_db)
                    yield (
                        torch.from_numpy(audio_to_iq_features(noise_only)),
                        torch.zeros((1, self.win_len), dtype=torch.float32),
                        torch.zeros((1, self.win_len), dtype=torch.float32),
                    )
                    continue
                if self.mode == "sstv":
                    clean, freq_hz = make_sstv_martin1_segment(self.win_len, self.sr, rng, vis_prob=0.25)
                else:
                    clean, freq_hz = make_wefax_segment(self.win_len, self.sr, rng=rng, phasing_prob=0.25)
                freq_norm = (np.asarray(freq_hz, dtype=np.float32) - 1900.0) / 800.0
                noisy = simulate_hf_ssb(np.asarray(clean, dtype=np.float32), self.sr, snr_db=snr_db)
                yield (
                    torch.from_numpy(audio_to_iq_features(noisy)),
                    torch.from_numpy(freq_norm[None, :]),
                    torch.ones((1, self.win_len), dtype=torch.float32),
                )


class HeavyClassifierDataset(IterableDataset):
    def __init__(self, win_len: int = 16384):
        super().__init__()
        self.win_len = win_len

    def __iter__(self):
        rng = np.random.default_rng()
        win = np.hanning(1024).astype(np.float32)
        while True:
            cls_idx = int(rng.integers(0, len(CLASSIFIER_MODES)))
            mode = CLASSIFIER_MODES[cls_idx]
            if mode == "noise":
                sr = 12000
                snr_db = float(rng.uniform(-6.0, 12.0))
                clean = np.zeros(self.win_len, dtype=np.float32)
            else:
                sr = MODE_SPECS[mode]["sr"]
                snr_db = float(rng.uniform(-4.0, 14.0))

                if MODE_SPECS[mode]["arch"] == "tf":
                    clean = synth_clean_waveform(mode, self.win_len, sr, rng)
                elif mode == "cw":
                    clean = synth_cw(make_cw_key_mask(self.win_len, sr, rng=rng), sr, rng=rng)
                elif mode == "rtty":
                    clean = synth_rtty(make_rtty_mark_mask(self.win_len, sr, rng=rng), sr, rng=rng)
                elif mode == "hf300":
                    f_m, f_s = (1600.0, 1800.0) if rng.random() < 0.6 else (2110.0, 2310.0)
                    clean = _synth_afsk(make_ax25_mark_mask(self.win_len, sr, 300.0, rng), sr, f_m, f_s, rng)
                elif mode == "vhf1200":
                    clean = _synth_afsk(make_ax25_mark_mask(self.win_len, sr, 1200.0, rng), sr, 1200.0, 2200.0, rng)
                elif mode == "pkt9600":
                    clean, _ = make_packet9600_segment(self.win_len, sr=sr, baud=9600.0, rng=rng)
                elif mode == "hell":
                    clean, _ = make_hell_segment(self.win_len, sr=sr, rng=rng)
                elif mode == "sstv":
                    clean, _ = make_sstv_martin1_segment(self.win_len, sr, rng, vis_prob=0.25)
                elif mode == "wefax":
                    clean, _ = make_wefax_segment(self.win_len, sr, rng=rng, phasing_prob=0.25)
                elif mode == "dmr":
                    clean = make_dmr_signal(self.win_len, sr=sr, rng=rng)
                elif mode == "p25":
                    clean = make_p25_signal(self.win_len, sr=sr, rng=rng)
                elif mode == "m17":
                    clean = make_m17_signal(self.win_len, sr=sr, rng=rng)
                else:
                    raise ValueError(f"HeavyClassifierDataset: unsupported mode {mode!r}")

            noisy = simulate_hf_ssb(np.asarray(clean, dtype=np.float32), sr, snr_db=snr_db)
            # Compute 128x128 log-magnitude spectrogram (~27 Hz/bin @ n_fft=1024)
            hop = max(1, (self.win_len - 1024) // 127)
            frames = []
            for i in range(128):
                s = i * hop
                seg = noisy[s:s + 1024]
                if len(seg) < 1024:
                    seg = np.pad(seg, (0, 1024 - len(seg)))
                mag = np.abs(np.fft.rfft(seg * win))[:128]
                frames.append(np.log1p(mag))
            spec = np.stack(frames, axis=1).astype(np.float32)  # [128, 128]
            spec = (spec - spec.mean()) / (spec.std() + 1e-6)
            yield torch.from_numpy(spec[None, :, :]), torch.tensor(cls_idx, dtype=torch.long)


def si_sdr_loss(est, ref, eps=1e-8):
    est_zm = est - est.mean(dim=-1, keepdim=True)
    ref_zm = ref - ref.mean(dim=-1, keepdim=True)
    dot = (est_zm * ref_zm).sum(dim=-1, keepdim=True)
    proj = dot * ref_zm / (ref_zm.pow(2).sum(dim=-1, keepdim=True) + eps)
    noise = est_zm - proj
    ratio = (proj.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps)
    sdr_term = -(10.0 * torch.log10(ratio + eps)).mean() / 30.0
    # Penalize 180-deg polarity inversion traps (pure SI-SDR is sign-invariant)
    cos = dot.squeeze(-1) / (est_zm.norm(dim=-1) * ref_zm.norm(dim=-1) + eps)
    return sdr_term + 0.5 * F.relu(-cos).mean()


def mr_stft_loss(pred_wav, clean_wav):
    total = 0.0
    for n_fft in (256, 512, 1024):
        hop = n_fft // 4
        win = torch.hann_window(n_fft, device=pred_wav.device)
        p = torch.stft(pred_wav, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        c = torch.stft(clean_wav, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        sc = (c - p).norm(p="fro") / (c.norm(p="fro") + 1e-6)
        mag = F.l1_loss(torch.log1p(p), torch.log1p(c))
        total = total + sc + mag
    return total / 3.0






def tf_loss(pred_wav, pred_ri, clean_wav, model):
    clean_ri = model.stft(clean_wav)
    loss_ri = F.l1_loss(pred_ri, clean_ri)
    loss_mr = mr_stft_loss(pred_wav, clean_wav)
    loss_sdr = si_sdr_loss(pred_wav, clean_wav)
    loss_wav = F.l1_loss(pred_wav, clean_wav)
    return 0.4 * loss_ri + 0.4 * loss_mr + 0.25 * loss_sdr + 0.25 * loss_wav


def seq_loss(bit_logits, gate_logits, y_bit, y_gate):
    loss_gate = F.binary_cross_entropy_with_logits(gate_logits, y_gate)
    active = (y_gate > 0.5).float()
    bce_bit = F.binary_cross_entropy_with_logits(bit_logits, y_bit, reduction="none")
    # Extra weight on bit transitions to sharpen clock recovery at low SNR
    edges = F.pad((y_bit[:, :, 1:] - y_bit[:, :, :-1]).abs(), (1, 0))
    weights = active * (1.0 + 2.0 * edges)
    loss_bit = (bce_bit * weights).sum() / (weights.sum() + 1e-6)
    return loss_bit + 0.5 * loss_gate


def fm_loss(freq_pred, gate_logits, y_freq, y_gate):
    # Mask frequency/slope losses to active carrier frames so pure-noise negatives only train the gate
    active = (y_gate > 0.5).float()
    w_sum = active.sum() + 1e-6
    loss_huber = (F.smooth_l1_loss(freq_pred, y_freq, beta=0.05, reduction="none") * active).sum() / w_sum
    loss_tail = (F.mse_loss(freq_pred, y_freq, reduction="none") * active).sum() / w_sum
    pair_act = active[:, :, 1:] * active[:, :, :-1]
    d_pred = freq_pred[:, :, 1:] - freq_pred[:, :, :-1]
    d_true = y_freq[:, :, 1:] - y_freq[:, :, :-1]
    loss_deriv = (F.l1_loss(d_pred, d_true, reduction="none") * pair_act).sum() / (pair_act.sum() + 1e-6)
    loss_gate = F.binary_cross_entropy_with_logits(gate_logits, y_gate)
    return loss_huber + 0.5 * loss_tail + 0.25 * loss_deriv + 0.2 * loss_gate


def export_onnx(mode: str, model: nn.Module, device: torch.device, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{mode}_v3_heavy.onnx")
    model.eval()

    if mode == "mode_classifier":
        dummy = torch.zeros(1, 1, 128, 128, device=device)
        torch.onnx.export(
            model, dummy, out_path,
            input_names=["spec"], output_names=["logits"],
            opset_version=17, dynamo=False,
        )
    elif MODE_SPECS[mode]["arch"] == "tf":
        class SpecWrap(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
            def forward(self, spec_ri):
                return self.m.forward_spec(spec_ri)
        spec = MODE_SPECS[mode]
        f_bins = spec["n_fft"] // 2 + 1
        t_frames = spec["win_len"] // spec["hop"] + 1
        dummy = torch.zeros(1, 2, f_bins, t_frames, device=device)
        torch.onnx.export(
            SpecWrap(model), dummy, out_path,
            input_names=["spec_ri"], output_names=["denoised_ri"],
            dynamic_axes={"spec_ri": {3: "frames"}, "denoised_ri": {3: "frames"}},
            opset_version=17, dynamo=False,
        )
    else:
        win_len = MODE_SPECS[mode]["win_len"]
        dummy = torch.zeros(1, 3, win_len, device=device)
        torch.onnx.export(
            model, dummy, out_path,
            input_names=["iq_amp"], output_names=["pred", "gate_logits"],
            dynamic_axes={"iq_amp": {2: "samples"}, "pred": {2: "samples"}, "gate_logits": {2: "samples"}},
            opset_version=17, dynamo=False,
        )
    print(f"Exported -> {out_path}")


def train_mode(mode: str, steps: int, batch_size: int, lr: float, device: torch.device, resume: bool):
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = f"checkpoints/{mode}_v3_heavy.pt"

    if mode == "mode_classifier":
        model = HeavyModeClassifier(num_classes=len(CLASSIFIER_MODES)).to(device)
        ds = HeavyClassifierDataset()
    else:
        spec = MODE_SPECS[mode]
        if spec["arch"] == "tf":
            model = HeavyTFDenoiser(n_fft=spec["n_fft"], hop_length=spec["hop"], hidden=48).to(device)
        elif spec["arch"] == "seq":
            model = HeavySeqTracker(in_ch=3, hidden=64).to(device)
        else:
            model = HeavyFMTracker(in_ch=3, hidden=64).to(device)
        ds = HeavyModeDataset(mode, spec["sr"], spec["win_len"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_amp = (device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    start_step = 0
    if resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        exact, n_xfer = _load_state_partial(model, ckpt["model"])
        if exact and "opt" in ckpt:
            try:
                opt.load_state_dict(ckpt["opt"])
            except Exception:
                pass
        # Always refresh LR to requested round peak so fine-tuning doesn't flatline at eta_min
        for pg in opt.param_groups:
            pg["lr"] = lr
            pg["initial_lr"] = lr
        start_step = int(ckpt.get("step", 0))
        note = "exact" if exact else f"partial-head ({n_xfer} tensors)"
        print(f"Resumed {mode} from step {start_step} [{note}] (fresh cosine peak LR={lr:.2e})")

    rem_steps = max(1, steps - start_step)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rem_steps, eta_min=1e-5)

    dl = DataLoader(ds, batch_size=batch_size, num_workers=2)
    it = iter(dl)
    model.train()
    running = 0.0
    log_every = max(10, min(200, rem_steps // 5))

    print(f"=== Training {mode} | steps={start_step}->{steps} (+{rem_steps}) | bs={batch_size} | lr={lr:.2e} ===")
    for step in range(start_step + 1, steps + 1):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            if mode == "mode_classifier":
                spec_x, y = next(it)
                loss = F.cross_entropy(model(spec_x.to(device)), y.to(device))
            elif MODE_SPECS[mode]["arch"] == "tf":
                noisy, clean = next(it)
                pred_wav, pred_ri = model(noisy.to(device))
                loss = tf_loss(pred_wav.float(), pred_ri.float(), clean.to(device).float(), model)
            elif MODE_SPECS[mode]["arch"] == "seq":
                x, y_bit, y_gate = next(it)
                bit_logits, gate_logits = model(x.to(device))
                loss = seq_loss(bit_logits.float(), gate_logits.float(), y_bit.to(device), y_gate.to(device))
            else:
                x, y_freq, y_gate = next(it)
                freq_pred, gate_logits = model(x.to(device))
                loss = fm_loss(freq_pred.float(), gate_logits.float(), y_freq.to(device), y_gate.to(device))

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        running += float(loss.item())

        if (step - start_step) % log_every == 0 or step == steps:
            n_avg = log_every if (step - start_step) % log_every == 0 else max(1, (step - start_step) % log_every)
            print(f"[{mode}-heavy] Step {step:5d}/{steps} | Loss: {running/n_avg:.4f} | LR: {sched.get_last_lr()[0]:.2e}")
            running = 0.0
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, ckpt_path)

    export_onnx(mode, model, device, "exports/heavy")
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    configure_torch_threads()
    _ds, _bl, _ = select_torch_backend("auto")
    print(f"[HEAVY HW] Selected accelerator: {_bl} ({_ds})", flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=[m for m in CLASSIFIER_MODES if m != "noise"] + ["mode_classifier"])
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = select_torch_device("auto")
    for m in args.modes:
        bs = args.batch_size if m != "mode_classifier" else max(4, args.batch_size)
        train_mode(m, args.steps, bs, args.lr, device, args.resume)


if __name__ == "__main__":
    main()
