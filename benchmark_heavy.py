# Copyright (C) 2026 Travis Rodriguez
# SPDX-License-Identifier: GPL-3.0-or-later
from modes.hell_mode import make_hell_segment
from modes.dv_digital_mode import make_dmr_signal, make_p25_signal, make_m17_signal
from shack.hw_accel import create_accelerated_ort_session
from modes.jt_q65_freedv_mode import make_jt65_signal, make_q65_signal, make_freedv_signal
from modes.ft_js8_mode import make_ft8_js8_signal, make_ft4_ft2_signal
from modes.wspr_msk_mode import make_wspr_signal, make_msk144_signal
import argparse
import os
import numpy as np
import onnxruntime as ort
from scipy.signal import stft as sp_stft, istft as sp_istft

from train_heavy_all import MODE_SPECS, CLASSIFIER_MODES, synth_clean_waveform
from sstv_core.channel_sim import simulate_hf_ssb
from modes.cw_mode import make_cw_key_mask, synth_cw
from modes.rtty_mode import make_rtty_mark_mask, synth_rtty
from modes.packet_afsk import make_ax25_mark_mask, _synth_afsk
from modes.packet9600_mode import make_packet9600_segment
from modes.sstv_mode import make_sstv_martin1_segment
from modes.wefax_mode import make_wefax_segment
from modes.train_packet import audio_to_iq_features

TIERS = {
    "easy":   (8.0, 14.0),
    "medium": (2.0, 6.0),
    "hard":   (-5.0, 1.0),
}


def bench_tf(mode: str, sess: ort.InferenceSession, trials: int):
    spec = MODE_SPECS[mode]
    n_fft, hop, sr, win_len = spec["n_fft"], spec["hop"], spec["sr"], spec["win_len"]
    rng = np.random.default_rng(123)
    print(f"\n=== Heavy TF: {mode} ({trials} trials/tier) ===")
    print(f"{'Tier':<8} {'InSNR':>8} {'OutSNR':>8} {'Gain':>8}")
    for tier, (lo, hi) in TIERS.items():
        in_snrs, out_snrs = [], []
        for _ in range(trials):
            clean = np.asarray(synth_clean_waveform(mode, win_len, sr, rng), dtype=np.float32)
            noisy = simulate_hf_ssb(clean, sr, snr_db=float(rng.uniform(lo, hi)))
            win_scale = float(np.sum(np.hanning(n_fft)))
            _, _, Z = sp_stft(noisy, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
            x_ri = (np.stack([Z.real, Z.imag], axis=0)[None, ...] * win_scale).astype(np.float32)
            y_ri = sess.run(None, {"spec_ri": x_ri})[0][0] / win_scale
            _, out_wav = sp_istft(y_ri[0] + 1j * y_ri[1], fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
            out_wav = out_wav[:win_len]
            in_snr = 10.0 * np.log10((np.mean(clean ** 2) + 1e-12) / (np.mean((noisy - clean) ** 2) + 1e-12))
            out_snr = 10.0 * np.log10((np.mean(clean ** 2) + 1e-12) / (np.mean((out_wav - clean) ** 2) + 1e-12))
            in_snrs.append(in_snr)
            out_snrs.append(out_snr)
        print(f"{tier:<8} {np.mean(in_snrs):>7.2f}d {np.mean(out_snrs):>7.2f}d {np.mean(out_snrs)-np.mean(in_snrs):>+7.2f}d")


def bench_seq(mode: str, sess: ort.InferenceSession, trials: int):
    spec = MODE_SPECS[mode]
    sr, win_len = spec["sr"], spec["win_len"]
    rng = np.random.default_rng(123)
    print(f"\n=== Heavy Seq: {mode} ({trials} trials/tier) ===")
    print(f"{'Tier':<8} {'SampAcc':>9} {'GateRec':>9} {'NoiseFPR':>9}")
    for tier, (lo, hi) in TIERS.items():
        accs, g_rec, n_fpr = [], [], []
        for _ in range(trials):
            if mode == "cw":
                y = make_cw_key_mask(win_len, sr, rng=rng); clean = synth_cw(y, sr, rng=rng)
            elif mode == "rtty":
                y = make_rtty_mark_mask(win_len, sr, rng=rng); clean = synth_rtty(y, sr, rng=rng)
            elif mode == "hf300":
                y = make_ax25_mark_mask(win_len, sr, 300.0, rng); clean = _synth_afsk(y, sr, 1600.0, 1800.0, rng)
            elif mode == "vhf1200":
                y = make_ax25_mark_mask(win_len, sr, 1200.0, rng); clean = _synth_afsk(y, sr, 1200.0, 2200.0, rng)
            elif mode == "hell":
                clean, y = make_hell_segment(win_len, sr=sr, rng=rng)
            elif mode == "pkt9600":
                clean, y = make_packet9600_segment(win_len, sr=sr, baud=9600.0, rng=rng)
            elif mode == "dmr":
                clean = make_dmr_signal(win_len, sr=sr, rng=rng); y = (np.abs(clean) > 0.15).astype(np.float32)
            elif mode == "p25":
                clean = make_p25_signal(win_len, sr=sr, rng=rng); y = (np.abs(clean) > 0.15).astype(np.float32)
            elif mode == "m17":
                clean = make_m17_signal(win_len, sr=sr, rng=rng); y = (np.abs(clean) > 0.15).astype(np.float32)
            else:
                raise ValueError(f"bench_seq: unsupported mode {mode!r}")
            snr = float(rng.uniform(lo, hi))
            noisy = simulate_hf_ssb(np.asarray(clean, dtype=np.float32), sr, snr_db=snr)
            pred, gate = sess.run(None, {"iq_amp": audio_to_iq_features(noisy)[None, ...]})
            accs.append(((pred[0, 0] > 0.0) == (y > 0.5)).mean())
            g_rec.append((gate[0, 0] > 0.0).mean())

            noise = simulate_hf_ssb(np.zeros(win_len, dtype=np.float32), sr, snr_db=snr)
            _, ng = sess.run(None, {"iq_amp": audio_to_iq_features(noise)[None, ...]})
            n_fpr.append((ng[0, 0] > 0.0).mean())
        print(f"{tier:<8} {np.mean(accs)*100:>8.2f}% {np.mean(g_rec)*100:>8.2f}% {np.mean(n_fpr)*100:>8.2f}%")


def bench_fm(mode: str, sess: ort.InferenceSession, trials: int):
    spec = MODE_SPECS[mode]
    sr, win_len = spec["sr"], spec["win_len"]
    rng = np.random.default_rng(123)
    print(f"\n=== Heavy FM: {mode} ({trials} trials/tier) ===")
    print(f"{'Tier':<8} {'MedErrHz':>9} {'p90ErrHz':>9} {'<=35Hz':>9}")
    for tier, (lo, hi) in TIERS.items():
        errs = []
        for _ in range(trials):
            if mode == "sstv":
                clean, f_true = make_sstv_martin1_segment(win_len, sr, rng, vis_prob=0.25)
            else:
                clean, f_true = make_wefax_segment(win_len, sr, rng=rng, phasing_prob=0.25)
            noisy = simulate_hf_ssb(np.asarray(clean, dtype=np.float32), sr, snr_db=float(rng.uniform(lo, hi)))
            pred, _ = sess.run(None, {"iq_amp": audio_to_iq_features(noisy)[None, ...]})
            f_pred = pred[0, 0] * 800.0 + 1900.0
            errs.append(np.abs(f_pred - f_true))
        errs = np.concatenate(errs)
        print(f"{tier:<8} {np.median(errs):>8.1f}  {np.percentile(errs, 90):>8.1f}  {(errs <= 35.0).mean()*100:>8.2f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=[m for m in CLASSIFIER_MODES if m != "noise"])
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()

    for m in args.modes:
        path = f"exports/heavy/{m}_v3_heavy.onnx"
        if not os.path.exists(path):
            print(f"[SKIP] {path} not found yet.")
            continue
        sess = create_accelerated_ort_session(path)[0]
        arch = MODE_SPECS[m]["arch"]
        if arch == "tf":
            bench_tf(m, sess, args.trials)
        elif arch == "seq":
            bench_seq(m, sess, args.trials)
        else:
            bench_fm(m, sess, args.trials)


if __name__ == "__main__":
    main()
