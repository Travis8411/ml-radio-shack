import argparse
import datetime as dt
import json
import os
import numpy as np
import onnxruntime as ort
from scipy.signal import hilbert

from common.profiles import PROFILES
from modes.packet_afsk import _synth_afsk, apply_fm_qrm_and_doubles, make_ax25_mark_mask

try:
    from sstv_core.channel_sim import simulate_hf_ssb
    from sstv_core.tts_qrm import add_tts_qrm
    HAS_SSTV_CORE = True
except ImportError:
    HAS_SSTV_CORE = False

try:
    from modes.sstv_mode import make_sstv_martin1_segment
    HAS_SSTV_MODE = True
except ImportError:
    HAS_SSTV_MODE = False

try:
    from modes.rtty_mode import make_rtty_mark_mask, synth_rtty
    HAS_RTTY_MODE = True
except ImportError:
    HAS_RTTY_MODE = False

try:
    from modes.psk_mode import make_psk31_signal
    HAS_PSK_MODE = True
except ImportError:
    HAS_PSK_MODE = False

try:
    from modes.cw_mode import make_cw_key_mask, synth_cw
    HAS_CW_MODE = True
except ImportError:
    HAS_CW_MODE = False

try:
    from modes.wefax_mode import make_wefax_segment
    HAS_WEFAX_MODE = True
except ImportError:
    HAS_WEFAX_MODE = False

try:
    from modes.ssb_voice_mode import make_ssb_voice_segment
    HAS_SSB_VOICE_MODE = True
except ImportError:
    HAS_SSB_VOICE_MODE = False

try:
    from modes.olivia_mode import make_olivia_signal
    HAS_OLIVIA_MODE = True
except ImportError:
    HAS_OLIVIA_MODE = False

try:
    from modes.mt63_mode import make_mt63_signal
    HAS_MT63_MODE = True
except ImportError:
    HAS_MT63_MODE = False

try:
    from modes.mfsk_modes import make_dominoex_signal, make_thor_signal, make_mfsk16_signal
    HAS_MFSK_MODES = True
except ImportError:
    HAS_MFSK_MODES = False

try:
    from modes.winlink_mode import make_winlink_signal
    HAS_WINLINK_MODE = True
except ImportError:
    HAS_WINLINK_MODE = False

try:
    from modes.packet9600_mode import make_packet9600_segment
    HAS_PKT9600_MODE = True
except ImportError:
    HAS_PKT9600_MODE = False

try:
    from train_classifier import CLASSES as CLF_CLASSES, ClassifierDataset
    HAS_CLASSIFIER = True
except ImportError:
    HAS_CLASSIFIER = False

PROFILE_MAP = {
    "vhf1200": "VHF/UHF Packet (1200 baud FM)",
    "hf300": "HF Packet (300 baud SSB)",
    "sstv": "SSTV (Multi-Mode HF)",
    "rtty": "RTTY (45.45 baud 170Hz)",
    "psk31": "PSK31 (HF Denoiser)",
    "cw": "CW (Morse OOK)",
    "wefax": "WEFAX (120 LPM HF)",
    "ssb_voice": "SSB Voice (HF Denoiser)",
    "olivia": "Olivia (MFSK Denoiser)",
    "mt63": "MT63 (HF Denoiser)",
    "dominoex": "IFK (DominoEX / THOR)",
    "thor": "IFK (DominoEX / THOR)",
    "mfsk16": "MFSK16 (HF Denoiser)",
    "winlink": "Winlink (HF Denoiser)",
    "pkt9600": "Packet 9600 (G3RUH 48kHz)",
}

ALL_MODES = list(PROFILE_MAP.keys())
HISTORY_FILE = "benchmark_history.jsonl"


def audio_to_iq_features(audio: np.ndarray) -> np.ndarray:
    analytic = hilbert(audio)
    i = np.real(analytic).astype(np.float32)
    q = np.imag(analytic).astype(np.float32)
    amp = np.sqrt(i * i + q * q + 1e-12)
    scale = float(np.percentile(amp, 90)) + 1e-6
    return np.stack([i / scale, q / scale, np.clip(amp / scale, 0.0, 4.0)], axis=0)


def _packet_bit_metrics(pred_prob: np.ndarray, true_mark: np.ndarray, sr: int, baud: float) -> dict:
    pred_bin = (pred_prob > 0.5).astype(np.float32)
    samp_acc = float(np.mean(pred_bin == true_mark))

    spb = sr / baud
    n_bits = int(len(true_mark) / spb)
    centers = np.clip((np.arange(n_bits) * spb + 0.5 * spb).astype(np.int64), 0, len(true_mark) - 1)
    bit_true = true_mark[centers]
    bit_pred = pred_bin[centers]
    bit_err = float(np.mean(bit_true != bit_pred))

    chunk_len = min(64, max(1, n_bits))
    n_chunks = max(1, n_bits // chunk_len)
    ok_chunks = 0
    for c in range(n_chunks):
        s, e = c * chunk_len, (c + 1) * chunk_len
        if e <= len(bit_true) and np.all(bit_true[s:e] == bit_pred[s:e]):
            ok_chunks += 1
    frame_ok = ok_chunks / n_chunks

    return {
        "samp_acc_pct": samp_acc * 100.0,
        "ber": bit_err,
        "chunk_ok_pct": frame_ok * 100.0,
        "chunk_bits": chunk_len,
    }


def _stft_metrics(est: np.ndarray, target: np.ndarray, n_fft: int = 512, hop: int = 128) -> tuple[float, float]:
    """
    Phase- and delay-invariant spectral metrics:
      - lsd_db: Log-Spectral Distance (lower is better; 0 dB = identical magnitude spectrum)
      - spec_snr_db: Magnitude-domain SNR (dB, higher is better)
    """
    eps = 1e-7
    win = np.hanning(n_fft).astype(np.float32)

    def _mag(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)
        if len(x) < n_fft:
            x = np.pad(x, (0, n_fft - len(x)))
        n_frames = 1 + (len(x) - n_fft) // hop
        frames = np.stack([x[i * hop:i * hop + n_fft] * win for i in range(n_frames)], axis=0)
        return np.abs(np.fft.rfft(frames, axis=1))

    m_est = _mag(est)
    m_tgt = _mag(target)
    alpha = float(np.sum(m_est * m_tgt) / (np.sum(m_est * m_est) + eps))
    m_est = m_est * alpha

    log_diff = 20.0 * (np.log10(m_est + eps) - np.log10(m_tgt + eps))
    lsd_db = float(np.mean(np.sqrt(np.mean(log_diff ** 2, axis=1))))

    err = m_est - m_tgt
    spec_snr_db = float(10.0 * np.log10((np.sum(m_tgt ** 2) + eps) / (np.sum(err ** 2) + eps)))
    return lsd_db, spec_snr_db


def run_binary_bench(mode: str, n_trials: int, seed: int) -> dict:
    """Covers vhf1200, hf300, rtty, and cw."""
    profile = PROFILES[PROFILE_MAP[mode]]
    onnx_path = profile.onnx_file
    if not os.path.exists(onnx_path):
        print(f"[{mode}] Skipping: '{onnx_path}' not found.")
        return {}

    if mode == "rtty" and not (HAS_RTTY_MODE and HAS_SSTV_CORE):
        print(f"[{mode}] Skipping: requires modes/rtty_mode.py and sstv_core.")
        return {}
    if mode == "cw" and not (HAS_CW_MODE and HAS_SSTV_CORE):
        print(f"[{mode}] Skipping: requires modes/cw_mode.py and sstv_core.")
        return {}
    if mode == "pkt9600" and not HAS_PKT9600_MODE:
        print(f"[{mode}] Skipping: requires modes/packet9600_mode.py.")
        return {}
    if mode == "hf300" and not HAS_SSTV_CORE:
        print(f"[{mode}] Skipping: requires sstv_core.")
        return {}

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    win_len = profile.block_size + 2 * profile.overlap
    sr = profile.sr
    mark_hz, space_hz, baud = profile.mark_hz, profile.space_hz, profile.baud

    tiers = {
        "easy":   {"double": 0.00, "triple": 0.00, "qrm": 0.15, "snr": (8.0, 16.0),  "off": 10.0, "mp": False},
        "medium": {"double": 0.55, "triple": 0.10, "qrm": 0.65, "snr": (-1.0, 6.0),  "off": 30.0, "mp": True},
        "hard":   {"double": 0.90, "triple": 0.45, "qrm": 0.95, "snr": (-8.0, -1.0), "off": 45.0, "mp": True},
    }
    if mode == "cw":
        tiers["easy"]["snr"] = (4.0, 12.0)
        tiers["medium"]["snr"] = (-4.0, 4.0)
        tiers["hard"]["snr"] = (-10.0, -4.0)

    results = {}
    print(f"\n=== Benchmark: {mode} ({onnx_path}) | {n_trials} trials/tier ===")
    print(f"{'Tier':<8} {'SampAcc':>8} {'BER':>9} {'Chk-OK':>8} {'GateRec':>8} {'NoiseFPR':>9}")
    print("-" * 56)

    for tier_name, cfg in tiers.items():
        rng = np.random.default_rng(seed + hash(tier_name) % 1000)
        samp_accs, bers, chunks, gate_recs, noise_fprs = [], [], [], [], []
        chunk_bits = 64

        for _ in range(n_trials):
            if mode == "pkt9600":
                clean, mark_mask = make_packet9600_segment(win_len, sr, baud, rng)
            elif mode == "rtty":
                mark_mask = make_rtty_mark_mask(win_len, sr, baud, rng)
                clean = synth_rtty(mark_mask, sr, mark_hz, space_hz, rng)
            elif mode == "cw":
                mark_mask = make_cw_key_mask(win_len, sr, rng=rng)
                clean = synth_cw(mark_mask, sr, rng=rng)
            else:
                mark_mask = make_ax25_mark_mask(win_len, sr, baud, rng)
                clean = _synth_afsk(mark_mask, sr, mark_hz, space_hz, rng)

            if mode == "pkt9600":
                snr_db = float(rng.uniform(*cfg["snr"]))
                sig_rms = float(np.sqrt(np.mean(clean * clean) + 1e-12))
                noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
                noisy = clean + rng.normal(0.0, noise_rms, size=win_len).astype(np.float32)
            elif mode == "vhf1200":
                noisy = apply_fm_qrm_and_doubles(
                    clean, sr, mark_hz, space_hz, baud, rng,
                    double_prob=cfg["double"],
                    triple_prob=cfg["triple"],
                    qrm_prob=cfg["qrm"],
                    use_rf_capture=True,
                    rf_capture_prob=0.80,
                )
            else:
                noisy = simulate_hf_ssb(
                    clean, sr=sr, snr_db=float(rng.uniform(*cfg["snr"])),
                    freq_offset_hz=float(rng.uniform(-cfg["off"], cfg["off"])),
                    multipath=cfg["mp"], add_if_filter=True, add_agc=True,
                    add_qrm=(tier_name != "easy"),
                )
                if tier_name != "easy":
                    sir = (2.0, 10.0) if tier_name == "medium" else (-4.0, 3.0)
                    noisy = add_tts_qrm(noisy, sr=sr, sir_db_range=sir, severity_range=(0.4, 1.0))

            iq = audio_to_iq_features(noisy)[None, :, :]
            ml, gl = sess.run(None, {"iq_amp": iq})
            sl = slice(profile.overlap, profile.overlap + profile.block_size)
            p_mark = 1.0 / (1.0 + np.exp(-ml[0, 0, sl]))
            p_gate = 1.0 / (1.0 + np.exp(-gl[0, 0, sl]))

            m = _packet_bit_metrics(p_mark, mark_mask[sl], sr, baud)
            chunk_bits = int(m["chunk_bits"])
            samp_accs.append(m["samp_acc_pct"])
            bers.append(m["ber"])
            chunks.append(m["chunk_ok_pct"])
            gate_recs.append(float(np.mean(p_gate > 0.5)) * 100.0)

        for _ in range(max(4, n_trials // 4)):
            noise_only = rng.normal(0.0, 0.25, size=win_len).astype(np.float32)
            iq_n = audio_to_iq_features(noise_only)[None, :, :]
            _, gl_n = sess.run(None, {"iq_amp": iq_n})
            p_gate_n = 1.0 / (1.0 + np.exp(-gl_n[0, 0, profile.overlap:profile.overlap + profile.block_size]))
            noise_fprs.append(float(np.mean(p_gate_n > 0.5)) * 100.0)

        row = {
            "samp_acc_pct": round(float(np.mean(samp_accs)), 2),
            "ber": round(float(np.mean(bers)), 5),
            "chunk_ok_pct": round(float(np.mean(chunks)), 2),
            "chunk_bits": chunk_bits,
            "gate_recall_pct": round(float(np.mean(gate_recs)), 2),
            "noise_fpr_pct": round(float(np.mean(noise_fprs)), 2),
        }
        results[tier_name] = row
        print(
            f"{tier_name:<8} {row['samp_acc_pct']:>7.2f}% {row['ber']:>9.5f} "
            f"{row['chunk_ok_pct']:>7.2f}% {row['gate_recall_pct']:>7.2f}% {row['noise_fpr_pct']:>8.2f}%"
        )

    return results


def run_fm_track_bench(mode: str, n_trials: int, seed: int) -> dict:
    """Covers sstv and wefax."""
    if not HAS_SSTV_CORE:
        print(f"[{mode}] Skipping: requires sstv_core.")
        return {}
    if mode == "sstv" and not HAS_SSTV_MODE:
        print(f"[{mode}] Skipping: requires modes/sstv_mode.py.")
        return {}
    if mode == "wefax" and not HAS_WEFAX_MODE:
        print(f"[{mode}] Skipping: requires modes/wefax_mode.py.")
        return {}

    profile = PROFILES[PROFILE_MAP[mode]]
    onnx_path = profile.onnx_file
    if not os.path.exists(onnx_path):
        print(f"[{mode}] Skipping: '{onnx_path}' not found.")
        return {}

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    win_len = profile.block_size + 2 * profile.overlap
    sr = profile.sr
    span = profile.freq_max - profile.freq_min
    sync_lo, sync_hi = (1100.0, 1320.0) if mode == "sstv" else (1450.0, 1550.0)

    tiers = {
        "easy":   {"snr": (10.0, 18.0), "off": 5.0,  "mp": False, "qrm": False},
        "medium": {"snr": (0.0, 8.0),   "off": 20.0, "mp": True,  "qrm": True},
        "hard":   {"snr": (-6.0, 1.0),  "off": 35.0, "mp": True,  "qrm": True},
    }

    results = {}
    print(f"\n=== Benchmark: {mode} ({onnx_path}) | {n_trials} trials/tier ===")
    print(f"{'Tier':<8} {'MedErr':>9} {'p90Err':>9} {'SyncErr':>9} {'<=35Hz':>8} {'GateRec':>8}")
    print("-" * 58)

    for tier_name, cfg in tiers.items():
        rng = np.random.default_rng(seed + hash(tier_name) % 1000)
        med_errs, p90_errs, sync_errs, pass35, gate_recs = [], [], [], [], []

        for _ in range(n_trials):
            if mode == "sstv":
                clean, true_hz = make_sstv_martin1_segment(win_len, sr, rng, vis_prob=0.5)
            else:
                clean, true_hz = make_wefax_segment(win_len, sr, rng, phasing_prob=0.25)

            noisy = simulate_hf_ssb(
                clean, sr=sr, snr_db=float(rng.uniform(*cfg["snr"])),
                freq_offset_hz=float(rng.uniform(-cfg["off"], cfg["off"])),
                multipath=cfg["mp"], add_if_filter=True, add_agc=True, add_qrm=cfg["qrm"],
            )
            if cfg["qrm"]:
                sir = (2.0, 10.0) if tier_name == "medium" else (-4.0, 2.0)
                noisy = add_tts_qrm(noisy, sr=sr, sir_db_range=sir, severity_range=(0.5, 1.0))

            iq = audio_to_iq_features(noisy)[None, :, :]
            fn, gl = sess.run(None, {"iq_amp": iq})
            sl = slice(profile.overlap, profile.overlap + profile.block_size)
            pred_hz = fn[0, 0, sl] * span + profile.freq_min
            p_gate = 1.0 / (1.0 + np.exp(-gl[0, 0, sl]))
            t_hz = true_hz[sl]

            err = np.abs(pred_hz - t_hz)
            med_errs.append(float(np.median(err)))
            p90_errs.append(float(np.percentile(err, 90)))
            pass35.append(float(np.mean(err <= 35.0)) * 100.0)
            gate_recs.append(float(np.mean(p_gate > 0.5)) * 100.0)

            sync_mask = (t_hz >= sync_lo) & (t_hz <= sync_hi)
            if np.any(sync_mask):
                sync_errs.append(float(np.median(err[sync_mask])))

        row = {
            "med_err_hz": round(float(np.mean(med_errs)), 2),
            "p90_err_hz": round(float(np.mean(p90_errs)), 2),
            "sync_err_hz": round(float(np.mean(sync_errs)), 2) if sync_errs else -1.0,
            "within_35hz_pct": round(float(np.mean(pass35)), 2),
            "gate_recall_pct": round(float(np.mean(gate_recs)), 2),
        }
        results[tier_name] = row
        print(
            f"{tier_name:<8} {row['med_err_hz']:>7.1f}Hz {row['p90_err_hz']:>7.1f}Hz "
            f"{row['sync_err_hz']:>7.1f}Hz {row['within_35hz_pct']:>7.2f}% {row['gate_recall_pct']:>7.2f}%"
        )

    return results


def run_waveform_bench(mode: str, n_trials: int, seed: int) -> dict:
    """Covers psk31, olivia, ssb_voice, mt63, dominoex, thor, mfsk16, and winlink."""
    if not HAS_SSTV_CORE:
        print(f"[{mode}] Skipping: requires sstv_core.")
        return {}
    if mode == "psk31" and not HAS_PSK_MODE:
        print(f"[{mode}] Skipping: requires modes/psk_mode.py.")
        return {}
    if mode == "olivia" and not HAS_OLIVIA_MODE:
        print(f"[{mode}] Skipping: requires modes/olivia_mode.py.")
        return {}
    if mode == "ssb_voice" and not HAS_SSB_VOICE_MODE:
        print(f"[{mode}] Skipping: requires modes/ssb_voice_mode.py.")
        return {}
    if mode == "mt63" and not HAS_MT63_MODE:
        print(f"[{mode}] Skipping: requires modes/mt63_mode.py.")
        return {}
    if mode in ("dominoex", "mfsk16") and not HAS_MFSK_MODES:
        print(f"[{mode}] Skipping: requires modes/mfsk_modes.py.")
        return {}
    if mode == "winlink" and not HAS_WINLINK_MODE:
        print(f"[{mode}] Skipping: requires modes/winlink_mode.py.")
        return {}

    profile = PROFILES[PROFILE_MAP[mode]]
    onnx_path = profile.onnx_file
    if not os.path.exists(onnx_path):
        print(f"[{mode}] Skipping: '{onnx_path}' not found.")
        return {}

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    win_len = profile.block_size + 2 * profile.overlap
    sr = profile.sr

    if mode in ("olivia", "dominoex", "mfsk16"):
        tiers = {
            "easy":   {"snr": (4.0, 12.0),   "off": 5.0,  "mp": False, "qrm": False},
            "medium": {"snr": (-4.0, 3.0),   "off": 15.0, "mp": True,  "qrm": True},
            "hard":   {"snr": (-12.0, -4.0), "off": 30.0, "mp": True,  "qrm": True},
        }
    elif mode in ("ssb_voice", "winlink", "mt63"):
        tiers = {
            "easy":   {"snr": (8.0, 16.0),   "off": 5.0,  "mp": False, "qrm": False},
            "medium": {"snr": (0.0, 7.0),    "off": 15.0, "mp": True,  "qrm": True},
            "hard":   {"snr": (-6.0, 0.0),   "off": 25.0, "mp": True,  "qrm": True},
        }
    else:  # psk31
        tiers = {
            "easy":   {"snr": (6.0, 14.0),   "off": 5.0,  "mp": False, "qrm": False},
            "medium": {"snr": (-3.0, 4.0),   "off": 15.0, "mp": True,  "qrm": True},
            "hard":   {"snr": (-10.0, -3.0), "off": 30.0, "mp": True,  "qrm": True},
        }

    results = {}
    print(f"\n=== Benchmark: {mode} ({onnx_path}) | {n_trials} trials/tier ===")
    print(f"{'Tier':<8} {'InLSD':>8} {'OutLSD':>8} {'DeltaLSD':>10} {'InSpSNR':>9} {'OutSpSNR':>9}")
    print("-" * 58)

    for tier_name, cfg in tiers.items():
        rng = np.random.default_rng(seed + hash(tier_name) % 1000)
        in_lsds, out_lsds, d_lsds, in_ssnr, out_ssnr = [], [], [], [], []

        for _ in range(n_trials):
            if mode == "olivia":
                clean = make_olivia_signal(win_len, sr, rng=rng)
            elif mode == "ssb_voice":
                clean = make_ssb_voice_segment(win_len, sr, rng=rng)
            elif mode == "mt63":
                clean = make_mt63_signal(win_len, sr, rng=rng)
            elif mode == "dominoex":
                clean = make_dominoex_signal(win_len, sr, rng=rng)
            elif mode == "thor":
                clean = make_thor_signal(win_len, sr, rng=rng)
            elif mode == "mfsk16":
                clean = make_mfsk16_signal(win_len, sr, rng=rng)
            elif mode == "winlink":
                clean = make_winlink_signal(win_len, sr, rng=rng)
            else:
                clean = make_psk31_signal(win_len, sr, rng=rng)

            noisy = simulate_hf_ssb(
                clean, sr=sr, snr_db=float(rng.uniform(*cfg["snr"])),
                freq_offset_hz=float(rng.uniform(-cfg["off"], cfg["off"])),
                multipath=cfg["mp"], add_if_filter=True, add_agc=True, add_qrm=cfg["qrm"],
            )
            if cfg["qrm"]:
                sir = (2.0, 10.0) if tier_name == "medium" else (-4.0, 2.0)
                noisy = add_tts_qrm(noisy, sr=sr, sir_db_range=sir, severity_range=(0.5, 1.0))

            scale = float(np.sqrt(np.mean(noisy * noisy) + 1e-12)) + 1e-6
            inp = (noisy / (3.0 * scale)).astype(np.float32)[None, None, :]
            pred = sess.run(None, {in_name: inp})[0][0, 0, :]

            sl = slice(profile.overlap, profile.overlap + profile.block_size)
            c_sl, n_sl, p_sl = clean[sl], noisy[sl], pred[sl]

            in_l, in_s = _stft_metrics(n_sl, c_sl)
            out_l, out_s = _stft_metrics(p_sl, c_sl)

            in_lsds.append(in_l)
            out_lsds.append(out_l)
            d_lsds.append(in_l - out_l)
            in_ssnr.append(in_s)
            out_ssnr.append(out_s)

        row = {
            "in_lsd_db": round(float(np.mean(in_lsds)), 2),
            "out_lsd_db": round(float(np.mean(out_lsds)), 2),
            "delta_lsd_db": round(float(np.mean(d_lsds)), 2),
            "in_spec_snr_db": round(float(np.mean(in_ssnr)), 2),
            "out_spec_snr_db": round(float(np.mean(out_ssnr)), 2),
        }
        results[tier_name] = row
        print(
            f"{tier_name:<8} {row['in_lsd_db']:>6.2f}dB {row['out_lsd_db']:>6.2f}dB "
            f"{row['delta_lsd_db']:>+8.2f}dB {row['in_spec_snr_db']:>7.2f}dB {row['out_spec_snr_db']:>7.2f}dB"
        )

    return results



def run_classifier_bench(n_trials: int = 200, onnx_path: str = "mode_classifier_v1.onnx") -> dict:
    if not HAS_CLASSIFIER:
        print("[classifier] Skipping: requires train_classifier.py.")
        return {}
    if not os.path.exists(onnx_path):
        print(f"[classifier] Skipping: '{onnx_path}' not found.")
        return {}

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ds = ClassifierDataset()
    it = iter(ds)

    correct = 0
    per_class_ok = {c: 0 for c in CLF_CLASSES}
    per_class_tot = {c: 0 for c in CLF_CLASSES}

    print(f"\n=== Benchmark: classifier ({onnx_path}) | {n_trials} samples ===")
    for _ in range(n_trials):
        spec, label = next(it)
        inp = spec.numpy()[None, :, :, :]
        logits = sess.run(None, {"spec": inp})[0][0]
        pred = int(np.argmax(logits))
        true = int(label)
        cname = CLF_CLASSES[true]
        per_class_tot[cname] += 1
        if pred == true:
            correct += 1
            per_class_ok[cname] += 1

    acc = 100.0 * correct / max(1, n_trials)
    print(f"Overall Accuracy: {acc:.2f}% ({correct}/{n_trials})")
    print(f"{'Class':<12} {'Acc':>8} {'Count':>7}")
    print("-" * 30)
    per_class_pct = {}
    for c in CLF_CLASSES:
        tot = per_class_tot[c]
        if tot > 0:
            cp = 100.0 * per_class_ok[c] / tot
            per_class_pct[c] = round(cp, 2)
            print(f"{c:<12} {cp:>7.1f}% {tot:>7d}")

    return {"overall_acc_pct": round(acc, 2), "samples": n_trials, "per_class_pct": per_class_pct}


def main():
    ap = argparse.ArgumentParser(description="Benchmark all 14 12kHz ML-radio-prefilter ONNX models (easy/medium/hard)")
    ap.add_argument("--modes", nargs="+", choices=ALL_MODES + ["classifier"], default=ALL_MODES)
    ap.add_argument("--trials", type=int, default=50, help="Number of seeded trials per tier")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tag", default="", help="Optional label for this run in benchmark_history.jsonl")
    args = ap.parse_args()

    summary = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "tag": args.tag,
        "trials_per_tier": args.trials,
        "seed": args.seed,
        "modes": {},
    }

    for mode in args.modes:
        if mode == "classifier":
            res = run_classifier_bench(n_trials=max(100, args.trials * 4))
        elif mode in ("vhf1200", "hf300", "rtty", "cw", "pkt9600"):
            res = run_binary_bench(mode, args.trials, args.seed)
        elif mode in ("sstv", "wefax"):
            res = run_fm_track_bench(mode, args.trials, args.seed)
        else:
            res = run_waveform_bench(mode, args.trials, args.seed)
        if res:
            summary["modes"][mode] = res

    if summary["modes"]:
        with open(HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")
        print(f"\nSaved benchmark results to {HISTORY_FILE}")


if __name__ == "__main__":
    main()
