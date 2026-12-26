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


CLASSIFIER_MODES = list(MODE_SPECS.keys())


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


def synth_clean_waveform(mode: str, win_len: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    if mode == "ifk":
        return make_dominoex_signal(win_len, sr, rng=rng) if rng.random() < 0.5 else make_thor_signal(win_len, sr, rng=rng)
    if mode == "mfsk16":
        return make_mfsk16_signal(win_len, sr, rng=rng)
    if mode == "psk31":
        return make_psk31_signal(win_len, sr, rng=rng)
    if mode == "mt63":
        return make_mt63_signal(win_len, sr, rng=rng)
    if mode == "olivia":
        return make_olivia_signal(win_len, sr, rng=rng)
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
            snr_db = float(rng.uniform(-6.0, 12.0))

            if self.arch == "tf":
                clean = np.asarray(synth_clean_waveform(self.mode, self.win_len, self.sr, rng), dtype=np.float32)
                noisy = simulate_hf_ssb(clean, self.sr, snr_db=snr_db)
                noisy = _add_qrm(noisy, self.sr, t, rng, prob=0.45, exclude_mode=self.mode)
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
                    clean = _synth_afsk(target, self.sr, 1600.0, 1800.0, rng)
                elif self.mode == "vhf1200":
                    target = make_ax25_mark_mask(self.win_len, self.sr, 1200.0, rng)
                    clean = _synth_afsk(target, self.sr, 1200.0, 2200.0, rng)
                elif self.mode == "pkt9600":
                    clean, target = make_packet9600_segment(self.win_len, sr=self.sr, baud=9600.0, rng=rng)
                elif self.mode == "hell":
                    clean, target = make_hell_segment(self.win_len, sr=self.sr, rng=rng)
                else:
                    raise ValueError(self.mode)

                noisy = simulate_hf_ssb(np.asarray(clean, dtype=np.float32), self.sr, snr_db=snr_db)
                noisy = _add_qrm(noisy, self.sr, t, rng, prob=0.30, exclude_mode=self.mode)
                yield (
                    torch.from_numpy(audio_to_iq_features(noisy)),
                    torch.from_numpy(np.asarray(target, dtype=np.float32)[None, :]),
                    torch.ones((1, self.win_len), dtype=torch.float32),
                )
                continue

            if self.arch == "fm":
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
            sr = MODE_SPECS[mode]["sr"]
            snr_db = float(rng.uniform(-4.0, 14.0))

            if MODE_SPECS[mode]["arch"] == "tf":
                clean = synth_clean_waveform(mode, self.win_len, sr, rng)
            elif mode == "cw":
                clean = synth_cw(make_cw_key_mask(self.win_len, sr, rng=rng), sr, rng=rng)
            elif mode == "rtty":
                clean = synth_rtty(make_rtty_mark_mask(self.win_len, sr, rng=rng), sr, rng=rng)
            elif mode == "hf300":
                clean = _synth_afsk(make_ax25_mark_mask(self.win_len, sr, 300.0, rng), sr, 1600.0, 1800.0, rng)
            elif mode == "vhf1200":
                clean = _synth_afsk(make_ax25_mark_mask(self.win_len, sr, 1200.0, rng), sr, 1200.0, 2200.0, rng)
            elif mode == "pkt9600":
                clean, _ = make_packet9600_segment(self.win_len, sr=sr, baud=9600.0, rng=rng)
            elif mode == "hell":
                clean, _ = make_hell_segment(self.win_len, sr=sr, rng=rng)
            elif mode == "sstv":
                clean, _ = make_sstv_martin1_segment(self.win_len, sr, rng, vis_prob=0.25)
            else:
                clean, _ = make_wefax_segment(self.win_len, sr, rng=rng, phasing_prob=0.25)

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
    return -(10.0 * torch.log10(ratio + eps)).mean() / 30.0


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


def si_sdr_loss(est, ref, eps=1e-8):
    est_zm = est - est.mean(dim=-1, keepdim=True)
    ref_zm = ref - ref.mean(dim=-1, keepdim=True)
    dot = (est_zm * ref_zm).sum(dim=-1, keepdim=True)
    proj = dot * ref_zm / (ref_zm.pow(2).sum(dim=-1, keepdim=True) + eps)
    noise = est_zm - proj
    ratio = (proj.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps)
    return -(10.0 * torch.log10(ratio + eps)).mean() / 30.0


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
    # Huber/L2 tail penalty suppresses large >100 Hz WEFAX/SSTV outlier spikes
    loss_huber = F.smooth_l1_loss(freq_pred, y_freq, beta=0.05)
    loss_tail = F.mse_loss(freq_pred, y_freq)
    loss_gate = F.binary_cross_entropy_with_logits(gate_logits, y_gate)
    # Chirp slope preservation
    d_pred = freq_pred[:, :, 1:] - freq_pred[:, :, :-1]
    d_true = y_freq[:, :, 1:] - y_freq[:, :, :-1]
    loss_deriv = F.l1_loss(d_pred, d_true)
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    use_amp = (device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    start_step = 0
    if resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_step = ckpt.get("step", 0)
        print(f"Resumed {mode} from step {start_step}")

    dl = DataLoader(ds, batch_size=batch_size, num_workers=2)
    it = iter(dl)
    model.train()
    running = 0.0
    log_every = max(10, min(200, steps // 5))

    print(f"=== Training {mode} | steps={steps} | bs={batch_size} ===")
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

        if step % log_every == 0 or step == steps:
            print(f"[{mode}-heavy] Step {step:5d}/{steps} | Loss: {running/log_every:.4f} | LR: {sched.get_last_lr()[0]:.2e}")
            running = 0.0
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, ckpt_path)

    export_onnx(mode, model, device, "exports/heavy")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=CLASSIFIER_MODES + ["mode_classifier"])
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for m in args.modes:
        bs = args.batch_size if m != "mode_classifier" else max(4, args.batch_size)
        train_mode(m, args.steps, bs, args.lr, device, args.resume)


if __name__ == "__main__":
    main()
