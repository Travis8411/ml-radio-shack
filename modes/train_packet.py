import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from scipy.signal import hilbert

from modes.model_afsk import AFSKPreFilterNet
from modes.packet_afsk import _synth_afsk, apply_fm_qrm_and_doubles, make_ax25_mark_mask
from sstv_core.channel_sim import make_bandlimited_noise, simulate_hf_ssb
from sstv_core.tts_qrm import add_tts_qrm


def audio_to_iq_features(audio: np.ndarray) -> np.ndarray:
    analytic = hilbert(audio)
    i = np.real(analytic).astype(np.float32)
    q = np.imag(analytic).astype(np.float32)
    amp = np.sqrt(i * i + q * q + 1e-12)
    scale = float(np.percentile(amp, 90)) + 1e-6
    return np.stack([i / scale, q / scale, np.clip(amp / scale, 0.0, 4.0)], axis=0)


class PacketDataset(IterableDataset):
    def __init__(self, mode: str, sr: int = 12000, win_len: int = 4096):
        self.mode = mode
        self.sr = sr
        self.win_len = win_len
        if mode == "hf300":
            self.mark_hz, self.space_hz, self.baud = 1600.0, 1800.0, 300.0
        else:
            self.mark_hz, self.space_hz, self.baud = 1200.0, 2200.0, 1200.0

    def __iter__(self):
        rng = np.random.default_rng()
        while True:
            # 18% pure noise / QRM-only negative examples (teaches gate to mute squelch tails & idle QRM)
            if rng.random() < 0.18:
                noisy = make_bandlimited_noise(self.win_len, self.sr)
                if rng.random() < 0.60:
                    noisy = add_tts_qrm(noisy, sr=self.sr, sir_db_range=(-4.0, 8.0), severity_range=(0.3, 1.0))
                if self.mode == "vhf1200" and rng.random() < 0.60:
                    noisy = apply_fm_qrm_and_doubles(
                        np.zeros(self.win_len, dtype=np.float32),
                        self.sr, self.mark_hz, self.space_hz, self.baud, rng,
                        double_prob=0.0, qrm_prob=0.95,
                    )
                yield (
                    torch.from_numpy(audio_to_iq_features(noisy)),
                    torch.zeros((1, self.win_len), dtype=torch.float32),
                    torch.zeros((1, self.win_len), dtype=torch.float32),
                )
                continue

            mark_mask = make_ax25_mark_mask(self.win_len, self.sr, self.baud, rng)
            clean = _synth_afsk(mark_mask, self.sr, self.mark_hz, self.space_hz, rng)

            if self.mode == "hf300":
                noisy = simulate_hf_ssb(
                    clean,
                    sr=self.sr,
                    snr_db=float(rng.uniform(-4.0, 18.0)),
                    freq_offset_hz=float(rng.uniform(-45.0, 45.0)),
                    multipath=(rng.random() < 0.85),
                    add_if_filter=True,
                    add_agc=True,
                    add_qrm=True,
                )
                if rng.random() < 0.50:
                    noisy = add_tts_qrm(noisy, sr=self.sr, sir_db_range=(-2.0, 10.0), severity_range=(0.2, 1.0))
            else:
                noisy = apply_fm_qrm_and_doubles(
                    clean,
                    self.sr,
                    self.mark_hz,
                    self.space_hz,
                    self.baud,
                    rng,
                    double_prob=0.70,
                    triple_prob=0.25,
                    qrm_prob=0.80,
                )

            yield (
                torch.from_numpy(audio_to_iq_features(noisy)),
                torch.from_numpy(mark_mask[None, :]),
                torch.ones((1, self.win_len), dtype=torch.float32),
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hf300", "vhf1200"], required=True)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--base-ch", type=int, default=48)
    args = ap.parse_args()

    win_len = 8192 if args.mode == "hf300" else 4096
    out_pt = f"packet_{args.mode}_best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    if use_amp:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    model = AFSKPreFilterNet(in_ch=3, base_ch=args.base_ch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=use_amp)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    loader = DataLoader(
        PacketDataset(args.mode, sr=12000, win_len=win_len),
        batch_size=args.batch_size,
        num_workers=8,
        prefetch_factor=4,
        pin_memory=use_amp,
        persistent_workers=True,
    )
    it = iter(loader)
    t0 = time.perf_counter()

    print(f"Training {args.mode} (win_len={win_len}, steps={args.steps}, bs={args.batch_size})", flush=True)
    for step in range(1, args.steps + 1):
        x, y_mark, y_gate = next(it)
        x = x.to(device, non_blocking=True)
        y_mark = y_mark.to(device, non_blocking=True)
        y_gate = y_gate.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            m_logit, g_logit = model(x)
            mask = (y_gate > 0.5).float()

            # Masked BCE on mark/space tone
            loss_mark = (bce(m_logit, y_mark) * mask).sum() / (mask.sum() + 1e-6)

            # Bit-edge preservation loss (keeps 0.833 ms / 3.33 ms transitions crisp)
            p_mark = torch.sigmoid(m_logit)
            diff_true = torch.abs(y_mark[:, :, 1:] - y_mark[:, :, :-1])
            diff_pred = torch.abs(p_mark[:, :, 1:] - p_mark[:, :, :-1])
            loss_edge = (F.smooth_l1_loss(diff_pred, diff_true, reduction="none") * mask[:, :, 1:]).sum() / (
                mask[:, :, 1:].sum() + 1e-6
            )

            loss_gate = bce(g_logit, y_gate).mean()
            loss = (1.5 * loss_mark) + (2.0 * loss_edge) + (0.25 * loss_gate)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % 500 == 0:
            dt = max(time.perf_counter() - t0, 1e-6)
            sps = (500 * args.batch_size) / dt
            t0 = time.perf_counter()
            with torch.no_grad():
                pred_bin = (torch.sigmoid(m_logit) > 0.5).float()
                acc = (((pred_bin == y_mark).float() * mask).sum() / (mask.sum() + 1e-6)).item() * 100.0
            print(
                f"Step {step:6d}/{args.steps} | {sps:6.1f} samp/s | "
                f"Mark/Space Acc: {acc:5.2f}% | Gate Loss: {loss_gate.item():.4f} | "
                f"LR: {sched.get_last_lr()[0]:.2e}",
                flush=True,
            )
            torch.save(model.state_dict(), out_pt)

    print(f"Saved final weights to {out_pt}", flush=True)


if __name__ == "__main__":
    main()
