import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader

from modes.mfsk_modes import make_dominoex_signal, make_thor_signal
from sstv_core.channel_sim import simulate_hf_ssb


class HeavyTFDenoiser(nn.Module):
    """Non-causal Complex STFT dual-path denoiser for shack/competition 'heavy' tier."""

    def __init__(self, n_fft=512, hop_length=128, hidden=48, num_layers=2):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))

        # Input: [B, 2 (real, imag), F, T]
        self.in_conv = nn.Sequential(
            nn.Conv2d(2, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )

        # Dual-path: alternating Frequency-BiGRU (tone grid / notch) & Time-BiGRU (lookahead)
        self.freq_rnns = nn.ModuleList([
            nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
            for _ in range(num_layers)
        ])
        self.time_rnns = nn.ModuleList([
            nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
            for _ in range(num_layers)
        ])
        self.norms_f = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])
        self.norms_t = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])

        # Output: Complex Ratio Mask (bounded via tanh)
        self.out_conv = nn.Sequential(
            nn.Conv2d(hidden, hidden // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden // 2, 2, kernel_size=1),
        )

    def stft(self, x):
        # x: [B, T_wav] -> [B, 2, F, T]
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            return_complex=True,
        )
        return torch.stack([spec.real, spec.imag], dim=1)

    def istft(self, spec_ri, length):
        # spec_ri: [B, 2, F, T] -> [B, T_wav]
        spec_c = torch.complex(spec_ri[:, 0], spec_ri[:, 1])
        return torch.istft(
            spec_c,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            length=length,
        )

    def forward_spec(self, x_ri):
        h = self.in_conv(x_ri)  # [B, C, F, T]
        B, C, F_bins, T_frames = h.shape

        for f_rnn, t_rnn, nf, nt in zip(
            self.freq_rnns, self.time_rnns, self.norms_f, self.norms_t
        ):
            hf = h.permute(0, 3, 2, 1).reshape(B * T_frames, F_bins, C)
            hf_out, _ = f_rnn(hf)
            h = h + nf(hf_out).reshape(B, T_frames, F_bins, C).permute(0, 3, 2, 1)

            ht = h.permute(0, 2, 3, 1).reshape(B * F_bins, T_frames, C)
            ht_out, _ = t_rnn(ht)
            h = h + nt(ht_out).reshape(B, F_bins, T_frames, C).permute(0, 3, 1, 2)

        mask = torch.tanh(self.out_conv(h)) * 2.0
        mr, mi = mask[:, 0], mask[:, 1]
        xr, xi = x_ri[:, 0], x_ri[:, 1]
        yr = xr * mr - xi * mi
        yi = xr * mi + xi * mr
        return torch.stack([yr, yi], dim=1)

    def forward(self, wav):
        B, T_wav = wav.shape
        x_ri = self.stft(wav)  # [B, 2, F, T]
        h = self.in_conv(x_ri)  # [B, C, F, T]
        _, C, F_bins, T_frames = h.shape

        for f_rnn, t_rnn, nf, nt in zip(
            self.freq_rnns, self.time_rnns, self.norms_f, self.norms_t
        ):
            # Frequency pass (notches out QRM, locks onto tone combs)
            hf = h.permute(0, 3, 2, 1).reshape(B * T_frames, F_bins, C)
            hf_out, _ = f_rnn(hf)
            h = h + nf(hf_out).reshape(B, T_frames, F_bins, C).permute(0, 3, 2, 1)

            # Time pass (non-causal lookahead across entire buffer)
            ht = h.permute(0, 2, 3, 1).reshape(B * F_bins, T_frames, C)
            ht_out, _ = t_rnn(ht)
            h = h + nt(ht_out).reshape(B, F_bins, T_frames, C).permute(0, 3, 1, 2)

        mask = torch.tanh(self.out_conv(h)) * 2.0  # bounded CRM [-2, 2]
        mr, mi = mask[:, 0], mask[:, 1]
        xr, xi = x_ri[:, 0], x_ri[:, 1]

        # Complex multiplication: (xr + j*xi) * (mr + j*mi)
        yr = xr * mr - xi * mi
        yi = xr * mi + xi * mr
        y_ri = torch.stack([yr, yi], dim=1)
        return self.istft(y_ri, length=T_wav), y_ri


def complex_phase_loss(pred_wav, pred_ri, clean_wav, model):
    clean_ri = model.stft(clean_wav)
    # 1. Complex STFT L1
    loss_ri = F.l1_loss(pred_ri, clean_ri)
    # 2. Magnitude STFT L1
    pred_mag = torch.sqrt(pred_ri[:, 0] ** 2 + pred_ri[:, 1] ** 2 + 1e-8)
    clean_mag = torch.sqrt(clean_ri[:, 0] ** 2 + clean_ri[:, 1] ** 2 + 1e-8)
    loss_mag = F.l1_loss(pred_mag, clean_mag)
    # 3. Time-domain L1
    loss_wav = F.l1_loss(pred_wav, clean_wav)
    return 0.5 * loss_ri + 0.5 * loss_mag + 0.25 * loss_wav


class HeavyIFKDataset(IterableDataset):
    def __init__(self, sr=12000, win_len=16384):
        super().__init__()
        self.sr = sr
        self.win_len = win_len  # ~1.36s @ 12 kHz for wide lookahead

    def __iter__(self):
        rng = np.random.default_rng()
        t = np.arange(self.win_len, dtype=np.float32) / self.sr
        while True:
            if rng.random() < 0.5:
                clean = make_dominoex_signal(self.win_len, self.sr, rng=rng)
            else:
                clean = make_thor_signal(self.win_len, self.sr, rng=rng)
            clean = np.asarray(clean, dtype=np.float32)

            snr_db = float(rng.uniform(-6.0, 12.0))
            noisy = simulate_hf_ssb(clean, self.sr, snr_db=snr_db)

            # Inject random off-frequency CW QRM interferer 40% of the time
            if rng.random() < 0.40:
                f_qrm = float(rng.uniform(250.0, 2800.0))
                amp_qrm = float(rng.uniform(0.1, 0.8))
                qrm = amp_qrm * np.sin(2.0 * np.pi * f_qrm * t + rng.uniform(0, 2 * np.pi))
                noisy = noisy + qrm.astype(np.float32)

            yield torch.from_numpy(noisy), torch.from_numpy(clean)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--win-len", type=int, default=16384)
    parser.add_argument("--out", type=str, default="exports/heavy/ifk_v3_heavy.onnx")
    parser.add_argument("--ckpt", type=str, default="checkpoints/ifk_v3_heavy.pt")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HeavyTFDenoiser().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    start_step = 0
    if args.resume and os.path.exists(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_step = ckpt.get("step", 0)
        print(f"Resumed {args.ckpt} at step {start_step}")

    ds = HeavyIFKDataset(win_len=args.win_len)
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=2)
    it = iter(dl)

    model.train()
    running = 0.0
    for step in range(start_step + 1, args.steps + 1):
        noisy, clean = next(it)
        noisy, clean = noisy.to(device), clean.to(device)

        opt.zero_grad(set_to_none=True)
        pred_wav, pred_ri = model(noisy)
        loss = complex_phase_loss(pred_wav, pred_ri, clean, model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        running += float(loss.item())
        if step % 200 == 0:
            print(f"[ifk-heavy] Step {step:5d}/{args.steps} | Loss: {running/200:.4f} | LR: {sched.get_last_lr()[0]:.2e}")
            running = 0.0
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, args.ckpt)

    # Export ONNX (STFT-domain core: [B, 2, F, T] -> [B, 2, F, T], avoids complex STFT ONNX bug)
    model.eval()
    class ExportWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, spec_ri):
            return self.m.forward_spec(spec_ri)

    f_bins = model.n_fft // 2 + 1
    t_frames = args.win_len // model.hop_length + 1
    dummy = torch.zeros(1, 2, f_bins, t_frames, device=device)
    torch.onnx.export(
        ExportWrapper(model),
        dummy,
        args.out,
        input_names=["spec_ri"],
        output_names=["denoised_ri"],
        dynamic_axes={"spec_ri": {3: "frames"}, "denoised_ri": {3: "frames"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported heavy ONNX model -> {args.out}")


if __name__ == "__main__":
    main()
