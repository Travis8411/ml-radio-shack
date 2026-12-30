# Copyright (C) 2026 Travis Rodriguez
# SPDX-License-Identifier: GPL-3.0-or-later
from modes.dv_digital_mode import make_dmr_signal, make_p25_signal, make_m17_signal
from shack.hw_accel import (
    TORCH_DEVICE_CHOICES, AMP_CHOICES, select_torch_backend, select_torch_device,
    resolve_amp_dtype, configure_torch_threads,
)
import argparse
import os
import signal
import sys
import time
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import hilbert

from auto_mode_detector import audio_to_spec_64x128
from modes.ft_js8_mode import make_ft8_js8_signal, make_ft4_ft2_signal
from modes.hell_mode import make_hell_segment
from modes.wspr_msk_mode import make_wspr_signal, make_msk144_signal
from modes.jt_freedv_mode import make_jt65_signal, make_q65_signal, make_freedv_signal
import train_heavy_all as tha

# Exact light filenames matching exports/light/ and common/profiles.py
LIGHT_SPECS = {
    # 5 newly back-ported modes
    "ft8_js8":   ("wave", "ft8_js8_denoise_v1.onnx",  12000, 12288),
    "ft4_ft2":   ("wave", "ft4_ft2_denoise_v1.onnx",  12000, 12288),
    "wspr":      ("wave", "wspr_denoise_v1.onnx",     12000, 12288),
    "msk144":    ("wave", "msk144_denoise_v1.onnx",   12000, 8192),
    "jt65":      ("wave", "jt65_denoise_v1.onnx",     12000, 12288),
    "q65":       ("wave", "q65_denoise_v1.onnx",      12000, 12288),
    "freedv":    ("wave", "freedv_denoise_v1.onnx",   12000, 12288),
    "hell":      ("seq",  "hell_ook_v1.onnx",         12000, 8192),
    "jtty":      ("wave", "jtty_denoise_v1.onnx",     12000, 8192),
    # Existing light modes (optional slim single-file rebuild)
    "ifk":       ("wave", "dominoex_denoise_v1.onnx", 12000, 8192),
    "mfsk16":    ("wave", "mfsk16_denoise_v1.onnx",   12000, 8192),
    "psk31":     ("wave", "psk31_denoise_v1.onnx",    12000, 8192),
    "winlink":   ("wave", "winlink_denoise_v1.onnx",  12000, 8192),
    "ssb_voice": ("wave", "ssb_voice_v1.onnx",        12000, 8192),
    "olivia":    ("wave", "olivia_denoise_v1.onnx",   12000, 12288),
    "mt63":      ("wave", "mt63_denoise_v1.onnx",     12000, 12288),
    "cw":        ("seq",  "cw_ook_v1.onnx",           12000, 8192),
    "rtty":      ("seq",  "rtty_45_v1.onnx",          12000, 8192),
    "hf300":     ("seq",  "packet_hf300_v1.onnx",     12000, 8192),
    "vhf1200":   ("seq",  "packet_vhf1200_v1.onnx",   12000, 8192),
    "pkt9600":   ("seq",  "packet_9600_v1.onnx",      48000, 16384),
    "dmr":       ("seq",  "dmr_denoise_v1.onnx",      48000, 16384),
    "p25":       ("seq",  "p25_denoise_v1.onnx",      48000, 16384),
    "m17":       ("seq",  "m17_denoise_v1.onnx",      48000, 16384),
    "mode_classifier": ("cls", "mode_classifier_v1.onnx", 12000, 12000),
}

_STOP_REQUESTED = False


def _on_sigint(_signum, _frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print("\n[LIGHT TRAINER] Interrupt received — saving checkpoint after current step...", flush=True)


def _get_classifier_classes() -> list[str]:
    import auto_mode_detector as amd
    for attr in ("CLASSES", "MODE_CLASSES", "CLASS_NAMES", "MODES", "LABELS"):
        val = getattr(amd, attr, None)
        if isinstance(val, (list, tuple)) and len(val) >= 10:
            return list(val)
    return list(amd.MODE_TO_PROFILE_KEY.keys())


class DSConv1dBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, k: int = 7):
        super().__init__()
        pad = ((k - 1) * dilation) // 2
        self.dw = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation, groups=ch)
        self.pw = nn.Conv1d(ch, ch, 1)
        self.norm = nn.GroupNorm(4, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.silu(self.norm(self.pw(self.dw(x))))


class LightWaveDenoiser(nn.Module):
    def __init__(self, ch: int = 48):
        super().__init__()
        self.inp = nn.Conv1d(1, ch, 7, padding=3)
        self.blocks = nn.Sequential(
            DSConv1dBlock(ch, 1), DSConv1dBlock(ch, 2), DSConv1dBlock(ch, 4),
            DSConv1dBlock(ch, 8), DSConv1dBlock(ch, 16), DSConv1dBlock(ch, 32),
            DSConv1dBlock(ch, 1), DSConv1dBlock(ch, 4), DSConv1dBlock(ch, 16),
        )
        self.out = nn.Conv1d(ch, 1, 5, padding=2)

    def forward(self, noisy_wav: torch.Tensor) -> torch.Tensor:
        return noisy_wav + self.out(self.blocks(F.silu(self.inp(noisy_wav))))


class LightSeqTracker(nn.Module):
    def __init__(self, ch: int = 40):
        super().__init__()
        self.inp = nn.Conv1d(3, ch, 7, padding=3)
        self.blocks = nn.Sequential(
            DSConv1dBlock(ch, 1), DSConv1dBlock(ch, 2), DSConv1dBlock(ch, 4),
            DSConv1dBlock(ch, 8), DSConv1dBlock(ch, 16), DSConv1dBlock(ch, 32),
        )
        self.main_head = nn.Conv1d(ch, 1, 1)
        self.gate_head = nn.Conv1d(ch, 1, 1)

    def forward(self, iq_amp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks(F.silu(self.inp(iq_amp)))
        return self.main_head(h), self.gate_head(h)


class LightModeClassifier(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        def _blk(cin, cout, stride=2):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.SiLU(inplace=True),
            )
        self.net = nn.Sequential(
            _blk(1, 24, 2), _blk(24, 48, 2), _blk(48, 72, 2), _blk(72, 96, 2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.15), nn.Linear(96, num_classes),
        )

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        return self.net(spec)


def _add_channel_impairments(
    clean: np.ndarray,
    rng: np.random.Generator,
    sr: int = 12000,
    mode: str | None = None,
    qrm_prob: float = 0.40,
) -> np.ndarray:
    """Parity HF/VHF channel simulator matching train_heavy_all.py (SNR -8..14 dB + QRM + dereverb)."""
    x = np.asarray(clean, dtype=np.float32)
    snr_db = float(rng.uniform(-8.0, 14.0))
    noisy = tha.simulate_hf_ssb(x, sr, snr_db=snr_db)
    t = np.arange(len(noisy), dtype=np.float32) / float(sr)
    noisy = tha._add_qrm(noisy, sr, t, rng, prob=qrm_prob, exclude_mode=mode)
    noisy = tha._add_multipath_reverb(noisy, sr, rng, prob=0.35)
    return noisy.astype(np.float32)


def _synth_clean_wave(mode: str, win_len: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    return np.asarray(tha.synth_clean_waveform(mode, win_len, sr, rng), dtype=np.float32)


def _synth_seq_pair(mode: str, win_len: int, sr: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if mode == "hell":
        return make_hell_segment(win_len, sr=sr, rng=rng)
    if mode == "cw":
        from modes.cw_mode import make_cw_key_mask, synth_cw
        m = make_cw_key_mask(win_len, sr, rng=rng)
        return synth_cw(m, sr, rng=rng), m.astype(np.float32)
    if mode == "rtty":
        from modes.rtty_mode import make_rtty_mark_mask, synth_rtty
        m = make_rtty_mark_mask(win_len, sr, rng=rng)
        return synth_rtty(m, sr, rng=rng), m.astype(np.float32)
    if mode == "hf300":
        from modes.packet_afsk import make_ax25_mark_mask, _synth_afsk
        m = make_ax25_mark_mask(win_len, sr, 300.0, rng)
        f_m, f_s = (1600.0, 1800.0) if rng.random() < 0.6 else (2110.0, 2310.0)
        return _synth_afsk(m, sr, f_m, f_s, rng), m.astype(np.float32)
    if mode == "vhf1200":
        from modes.packet_afsk import make_ax25_mark_mask, _synth_afsk
        m = make_ax25_mark_mask(win_len, sr, 1200.0, rng)
        return _synth_afsk(m, sr, 1200.0, 2200.0, rng), m.astype(np.float32)
    if mode == "dmr":
        w = make_dmr_signal(win_len, sr=sr, rng=rng); return w, (np.abs(w) > 0.15).astype(np.float32)
    if mode == "p25":
        w = make_p25_signal(win_len, sr=sr, rng=rng); return w, (np.abs(w) > 0.15).astype(np.float32)
    if mode == "m17":
        w = make_m17_signal(win_len, sr=sr, rng=rng); return w, (np.abs(w) > 0.15).astype(np.float32)
    from modes.packet9600_mode import make_packet9600_segment
    return make_packet9600_segment(win_len, sr=sr, baud=9600.0, rng=rng)


def _wav_to_iq_amp(wav: np.ndarray) -> np.ndarray:
    return tha.audio_to_iq_features(wav)


def _save_ckpt_atomic(ckpt_path: str, step: int, model: nn.Module, opt: torch.optim.Optimizer):
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    tmp = ckpt_path + ".tmp"
    torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict()}, tmp)
    os.replace(tmp, ckpt_path)


def _load_ckpt(ckpt_path: str, model: nn.Module, opt: torch.optim.Optimizer, device: torch.device) -> int:
    if not os.path.exists(ckpt_path):
        return 0
    try:
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        exact, n_xfer = tha._load_state_partial(model, ck["model"])
        if exact and "opt" in ck:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception:
                pass
        st = int(ck.get("step", 0))
        tag = "exact" if exact else f"partial-head ({n_xfer} tensors)"
        print(f"  [RESUME] Loaded {ckpt_path} @ step {st} [{tag}]", flush=True)
        return st
    except Exception as e:
        print(f"  [WARN] Could not resume {ckpt_path} ({e}) — starting fresh.", flush=True)
        return 0


def _export_single_file_onnx_atomic(
    model: nn.Module, dummy: torch.Tensor, out_path: str,
    in_names: list[str], out_names: list[str], dyn_axes: dict, quantize: bool = False,
):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = out_path + ".tmp.onnx"
    for stale in (tmp_path, tmp_path + ".data"):
        if os.path.exists(stale):
            os.remove(stale)

    model.eval().cpu()
    try:
        torch.onnx.export(
            model, dummy.cpu(), tmp_path,
            input_names=in_names, output_names=out_names,
            dynamic_axes=dyn_axes, opset_version=17, dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model, dummy.cpu(), tmp_path,
            input_names=in_names, output_names=out_names,
            dynamic_axes=dyn_axes, opset_version=17,
        )

    if quantize:
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            q_tmp = out_path + ".qtmp.onnx"
            quantize_dynamic(tmp_path, q_tmp, weight_type=QuantType.QInt8)
            os.replace(q_tmp, tmp_path)
            print(f"  [INT8] Quantized {out_path}", flush=True)
        except Exception as e:
            print(f"  [WARN] INT8 quantization skipped: {e}", flush=True)

    # Verify before replacing live model
    ort.InferenceSession(tmp_path, providers=["CPUExecutionProvider"])
    os.replace(tmp_path, out_path)
    if os.path.exists(out_path + ".data"):
        os.remove(out_path + ".data")
    print(f"  [EXPORT] {out_path} ({os.path.getsize(out_path) / 1024.0:.1f} KB)", flush=True)


def train_light_mode(mode: str, steps: int, batch_size: int, lr: float, device: torch.device, quantize: bool, resume: bool, amp_pref: str = 'auto'):
    kind, fname, sr, win_len = LIGHT_SPECS[mode]
    out_path = os.path.join("exports", "light", fname)
    ckpt_path = os.path.join("checkpoints", "light", f"{mode}.pt")
    rng = np.random.default_rng()
    t0 = time.time()

    if kind == "wave":
        model = LightWaveDenoiser(ch=48).to(device)
    elif kind == "seq":
        model = LightSeqTracker(ch=40).to(device)
    else:
        classes = _get_classifier_classes()
        print(f"[LIGHT mode_classifier] {len(classes)} classes: {classes}", flush=True)
        model = LightModeClassifier(len(classes)).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    start_step = _load_ckpt(ckpt_path, model, opt, device) if resume else 0
    for pg in opt.param_groups:
        pg['lr'] = lr
        pg['initial_lr'] = lr
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps - start_step), eta_min=5e-5)
    amp_dtype, use_scaler = resolve_amp_dtype(str(device), amp_pref)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler) if (use_scaler and hasattr(torch, 'amp')) else None

    for step in range(start_step + 1, steps + 1):
        if kind == "wave":
            xs, ys = [], []
            for _ in range(batch_size):
                clean = _synth_clean_wave(mode, win_len, sr, rng)
                xs.append(_add_channel_impairments(clean, rng, sr=sr, mode=mode)[None, :])
                ys.append(clean[None, :])
            xb = torch.from_numpy(np.stack(xs)).to(device)
            yb = torch.from_numpy(np.stack(ys)).to(device)
            pred = model(xb)
            _hw = torch.hann_window(512, device=xb.device)
            p_stft = torch.stft(pred[:, 0], n_fft=512, hop_length=128, window=_hw, return_complex=True).abs()
            y_stft = torch.stft(yb[:, 0], n_fft=512, hop_length=128, window=_hw, return_complex=True).abs()
            loss = F.l1_loss(pred, yb) + 0.5 * F.l1_loss(torch.log1p(p_stft), torch.log1p(y_stft))
            metric_txt = f"loss={loss.item():.4f}"
        elif kind == "seq":
            xs, ys, gs = [], [], []
            for _ in range(batch_size):
                if rng.random() < 0.20:
                    snr_n = float(rng.uniform(-6.0, 12.0))
                    noisy = tha.simulate_hf_ssb(np.zeros(win_len, dtype=np.float32), sr, snr_db=snr_n)
                    target = np.zeros(win_len, dtype=np.float32)
                    gate = np.zeros(win_len, dtype=np.float32)
                else:
                    clean, target = _synth_seq_pair(mode, win_len, sr, rng)
                    noisy = _add_channel_impairments(clean, rng, sr=sr, mode=mode)
                    gate = np.ones(win_len, dtype=np.float32)
                xs.append(_wav_to_iq_amp(noisy))
                ys.append(target[None, :])
                gs.append(gate[None, :])
            xb = torch.from_numpy(np.stack(xs)).to(device)
            yb = torch.from_numpy(np.stack(ys)).to(device)
            gb = torch.from_numpy(np.stack(gs)).to(device)
            main_out, gate_logit = model(xb)
            loss = tha.seq_loss(main_out, gate_logit, yb, gb)
            metric_txt = f"loss={loss.item():.4f}"
        else:
            xs, ys = [], []
            for _ in range(batch_size * 2):
                c_idx = int(rng.integers(0, len(classes)))
                cname = classes[c_idx]
                if cname in ("noise", "silence", "unknown"):
                    noisy = tha.simulate_hf_ssb(np.zeros(win_len, dtype=np.float32), sr, snr_db=float(rng.uniform(-6.0, 12.0)))
                elif cname == "sstv":
                    from modes.sstv_mode import make_sstv_martin1_segment
                    clean, _ = make_sstv_martin1_segment(win_len, sr, rng)
                    noisy = _add_channel_impairments(clean, rng, sr=sr, mode=cname)
                elif cname == "wefax":
                    from modes.wefax_mode import make_wefax_segment
                    clean, _ = make_wefax_segment(win_len, sr, rng=rng)
                    noisy = _add_channel_impairments(clean, rng, sr=sr, mode=cname)
                elif cname in ("cw", "rtty", "hf300", "vhf1200", "pkt9600", "hell", "dmr", "p25", "m17"):
                    clean, _ = _synth_seq_pair(cname, win_len, sr, rng)
                    noisy = _add_channel_impairments(clean, rng, sr=sr, mode=cname)
                else:
                    clean = _synth_clean_wave(cname, win_len, sr, rng)
                    noisy = _add_channel_impairments(clean, rng, sr=sr, mode=cname)
                sp = audio_to_spec_64x128(noisy, sr=sr)
                if sp.ndim == 4:
                    sp = sp[0]
                elif sp.ndim == 2:
                    sp = sp[None, :, :]
                xs.append(sp.astype(np.float32))
                ys.append(c_idx)
            xb = torch.from_numpy(np.stack(xs)).to(device)
            yb = torch.tensor(ys, dtype=torch.long, device=device)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            acc = (logits.argmax(dim=1) == yb).float().mean().item() * 100.0
            metric_txt = f"loss={loss.item():.4f} acc={acc:5.1f}%"

        opt.zero_grad(set_to_none=True)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if step % 250 == 0:
            _save_ckpt_atomic(ckpt_path, step, model, opt)

        if step == start_step + 1 or (step - start_step) % max(1, (steps - start_step) // 5) == 0 or step == steps:
            print(f"[LIGHT {mode:15s}] step {step:4d}/{steps} | {metric_txt} | {time.time()-t0:.1f}s", flush=True)

        if _STOP_REQUESTED:
            _save_ckpt_atomic(ckpt_path, step, model, opt)
            print(f"[LIGHT {mode:15s}] Saved resumable checkpoint at step {step}/{steps}. Exiting cleanly.", flush=True)
            sys.exit(130)

    _save_ckpt_atomic(ckpt_path, max(start_step, steps), model, opt)

    if kind == "wave":
        _export_single_file_onnx_atomic(
            model, torch.randn(1, 1, 2048), out_path,
            ["noisy_wav"], ["clean_wav"],
            {"noisy_wav": {0: "batch", 2: "time"}, "clean_wav": {0: "batch", 2: "time"}},
            quantize=quantize,
        )
    elif kind == "seq":
        _export_single_file_onnx_atomic(
            model, torch.randn(1, 3, 2048), out_path,
            ["iq_amp"], ["main_out", "gate_logit"],
            {"iq_amp": {0: "batch", 2: "time"}, "main_out": {0: "batch", 2: "time"}, "gate_logit": {0: "batch", 2: "time"}},
            quantize=quantize,
        )
    else:
        _export_single_file_onnx_atomic(
            model, torch.randn(1, 1, 64, 128), out_path,
            ["spec"], ["logits"],
            {"spec": {0: "batch"}, "logits": {0: "batch"}},
            quantize=quantize,
        )


def main():
    signal.signal(signal.SIGINT, _on_sigint)
    signal.signal(signal.SIGTERM, _on_sigint)

    parser = argparse.ArgumentParser(description="Train compact resumable Light ONNX models")
    parser.add_argument("--modes", nargs="+", default=["ft8_js8", "ft4_ft2", "wspr", "msk144", "hell", "mode_classifier"], choices=list(LIGHT_SPECS.keys()))
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=TORCH_DEVICE_CHOICES, default="auto")
    parser.add_argument("--amp", choices=AMP_CHOICES, default="auto")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    configure_torch_threads(args.threads if args.threads > 0 else None)
    dev_str, backend_lbl, _ = select_torch_backend(args.device)
    device = select_torch_device(args.device)
    print(f"[LIGHT TRAINER] Device={device} ({backend_lbl}) | AMP={args.amp} | Modes={args.modes} | Steps={args.steps} | Resume={args.resume}", flush=True)
    for m in args.modes:
        train_light_mode(m, args.steps, args.batch_size, args.lr, device, args.quantize, args.resume, amp_pref=args.amp)


if __name__ == "__main__":
    main()
