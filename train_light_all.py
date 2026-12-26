import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import hilbert

from auto_mode_detector import audio_to_spec_64x128
from modes.ft_js8_mode import make_ft8_js8_signal, make_ft4_ft2_signal
from modes.hell_mode import make_hell_segment
from modes.wspr_msk_mode import make_wspr_signal, make_msk144_signal
import train_heavy_all as tha

# Maps each trainable key -> (light_kind, exports/light/<filename>, sr, win_len)
LIGHT_SPECS = {
    # 5 newly back-ported modes
    "ft8_js8":   ("wave", "ft8_js8_denoise_v1.onnx",  12000, 12288),
    "ft4_ft2":   ("wave", "ft4_ft2_denoise_v1.onnx",  12000, 12288),
    "wspr":      ("wave", "wspr_denoise_v1.onnx",     12000, 12288),
    "msk144":    ("wave", "msk144_denoise_v1.onnx",   12000, 8192),
    "hell":      ("seq",  "hell_ook_v1.onnx",         12000, 8192),
    # Existing modes (optional slim re-training)
    "ifk":       ("wave", "dominoex_denoise_v1.onnx", 12000, 8192),
    "mfsk16":    ("wave", "mfsk16_denoise_v1.onnx",   12000, 8192),
    "psk31":     ("wave", "psk31_denoise_v1.onnx",    12000, 8192),
    "winlink":   ("wave", "winlink_denoise_v1.onnx",  12000, 8192),
    "ssb_voice": ("wave", "ssb_voice_denoise_v1.onnx",12000, 8192),
    "olivia":    ("wave", "olivia_denoise_v1.onnx",   12000, 12288),
    "mt63":      ("wave", "mt63_denoise_v1.onnx",     12000, 12288),
    "cw":        ("seq",  "cw_ook_v1.onnx",           12000, 8192),
    "rtty":      ("seq",  "rtty_45_v1.onnx",          12000, 8192),
    "hf300":     ("seq",  "packet_hf300_v1.onnx",     12000, 8192),
    "vhf1200":   ("seq",  "packet_vhf1200_v1.onnx",   12000, 8192),
    "pkt9600":   ("seq",  "packet_9600_v1.onnx",      48000, 16384),
    "mode_classifier": ("cls", "mode_classifier_v1.onnx", 12000, 12000),
}


def _get_classifier_classes() -> list[str]:
    """Pull exact class ordering from auto_mode_detector so indices stay 100% synced."""
    import auto_mode_detector as amd
    for attr in ("MODE_CLASSES", "CLASS_NAMES", "MODES", "LABELS"):
        val = getattr(amd, attr, None)
        if isinstance(val, (list, tuple)) and len(val) >= 10:
            return list(val)
    return list(amd.MODE_TO_PROFILE_KEY.keys())


class DSConv1dBlock(nn.Module):
    """Depthwise-separable dilated 1D residual block (~10x smaller than dense Conv1d)."""

    def __init__(self, ch: int, dilation: int, k: int = 7):
        super().__init__()
        pad = ((k - 1) * dilation) // 2
        self.dw = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation, groups=ch)
        self.pw = nn.Conv1d(ch, ch, 1)
        self.norm = nn.GroupNorm(4, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm(self.pw(self.dw(x))))
        return x + h


class LightWaveDenoiser(nn.Module):
    """Compact stride-1 dilated DS-TCN waveform denoiser (~95K params, ~380 KB FP32)."""

    def __init__(self, ch: int = 48):
        super().__init__()
        self.inp = nn.Conv1d(1, ch, 7, padding=3)
        self.blocks = nn.Sequential(
            DSConv1dBlock(ch, 1),
            DSConv1dBlock(ch, 2),
            DSConv1dBlock(ch, 4),
            DSConv1dBlock(ch, 8),
            DSConv1dBlock(ch, 16),
            DSConv1dBlock(ch, 32),
            DSConv1dBlock(ch, 1),
            DSConv1dBlock(ch, 4),
            DSConv1dBlock(ch, 16),
        )
        self.out = nn.Conv1d(ch, 1, 5, padding=2)

    def forward(self, noisy_wav: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.inp(noisy_wav))
        h = self.blocks(h)
        # Residual prediction stabilizes weak-signal phase & amplitude
        return noisy_wav + self.out(h)


class LightSeqTracker(nn.Module):
    """Compact DS-TCN sequence/mask tracker for iq_amp [B, 3, T] (~85K params, ~340 KB FP32)."""

    def __init__(self, ch: int = 40):
        super().__init__()
        self.inp = nn.Conv1d(3, ch, 7, padding=3)
        self.blocks = nn.Sequential(
            DSConv1dBlock(ch, 1),
            DSConv1dBlock(ch, 2),
            DSConv1dBlock(ch, 4),
            DSConv1dBlock(ch, 8),
            DSConv1dBlock(ch, 16),
            DSConv1dBlock(ch, 32),
        )
        self.main_head = nn.Conv1d(ch, 1, 1)
        self.gate_head = nn.Conv1d(ch, 1, 1)

    def forward(self, iq_amp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks(F.silu(self.inp(iq_amp)))
        return self.main_head(h), self.gate_head(h)


class LightModeClassifier(nn.Module):
    """Compact GlobalAvgPool CNN for 64x128 spectrograms (~110K params, ~440 KB FP32)."""

    def __init__(self, num_classes: int):
        super().__init__()
        def _blk(cin, cout, stride=2):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.SiLU(inplace=True),
            )
        self.net = nn.Sequential(
            _blk(1, 24, 2),
            _blk(24, 48, 2),
            _blk(48, 72, 2),
            _blk(72, 96, 2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(96, num_classes),
        )

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        return self.net(spec)


def _add_channel_impairments(clean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Realistic HF/VHF AWGN + fading + impulsive QRN augmentation."""
    x = clean.astype(np.float32).copy()
    # Mild Rayleigh-like slow QSB envelope
    if rng.random() < 0.55:
        t = np.linspace(0.0, 1.0, len(x), dtype=np.float32)
        qsb = 0.65 + 0.35 * np.sin(2.0 * np.pi * rng.uniform(0.3, 2.5) * t + rng.uniform(0, 6.28))
        x = x * qsb
    snr_db = float(rng.uniform(-8.0, 16.0))
    sig_p = float(np.mean(x ** 2) + 1e-8)
    noise_p = sig_p / (10.0 ** (snr_db / 10.0))
    noisy = x + rng.normal(0.0, np.sqrt(noise_p), size=len(x)).astype(np.float32)
    # Occasional QRN static crash
    if rng.random() < 0.25:
        pos = int(rng.integers(0, max(1, len(x) - 64)))
        w = int(rng.integers(8, 48))
        noisy[pos:pos + w] += rng.normal(0.0, np.sqrt(sig_p) * rng.uniform(1.5, 4.0), size=w).astype(np.float32)
    peak = float(np.max(np.abs(noisy)) + 1e-6)
    if peak > 1.0:
        noisy /= peak
        clean = clean / peak
    return noisy.astype(np.float32)


def _synth_clean_wave(mode: str, win_len: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    if mode == "ft8_js8":
        return make_ft8_js8_signal(win_len, sr, variant="FT8" if rng.random() < 0.5 else "JS8", rng=rng)
    if mode == "ft4_ft2":
        return make_ft4_ft2_signal(win_len, sr, variant="FT4" if rng.random() < 0.5 else "FT2", rng=rng)
    if mode == "wspr":
        return make_wspr_signal(win_len, sr, rng=rng)
    if mode == "msk144":
        return make_msk144_signal(win_len, sr, rng=rng)
    # Delegate existing modes to train_heavy_all synth helpers if present
    for fn_name in ("_synth_tf", "synth_tf_clean", "_make_tf_clean"):
        fn = getattr(tha, fn_name, None)
        if callable(fn):
            return fn(mode, win_len, sr, rng)
    # Fallback direct imports for all existing modes
    from modes.mfsk_modes import make_dominoex_signal, make_mfsk16_signal
    from modes.psk_mode import make_psk31_signal
    from modes.winlink_mode import make_winlink_signal
    from modes.olivia_mode import make_olivia_signal
    from modes.mt63_mode import make_mt63_signal
    if mode == "ifk":
        return make_dominoex_signal(win_len, sr, rng=rng)
    if mode == "mfsk16":
        return make_mfsk16_signal(win_len, sr, rng=rng)
    if mode == "psk31":
        return make_psk31_signal(win_len, sr, rng=rng)
    if mode == "winlink":
        return make_winlink_signal(win_len, sr, rng=rng)
    if mode == "olivia":
        return make_olivia_signal(win_len, sr, rng=rng)
    if mode == "mt63":
        return make_mt63_signal(win_len, sr, rng=rng)
    t = np.arange(win_len, dtype=np.float32) / float(sr)
    return (0.5 * np.sin(2.0 * np.pi * rng.uniform(500, 1800) * t)).astype(np.float32)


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
        return _synth_afsk(m, sr, 1600.0, 1800.0, rng), m.astype(np.float32)
    if mode == "vhf1200":
        from modes.packet_afsk import make_ax25_mark_mask, _synth_afsk
        m = make_ax25_mark_mask(win_len, sr, 1200.0, rng)
        return _synth_afsk(m, sr, 1200.0, 2200.0, rng), m.astype(np.float32)
    from modes.packet9600_mode import make_packet9600_segment
    return make_packet9600_segment(win_len, sr=sr, baud=9600.0, rng=rng)


def _wav_to_iq_amp(wav: np.ndarray) -> np.ndarray:
    an = hilbert(wav.astype(np.float64))
    return np.stack([an.real, an.imag, np.abs(an)], axis=0).astype(np.float32)


def _export_single_file_onnx(model: nn.Module, dummy: torch.Tensor, out_path: str, in_names: list[str], out_names: list[str], dyn_axes: dict, quantize: bool = False):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Remove any old .onnx.data sidecar so exports/light stays clean single-file
    if os.path.exists(out_path + ".data"):
        os.remove(out_path + ".data")

    model.eval().cpu()
    try:
        torch.onnx.export(
            model, dummy.cpu(), out_path,
            input_names=in_names, output_names=out_names,
            dynamic_axes=dyn_axes, opset_version=17, dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model, dummy.cpu(), out_path,
            input_names=in_names, output_names=out_names,
            dynamic_axes=dyn_axes, opset_version=17,
        )

    if quantize:
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            q_tmp = out_path + ".qtmp"
            quantize_dynamic(out_path, q_tmp, weight_type=QuantType.QInt8)
            os.replace(q_tmp, out_path)
            print(f"  [INT8] Quantized {out_path}")
        except Exception as e:
            print(f"  [WARN] INT8 quantization skipped: {e}")

    sz_kb = os.path.getsize(out_path) / 1024.0
    print(f"  [EXPORT] {out_path} ({sz_kb:.1f} KB)")


def train_light_mode(mode: str, steps: int, batch_size: int, lr: float, device: torch.device, quantize: bool):
    kind, fname, sr, win_len = LIGHT_SPECS[mode]
    out_path = os.path.join("exports", "light", fname)
    rng = np.random.default_rng()
    t0 = time.time()

    if kind == "wave":
        model = LightWaveDenoiser(ch=48).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        for step in range(1, steps + 1):
            xs, ys = [], []
            for _ in range(batch_size):
                clean = _synth_clean_wave(mode, win_len, sr, rng)
                noisy = _add_channel_impairments(clean, rng)
                xs.append(noisy[None, :])
                ys.append(clean[None, :])
            xb = torch.from_numpy(np.stack(xs)).to(device)
            yb = torch.from_numpy(np.stack(ys)).to(device)
            pred = model(xb)
            # Combined L1 + STFT magnitude loss preserves narrowband tones cleanly
            loss_t = F.l1_loss(pred, yb)
            p_stft = torch.stft(pred[:, 0], n_fft=512, hop_length=128, return_complex=True).abs()
            y_stft = torch.stft(yb[:, 0], n_fft=512, hop_length=128, return_complex=True).abs()
            loss = loss_t + 0.5 * F.l1_loss(torch.log1p(p_stft), torch.log1p(y_stft))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
                print(f"[LIGHT {mode:10s}] step {step:4d}/{steps} | loss={loss.item():.4f} | {time.time()-t0:.1f}s")

        _export_single_file_onnx(
            model, torch.randn(1, 1, 2048), out_path,
            in_names=["noisy_wav"], out_names=["clean_wav"],
            dyn_axes={"noisy_wav": {0: "batch", 2: "time"}, "clean_wav": {0: "batch", 2: "time"}},
            quantize=quantize,
        )

    elif kind == "seq":
        model = LightSeqTracker(ch=40).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        for step in range(1, steps + 1):
            xs, ys, gs = [], [], []
            for _ in range(batch_size):
                if rng.random() < 0.15:
                    # Pure noise negative example (teaches gate_logit)
                    noisy = rng.normal(0.0, 0.25, size=win_len).astype(np.float32)
                    target = np.zeros(win_len, dtype=np.float32)
                    gate = np.zeros(win_len, dtype=np.float32)
                else:
                    clean, target = _synth_seq_pair(mode, win_len, sr, rng)
                    noisy = _add_channel_impairments(clean, rng)
                    gate = np.ones(win_len, dtype=np.float32)
                xs.append(_wav_to_iq_amp(noisy))
                ys.append(target[None, :])
                gs.append(gate[None, :])
            xb = torch.from_numpy(np.stack(xs)).to(device)
            yb = torch.from_numpy(np.stack(ys)).to(device)
            gb = torch.from_numpy(np.stack(gs)).to(device)
            main_out, gate_logit = model(xb)
            loss = F.binary_cross_entropy_with_logits(main_out, yb) + 0.3 * F.binary_cross_entropy_with_logits(gate_logit, gb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
                print(f"[LIGHT {mode:10s}] step {step:4d}/{steps} | loss={loss.item():.4f} | {time.time()-t0:.1f}s")

        _export_single_file_onnx(
            model, torch.randn(1, 3, 2048), out_path,
            in_names=["iq_amp"], out_names=["main_out", "gate_logit"],
            dyn_axes={"iq_amp": {0: "batch", 2: "time"}, "main_out": {0: "batch", 2: "time"}, "gate_logit": {0: "batch", 2: "time"}},
            quantize=quantize,
        )

    elif kind == "cls":
        classes = _get_classifier_classes()
        print(f"[LIGHT mode_classifier] Training {len(classes)} classes: {classes}")
        model = LightModeClassifier(len(classes)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        for step in range(1, steps + 1):
            xs, ys = [], []
            for _ in range(batch_size * 2):
                c_idx = int(rng.integers(0, len(classes)))
                cname = classes[c_idx]
                if cname in ("noise", "silence", "unknown"):
                    noisy = rng.normal(0.0, 0.25, size=win_len).astype(np.float32)
                elif cname in ("sstv",):
                    from modes.sstv_mode import make_sstv_martin1_segment
                    clean, _ = make_sstv_martin1_segment(win_len, sr, rng)
                    noisy = _add_channel_impairments(clean, rng)
                elif cname in ("wefax",):
                    from modes.wefax_mode import make_wefax_segment
                    clean, _ = make_wefax_segment(win_len, sr, rng=rng)
                    noisy = _add_channel_impairments(clean, rng)
                elif cname in ("cw", "rtty", "hf300", "vhf1200", "pkt9600", "hell"):
                    clean, _ = _synth_seq_pair(cname, win_len, sr, rng)
                    noisy = _add_channel_impairments(clean, rng)
                else:
                    clean = _synth_clean_wave(cname, win_len, sr, rng)
                    noisy = _add_channel_impairments(clean, rng)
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
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
                acc = (logits.argmax(dim=1) == yb).float().mean().item() * 100.0
                print(f"[LIGHT classifier] step {step:4d}/{steps} | loss={loss.item():.4f} | acc={acc:5.1f}% | {time.time()-t0:.1f}s")

        _export_single_file_onnx(
            model, torch.randn(1, 1, 64, 128), out_path,
            in_names=["spec"], out_names=["logits"],
            dyn_axes={"spec": {0: "batch"}, "logits": {0: "batch"}},
            quantize=quantize,
        )


def main():
    parser = argparse.ArgumentParser(description="Train compact CPU-friendly Light ONNX models")
    parser.add_argument("--modes", nargs="+", default=["ft8_js8", "ft4_ft2", "wspr", "msk144", "hell", "mode_classifier"], choices=list(LIGHT_SPECS.keys()))
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--quantize", action="store_true", help="Apply Dynamic INT8 quantization after ONNX export")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LIGHT TRAINER] Device={device} | Modes={args.modes} | Steps={args.steps}")
    for m in args.modes:
        train_light_mode(m, args.steps, args.batch_size, args.lr, device, args.quantize)


if __name__ == "__main__":
    main()
