import torch
import torch.nn as nn
import torch.nn.functional as F


class HeavyTFDenoiser(nn.Module):
    """Non-causal Complex STFT dual-path denoiser for HF digital/voice modes.
    Exports forward_spec([B, 2, F, T] -> [B, 2, F, T]) to avoid TorchScript complex STFT errors.
    """

    def __init__(self, n_fft=512, hop_length=128, hidden=48, num_layers=2):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))

        self.in_conv = nn.Sequential(
            nn.Conv2d(2, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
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
        self.out_conv = nn.Sequential(
            nn.Conv2d(hidden, hidden // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden // 2, 2, kernel_size=1),
        )

    def stft(self, x):
        spec = torch.stft(
            x, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=self.window, return_complex=True,
        )
        return torch.stack([spec.real, spec.imag], dim=1)

    def istft(self, spec_ri, length):
        spec_c = torch.complex(spec_ri[:, 0], spec_ri[:, 1])
        return torch.istft(
            spec_c, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=self.window, length=length,
        )

    def forward_spec(self, x_ri):
        h = self.in_conv(x_ri)
        B, C, F_bins, T_frames = h.shape
        for f_rnn, t_rnn, nf, nt in zip(self.freq_rnns, self.time_rnns, self.norms_f, self.norms_t):
            hf = h.permute(0, 3, 2, 1).reshape(B * T_frames, F_bins, C)
            hf_out, _ = f_rnn(hf)
            h = h + nf(hf_out).reshape(B, T_frames, F_bins, C).permute(0, 3, 2, 1)

            ht = h.permute(0, 2, 3, 1).reshape(B * F_bins, T_frames, C)
            ht_out, _ = t_rnn(ht)
            h = h + nt(ht_out).reshape(B, F_bins, T_frames, C).permute(0, 3, 1, 2)

        mask = torch.tanh(self.out_conv(h)) * 2.0
        mr, mi = mask[:, 0], mask[:, 1]
        xr, xi = x_ri[:, 0], x_ri[:, 1]
        return torch.stack([xr * mr - xi * mi, xr * mi + xi * mr], dim=1)

    def forward(self, wav):
        x_ri = self.stft(wav)
        y_ri = self.forward_spec(x_ri)
        return self.istft(y_ri, length=wav.shape[-1]), y_ri


class HeavySeqTracker(nn.Module):
    """Non-causal dilated TCN + BiGRU tracker for binary/OOK/FSK modes (cw, rtty, hf300, vhf1200, pkt9600).
    Input: [B, 3, T] (iq_amp features) -> Output: (bit_logits [B, 1, T], gate_logits [B, 1, T])
    """

    def __init__(self, in_ch=3, hidden=64):
        super().__init__()
        self.stem = nn.Conv1d(in_ch, hidden, kernel_size=5, padding=2)
        self.tcn = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, dilation=1), nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2), nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=8, dilation=4), nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=16, dilation=8), nn.GELU(),
        )
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True)
        self.bit_head = nn.Conv1d(hidden, 1, kernel_size=1)
        self.gate_head = nn.Conv1d(hidden, 1, kernel_size=1)

    def forward(self, x):
        h = self.stem(x)
        h = h + self.tcn(h)
        g, _ = self.gru(h.transpose(1, 2))
        h = h + g.transpose(1, 2)
        return self.bit_head(h), self.gate_head(h)


class HeavyFMTracker(nn.Module):
    """Non-causal FM frequency tracker for analog image modes (sstv, wefax).
    Input: [B, 3, T] -> Output: (freq_norm [B, 1, T], gate_logits [B, 1, T])
    """

    def __init__(self, in_ch=3, hidden=64):
        super().__init__()
        self.stem = nn.Conv1d(in_ch, hidden, kernel_size=7, padding=3)
        self.tcn = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, dilation=1), nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2), nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=8, dilation=4), nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=16, dilation=8), nn.GELU(),
        )
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True)
        self.freq_head = nn.Conv1d(hidden, 1, kernel_size=1)
        self.gate_head = nn.Conv1d(hidden, 1, kernel_size=1)

    def forward(self, x):
        h = self.stem(x)
        h = h + self.tcn(h)
        g, _ = self.gru(h.transpose(1, 2))
        h = h + g.transpose(1, 2)
        return self.freq_head(h), self.gate_head(h)


class HeavyModeClassifier(nn.Module):
    """Higher-res 128x128 CNN + BiGRU auto-mode classifier (~27 Hz/bin)."""

    def __init__(self, num_classes=14, hidden=96):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.GELU(), nn.MaxPool2d((4, 2)),
        )
        self.gru = nn.GRU(96 * 8, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, spec):
        # spec: [B, 1, 128, 128]
        h = self.cnn(spec)              # [B, 96, 8, 16]
        B, C, F_r, T_r = h.shape
        seq = h.permute(0, 3, 1, 2).reshape(B, T_r, C * F_r)
        out, _ = self.gru(seq)
        return self.head(out.mean(dim=1))
