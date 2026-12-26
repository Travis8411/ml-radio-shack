import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 7, d: int = 1):
        super().__init__()
        pad = (k - 1) * d // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=pad, dilation=d),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=k, padding=pad, dilation=d),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AFSKPreFilterNet(nn.Module):
    """Lightweight 1D U-Net returning (mark_logit, gate_logit) for AFSK packet recovery."""

    def __init__(self, in_ch: int = 3, base_ch: int = 48):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base_ch, k=7)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, k=7)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, k=5)

        self.bot = ConvBlock(base_ch * 4, base_ch * 4, k=5, d=2)

        self.dec3 = ConvBlock(base_ch * 8, base_ch * 2, k=5)
        self.dec2 = ConvBlock(base_ch * 4, base_ch, k=7)
        self.dec1 = ConvBlock(base_ch * 2, base_ch, k=7)

        self.mark_head = nn.Conv1d(base_ch, 1, kernel_size=1)
        self.gate_head = nn.Conv1d(base_ch, 1, kernel_size=1)

    def forward(self, iq_amp: torch.Tensor):
        e1 = self.enc1(iq_amp)
        e2 = self.enc2(F.avg_pool1d(e1, 2))
        e3 = self.enc3(F.avg_pool1d(e2, 2))

        b = self.bot(F.avg_pool1d(e3, 2))

        d3 = F.interpolate(b, size=e3.shape[-1], mode="linear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(d3, size=e2.shape[-1], mode="linear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[-1], mode="linear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.mark_head(d1), self.gate_head(d1)
