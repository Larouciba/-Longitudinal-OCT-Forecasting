import torch
import torch.nn as nn
from .film import FiLM, ConditionEncoder


class CondConvBlock(nn.Module):
    """
    Conv block with FiLM injected RIGHT AFTER GroupNorm (before activation).
    GroupNorm doesn't wash out per-sample conditioning the way BatchNorm does,
    because GN normalizes per-sample spatially, not across the batch.
    Pattern: Conv → GN → FiLM → SiLU → Conv → GN → FiLM → SiLU
    """
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, num_groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(num_groups, out_ch)
        self.film1 = FiLM(cond_dim, out_ch)

        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups, out_ch)
        self.film2 = FiLM(cond_dim, out_ch)

        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.act(self.film1(self.norm1(self.conv1(x)), cond))
        x = self.act(self.film2(self.norm2(self.conv2(x)), cond))
        return x


class PlainConvBlock(nn.Module):
    """Encoder block — no conditioning needed."""
    def __init__(self, in_ch: int, out_ch: int, num_groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_ch),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = PlainConvBlock(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class CondDown(nn.Module):
    """Downsampling block with FiLM conditioning — mirrors CondUp for the encoder."""
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = CondConvBlock(in_ch, out_ch, cond_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x), cond)


class CondUp(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = CondConvBlock(in_ch, out_ch, cond_dim)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, cond: torch.Tensor):
        x = self.up(x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x, cond)


class UNetConditioned(nn.Module):
    """
    FiLM-conditioned U-Net with GroupNorm — properly preserves per-sample
    conditioning signal through the decoder.

    cond_dim:
      A1: 1  (Δweek)
      A2: 3  (Δweek + cohort one-hot 2D)
      A3: 5  (Δweek + cohort + BCVA + CST)
    """
    def __init__(self, in_ch: int = 1, out_ch: int = 1,
                 base_ch: int = 64, cond_dim: int = 1, emb_dim: int = 256):
        super().__init__()
        b = base_ch
        self.cond_enc = ConditionEncoder(scalar_dim=cond_dim, out_dim=emb_dim)

        # Encoder — FiLM in every block so condition shapes features from the start
        self.enc1 = CondConvBlock(in_ch, b,      emb_dim)
        self.enc2 = CondDown(b,     b * 2,  emb_dim)
        self.enc3 = CondDown(b * 2, b * 4,  emb_dim)
        self.enc4 = CondDown(b * 4, b * 8,  emb_dim)
        self.bot  = CondDown(b * 8, b * 16, emb_dim)

        # Decoder — every block gets conditioning
        self.dec4 = CondUp(b * 16, b * 8,  emb_dim)
        self.dec3 = CondUp(b * 8,  b * 4,  emb_dim)
        self.dec2 = CondUp(b * 4,  b * 2,  emb_dim)
        self.dec1 = CondUp(b * 2,  b,      emb_dim)

        self.head = nn.Sequential(
            nn.Conv2d(b, out_ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        cond = self.cond_enc(cond_vec)

        e1 = self.enc1(x,  cond)
        e2 = self.enc2(e1, cond)
        e3 = self.enc3(e2, cond)
        e4 = self.enc4(e3, cond)
        b  = self.bot(e4,  cond)

        d  = self.dec4(b,  e4, cond)
        d  = self.dec3(d,  e3, cond)
        d  = self.dec2(d,  e2, cond)
        d  = self.dec1(d,  e1, cond)
        return self.head(d)
