import torch
import torch.nn as nn


class PatchDiscriminator(nn.Module):
    """
    Conditional 70×70 PatchGAN discriminator.

    Input : concat(OCT_t, OCT_future) → (B, 2, H, W)
    Output: (B, 1, H', W') patch-level logits  ← no Sigmoid, use BCEWithLogitsLoss

    InstanceNorm is used (not BatchNorm) so each sample is normalised
    independently — important for medical images where batch statistics
    can leak across patients.
    """

    def __init__(self, in_ch: int = 2, base_ch: int = 64):
        super().__init__()

        def blk(ic, oc, stride, norm=True):
            layers: list[nn.Module] = [
                nn.Conv2d(ic, oc, kernel_size=4, stride=stride, padding=1, bias=not norm)
            ]
            if norm:
                layers.append(nn.InstanceNorm2d(oc, affine=True))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *blk(in_ch,        base_ch,      stride=2, norm=False),  # 128×128
            *blk(base_ch,      base_ch * 2,  stride=2),              # 64×64
            *blk(base_ch * 2,  base_ch * 4,  stride=2),              # 32×32
            *blk(base_ch * 4,  base_ch * 8,  stride=1),              # 32×32
            nn.Conv2d(base_ch * 8, 1, kernel_size=4, stride=1, padding=1),  # 31×31
        )

    def forward(self, oct_t: torch.Tensor, oct_future: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([oct_t, oct_future], dim=1))
