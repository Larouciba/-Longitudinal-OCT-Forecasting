"""
Concat U-Net + 辅助临床监督头。

【动机】
纯影像监督下, 模型只学会"这里会变", 但说不准"往好变还是往坏变"
(实测: 恶化 vs 稳定 p=1.3e-7 但 R² 仅 1.9%; 改善 vs 稳定 完全分不开)。

【做法】
从 U-Net 的瓶颈特征再接一个回归头, 同时预测【未来那次随访的 BCVA / CST】。
这逼着瓶颈表示里必须把"变好"和"变坏"分开编码, 而不只是"会变"。

    Loss = 影像损失 + λ_aux · MSE(预测的未来BCVA/CST, 真实值)

forward 返回 (预测影像, 预测的[BCVA, CST])
"""
import torch
import torch.nn as nn

from .film import ConditionEncoder
from .unet_cond import CondConvBlock, CondDown, CondUp


class UNetConcatAux(nn.Module):
    def __init__(self, k: int = 3, out_ch: int = 1, base_ch: int = 64,
                 cond_dim: int = 5, emb_dim: int = 256):
        super().__init__()
        b = base_ch
        self.cond_dim = cond_dim
        if cond_dim > 0:
            self.cond_enc = ConditionEncoder(scalar_dim=cond_dim, out_dim=emb_dim)
        else:
            self.const = nn.Parameter(torch.zeros(1, emb_dim))

        self.enc1 = CondConvBlock(k,     b,      emb_dim)
        self.enc2 = CondDown(b,     b * 2,  emb_dim)
        self.enc3 = CondDown(b * 2, b * 4,  emb_dim)
        self.enc4 = CondDown(b * 4, b * 8,  emb_dim)
        self.bot  = CondDown(b * 8, b * 16, emb_dim)

        self.dec4 = CondUp(b * 16, b * 8,  emb_dim)
        self.dec3 = CondUp(b * 8,  b * 4,  emb_dim)
        self.dec2 = CondUp(b * 4,  b * 2,  emb_dim)
        self.dec1 = CondUp(b * 2,  b,      emb_dim)

        self.head = nn.Sequential(
            nn.Conv2d(b, out_ch, kernel_size=1),
            nn.Sigmoid(),
        )

        # ── 辅助头: 瓶颈 → 未来的 [BCVA, CST] (都已归一化到 ~[0,1]) ──
        self.aux = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(b * 16, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor, cond_vec: torch.Tensor = None):
        cond = (self.cond_enc(cond_vec) if self.cond_dim > 0
                else self.const.expand(x.size(0), -1))

        e1 = self.enc1(x,  cond)
        e2 = self.enc2(e1, cond)
        e3 = self.enc3(e2, cond)
        e4 = self.enc4(e3, cond)
        bt = self.bot(e4,  cond)

        clin = self.aux(bt)                    # (B, 2) = [BCVA_hat, CST_hat]

        d = self.dec4(bt, e4, cond)
        d = self.dec3(d,  e3, cond)
        d = self.dec2(d,  e2, cond)
        d = self.dec1(d,  e1, cond)
        return self.head(d), clin
