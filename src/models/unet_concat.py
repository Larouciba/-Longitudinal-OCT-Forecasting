"""
Concat 版时序 U-Net (借鉴 TaDiff: 把 k 张历史图直接 concat 成 k 通道输入)。
比 LSTM 更简单: 历史信息通过输入通道进入网络, 不用循环模块。

forward(x, cond_vec):
    x:        (B, k, H, W)   k 张历史图 concat (最后一通道 = OCT_t)
    cond_vec: (B, cond_dim)  治疗条件; a0 时 cond_dim=0 用可学习常量
"""
import torch
import torch.nn as nn

from .film import ConditionEncoder
from .unet_cond import CondConvBlock, CondDown, CondUp


class UNetConcat(nn.Module):
    def __init__(self, k: int = 3, out_ch: int = 1, base_ch: int = 64,
                 cond_dim: int = 5, emb_dim: int = 256):
        super().__init__()
        b = base_ch
        self.cond_dim = cond_dim
        if cond_dim > 0:
            self.cond_enc = ConditionEncoder(scalar_dim=cond_dim, out_dim=emb_dim)
        else:
            # a0: 无治疗条件 → 用一个可学习常量当 FiLM 条件
            self.const = nn.Parameter(torch.zeros(1, emb_dim))

        self.enc1 = CondConvBlock(k,     b,      emb_dim)   # in_ch = k (concat历史)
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

    def forward(self, x: torch.Tensor, cond_vec: torch.Tensor = None) -> torch.Tensor:
        if self.cond_dim > 0:
            cond = self.cond_enc(cond_vec)                 # (B, emb)
        else:
            cond = self.const.expand(x.size(0), -1)        # a0: 常量条件

        e1 = self.enc1(x,  cond)
        e2 = self.enc2(e1, cond)
        e3 = self.enc3(e2, cond)
        e4 = self.enc4(e3, cond)
        bt = self.bot(e4,  cond)

        d  = self.dec4(bt, e4, cond)
        d  = self.dec3(d,  e3, cond)
        d  = self.dec2(d,  e2, cond)
        d  = self.dec1(d,  e1, cond)
        return self.head(d)
