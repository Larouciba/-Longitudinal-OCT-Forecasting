"""
时序 U-Net (借鉴 Sampathkumar 的 LSTM 纵向建模)。

设计要点(为了保住 SSIM 又能加历史信息):
  - U-Net 的空间输入仍是【最近一张 OCT_t】→ skip connection 复制能力保留 → SSIM 基础不掉
  - 一个共享 CNN + LSTM 把【整段历史序列】编码成"病情轨迹"向量
  - 轨迹向量 与 治疗条件 融合后, 作为 FiLM 条件注入 U-Net 每一层
"""
import torch
import torch.nn as nn

from .film import ConditionEncoder
from .unet_cond import CondConvBlock, CondDown, CondUp


class HistoryEncoder(nn.Module):
    """
    每张历史 OCT → 共享 CNN 特征;整段序列 → LSTM → 轨迹向量。
    输入 history: (B, k, 1, H, W)   输出: (B, out_dim)
    """
    def __init__(self, feat_dim: int = 128, out_dim: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),  # 128
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(), # 64
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),# 32
            nn.AdaptiveAvgPool2d(1),                                                   # (B*k,128,1,1)
        )
        self.proj = nn.Linear(128, feat_dim)
        self.lstm = nn.LSTM(feat_dim, out_dim, batch_first=True)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        B, k, C, H, W = history.shape
        x = history.reshape(B * k, C, H, W)
        f = self.cnn(x).flatten(1)          # (B*k, 128)
        f = self.proj(f).reshape(B, k, -1)  # (B, k, feat_dim)
        out, (h_n, c_n) = self.lstm(f)      # h_n: (1, B, out_dim)
        return h_n[-1]                      # (B, out_dim) 最后隐状态 = 轨迹向量


class UNetTemporal(nn.Module):
    """
    时序条件 U-Net。forward(history, cond_vec):
      history:  (B, k, 1, H, W)   过去k次随访 (最后一张=OCT_t)
      cond_vec: (B, 5)            治疗条件
    """
    def __init__(self, in_ch: int = 1, out_ch: int = 1, base_ch: int = 64,
                 cond_dim: int = 5, emb_dim: int = 256):
        super().__init__()
        b = base_ch
        self.cond_dim = cond_dim
        self.hist_enc = HistoryEncoder(feat_dim=128, out_dim=emb_dim)
        # a0 (cond_dim=0): 只用 LSTM 历史轨迹; a1-a3: 历史 + 治疗条件
        if cond_dim > 0:
            self.cond_enc = ConditionEncoder(scalar_dim=cond_dim, out_dim=emb_dim)
            fuse_in = emb_dim * 2
        else:
            self.cond_enc = None
            fuse_in = emb_dim
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, emb_dim), nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        self.enc1 = CondConvBlock(in_ch, b,      emb_dim)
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

    def forward(self, history: torch.Tensor, cond_vec: torch.Tensor = None) -> torch.Tensor:
        x = history[:, -1]                        # (B,1,H,W) 最近一张 OCT_t = 空间输入
        hist_vec = self.hist_enc(history)         # (B, emb)
        if self.cond_dim > 0:
            treat = self.cond_enc(cond_vec)       # (B, emb)
            cond  = self.fuse(torch.cat([hist_vec, treat], dim=-1))  # (B, emb)
        else:
            cond  = self.fuse(hist_vec)           # a0: 只用历史轨迹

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
