import math
import torch
import torch.nn as nn


class SinusoidalEmbedding(nn.Module):
    """
    把标量（如 Δweek）编码成高维向量，和 diffusion model 的 timestep embedding 一样。
    让模型能区分"隔4周"和"隔100周"的细微差别。
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,) scalar
        device = x.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=device) / (half - 1)
        )
        args = x[:, None] * freqs[None, :]        # (B, half)
        return torch.cat([args.sin(), args.cos()], dim=-1)  # (B, dim)


class FiLM(nn.Module):
    """
    Feature-wise Linear Modulation.
    把条件向量变成每层特征图的 scale(γ) 和 shift(β)。
    公式：output = γ * x + β
    """
    def __init__(self, cond_dim: int, feature_channels: int):
        super().__init__()
        self.gamma = nn.Linear(cond_dim, feature_channels)
        self.beta  = nn.Linear(cond_dim, feature_channels)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x:    (B, C, H, W)
        # cond: (B, cond_dim)
        γ = self.gamma(cond).view(-1, x.size(1), 1, 1)
        β = self.beta(cond).view(-1, x.size(1), 1, 1)
        return γ * x + β


class ConditionEncoder(nn.Module):
    """
    把所有条件输入（Δweek、cohort、BCVA、CST等）编码成统一的条件向量。
    A1 只用 Δweek，A2/A3 可以传更多。
    """
    def __init__(self, scalar_dim: int, out_dim: int = 256, sin_dim: int = 64):
        super().__init__()
        # Δweek 用 sinusoidal embedding，其余标量直接 concat
        self.sin_emb = SinusoidalEmbedding(sin_dim)
        in_dim = sin_dim + (scalar_dim - 1) if scalar_dim > 1 else sin_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, cond_vec: torch.Tensor) -> torch.Tensor:
        # cond_vec: (B, scalar_dim)
        # 第一列永远是 Δweek（归一化后）
        delta = self.sin_emb(cond_vec[:, 0])        # (B, sin_dim)
        if cond_vec.shape[1] > 1:
            rest = cond_vec[:, 1:]                  # (B, scalar_dim-1)
            emb  = torch.cat([delta, rest], dim=-1)
        else:
            emb = delta
        return self.mlp(emb)                        # (B, out_dim)
