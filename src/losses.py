import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


def _gaussian_kernel(size: int, sigma: float, channels: int) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    kernel = g[:, None] * g[None, :]
    kernel = kernel.expand(channels, 1, size, size)
    return kernel


class SSIMLoss(nn.Module):
    """1 - SSIM, so lower is better (used as a loss term)."""
    def __init__(self, window_size: int = 11, sigma: float = 1.5,
                 C1: float = 0.01 ** 2, C2: float = 0.03 ** 2):
        super().__init__()
        self.window_size = window_size
        self.C1, self.C2 = C1, C2
        self.register_buffer(
            'kernel',
            _gaussian_kernel(window_size, sigma, channels=1),
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pad = self.window_size // 2
        mu1 = F.conv2d(pred,   self.kernel, padding=pad, groups=1)
        mu2 = F.conv2d(target, self.kernel, padding=pad, groups=1)
        mu1_sq, mu2_sq = mu1 ** 2, mu2 ** 2
        mu12   = mu1 * mu2
        sig1   = F.conv2d(pred   ** 2, self.kernel, padding=pad, groups=1) - mu1_sq
        sig2   = F.conv2d(target ** 2, self.kernel, padding=pad, groups=1) - mu2_sq
        sig12  = F.conv2d(pred * target, self.kernel, padding=pad, groups=1) - mu12
        num    = (2 * mu12 + self.C1) * (2 * sig12 + self.C2)
        den    = (mu1_sq + mu2_sq + self.C1) * (sig1 + sig2 + self.C2)
        ssim   = (num / den).mean()
        return 1.0 - ssim


class ReconLoss(nn.Module):
    """
    L1 + alpha * (1 - SSIM)

    blur_sigma > 0 时，SSIM 项在【去噪域】计算(pred/target 都先高斯模糊)——
    即直接优化"去噪域 SSIM"这个评估指标。模糊用 conv2d 实现，可微，梯度能传回。
    L1 项仍在原图域，保证整体重建不跑偏。
    """
    def __init__(self, alpha: float = 0.5, blur_sigma: float = 0.0):
        super().__init__()
        self.alpha      = alpha
        self.l1         = nn.L1Loss()
        self.ssim       = SSIMLoss()
        self.blur_sigma = blur_sigma
        if blur_sigma > 0:
            k = int(2 * round(3 * blur_sigma) + 1)      # 覆盖 ±3σ
            self.blur_pad = k // 2
            self.register_buffer('blur_k',
                                 _gaussian_kernel(k, blur_sigma, channels=1))

    def _blur(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.blur_k, padding=self.blur_pad, groups=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1 = self.l1(pred, target)
        if self.blur_sigma > 0:
            s = self.ssim(self._blur(pred), self._blur(target))
        else:
            s = self.ssim(pred, target)
        return l1 + self.alpha * s


class PerceptualLoss(nn.Module):
    """
    VGG16 feature-space L2 loss (up to relu3_3, layer index 15).
    Grayscale input (1-ch) is broadcast to 3 channels and normalised
    with ImageNet statistics before being fed into VGG.
    Lower is better; scale is ~0.01–0.1 depending on image content.
    """
    def __init__(self):
        super().__init__()
        vgg = tvm.vgg16(weights=tvm.VGG16_Weights.DEFAULT)
        self.features = nn.Sequential(*list(vgg.features)[:16]).eval()
        for p in self.features.parameters():
            p.requires_grad = False
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred3   = (pred.repeat(1, 3, 1, 1)   - self.mean) / self.std
        target3 = (target.repeat(1, 3, 1, 1) - self.mean) / self.std
        return F.mse_loss(self.features(pred3), self.features(target3.detach()))
