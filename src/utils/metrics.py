import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    mse = F.mse_loss(pred, target).item()
    if mse == 0:
        return float('inf')
    return 10 * torch.log10(torch.tensor(max_val ** 2 / mse)).item()


def ssim_score(pred: torch.Tensor, target: torch.Tensor,
               window_size: int = 11, sigma: float = 1.5) -> float:
    """Scalar SSIM value in [0,1]."""
    from losses import SSIMLoss
    loss_fn = SSIMLoss(window_size, sigma).to(pred.device)
    with torch.no_grad():
        return (1.0 - loss_fn(pred, target)).item()
