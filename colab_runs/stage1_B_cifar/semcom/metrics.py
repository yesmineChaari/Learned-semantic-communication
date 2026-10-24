"""
Quality metrics. All functions take tensors in [0,1] of shape (B,3,H,W)
and return ONE VALUE PER IMAGE (shape (B,)), so we can average them later.
"""
import torch
from pytorch_msssim import ssim as _ssim


def mse(x, x_hat):
    return ((x - x_hat) ** 2).flatten(1).mean(dim=1)


def psnr(x, x_hat):
    # images in [0,1] so the peak value is 1: PSNR = 10*log10(1 / MSE)
    return 10 * torch.log10(1.0 / mse(x, x_hat).clamp_min(1e-10))


def ssim(x, x_hat):
    return _ssim(x, x_hat, data_range=1.0, size_average=False)
