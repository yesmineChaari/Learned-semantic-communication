"""
Quality metrics. All functions take tensors in [0,1] of shape (B,3,H,W)
and return ONE VALUE PER IMAGE (shape (B,)), so we can average them later.
"""
import lpips
import torch
from pytorch_msssim import ssim as _ssim


def mse(x, x_hat):
    return ((x - x_hat) ** 2).flatten(1).mean(dim=1)


def psnr(x, x_hat):
    # images in [0,1] so the peak value is 1: PSNR = 10*log10(1 / MSE)
    return 10 * torch.log10(1.0 / mse(x, x_hat).clamp_min(1e-10))


def ssim(x, x_hat):
    return _ssim(x, x_hat, data_range=1.0, size_average=False)


def build_lpips(device):
    """Frozen LPIPS (VGG) in eval mode. Building it draws random numbers (layer initialisation,
    overwritten by the pretrained weights), so the RNG state is restored afterwards: creating
    it never changes the noise or data order of a run."""
    cuda_devices = [torch.device(device)] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        net = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
    net.requires_grad_(False)
    return net


def lpips_dist(x, x_hat, model):
    """LPIPS distance per image, shape (B,). Inputs in [0,1] (rescaled to [-1,1] here); lower is better."""
    return model(x, x_hat, normalize=True).flatten()


def agreement(x, x_hat, classifier):
    """100 if the classifier gives the same class for x_hat as for x, else 0 (the mean is a percentage)."""
    same = classifier(x_hat).argmax(dim=1) == classifier(x).argmax(dim=1)
    return 100.0 * same.float()


def accuracy(x_hat, y, classifier):
    """100 if the classifier gives the true class y for x_hat, else 0 (the mean is a percentage)."""
    return 100.0 * (classifier(x_hat).argmax(dim=1) == y).float()
