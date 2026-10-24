"""
Training loss of system C (semantic DeepJSCC):

  L = MSE(x, x_hat) + lambda_p * LPIPS(x, x_hat) + lambda_s * CE(H1(x_hat), y)

LPIPS (VGG) and the helper classifier H1 are frozen: they only shape the gradient that reaches
x_hat, and through it the encoder and decoder. Images are in [0,1].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .classifiers import load_frozen
from .metrics import build_lpips, lpips_dist, mse


class SemanticLoss(nn.Module):
    def __init__(self, helper_path: str, lambda_p: float, lambda_s: float, device):
        super().__init__()
        self.lambda_p = lambda_p
        self.lambda_s = lambda_s
        self.lpips_net = build_lpips(device)
        self.helper = load_frozen(helper_path, device)

    def per_image(self, x, x_hat, y) -> dict:
        """The three terms, one value per image (B,)."""
        return {"mse": mse(x, x_hat),
                "lpips": lpips_dist(x, x_hat, self.lpips_net),
                "ce": F.cross_entropy(self.helper(x_hat), y, reduction="none")}

    def weighted(self, parts: dict):
        """Weighted sum of the terms (works on per-image values or on batch means)."""
        return parts["mse"] + self.lambda_p * parts["lpips"] + self.lambda_s * parts["ce"]

    def forward(self, x, x_hat, y):
        """Total loss (batch mean) and the detached batch means of its components, for logging."""
        parts = {k: v.mean() for k, v in self.per_image(x, x_hat, y).items()}
        return self.weighted(parts), {k: v.item() for k, v in parts.items()}
