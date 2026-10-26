"""
Training loss of system C (semantic DeepJSCC):

  L = MSE(x, x_hat) + lambda_p * LPIPS(x, x_hat) + lambda_s * S(x, x_hat, y)

with two forms of the semantic term S:
  sem="ce"   (CIFAR, labels available): S = CE(H1(x_hat), y), H1 the frozen helper classifier.
  sem="feat" (DIV2K, no labels):        S = 1 - cos(f(x), f(x_hat)), f the frozen ResNet-50
                                        penultimate features (semcom.features).

LPIPS (VGG) and the semantic network are frozen: they only shape the gradient that reaches
x_hat, and through it the encoder and decoder. Images are in [0,1].
ResNet-50 is a training signal only and is not used for evaluation: the referees are CLIP and
EfficientNet-B0, which are different networks, so the evaluation cannot be gamed by the loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .classifiers import load_frozen
from .features import ResNet50Features, feature_distance
from .metrics import build_lpips, lpips_dist, mse


class SemanticLoss(nn.Module):
    def __init__(self, lambda_p: float, lambda_s: float, device, sem: str = "ce", helper_path: str = None):
        super().__init__()
        if sem not in ("ce", "feat"):
            raise ValueError(f"sem must be 'ce' or 'feat', got {sem!r}")
        if sem == "ce" and helper_path is None:
            raise ValueError("sem='ce' needs helper_path (checkpoint of the frozen helper classifier)")
        self.lambda_p = lambda_p
        self.lambda_s = lambda_s
        self.sem = sem
        # LPIPS and ResNet-50 restore the RNG state themselves (fork_rng). The CIFAR helper is
        # loaded exactly as in stages 2 and 3 (outside fork_rng), so a CIFAR run is unchanged.
        self.lpips_net = build_lpips(device)
        if sem == "ce":
            self.helper = load_frozen(helper_path, device)
        else:
            self.feat_net = ResNet50Features(device)

    def per_image(self, x, x_hat, y=None) -> dict:
        """The three terms, one value per image (B,). y is ignored when sem="feat"."""
        if self.sem == "ce":
            sem = F.cross_entropy(self.helper(x_hat), y, reduction="none")
        else:
            sem = feature_distance(x, x_hat, self.feat_net)
        return {"mse": mse(x, x_hat),
                "lpips": lpips_dist(x, x_hat, self.lpips_net),
                "sem": sem}

    def weighted(self, parts: dict):
        """Weighted sum of the terms (works on per-image values or on batch means)."""
        return parts["mse"] + self.lambda_p * parts["lpips"] + self.lambda_s * parts["sem"]

    def forward(self, x, x_hat, y=None):
        """Total loss (batch mean) and the detached batch means of its components, for logging."""
        parts = {k: v.mean() for k, v in self.per_image(x, x_hat, y).items()}
        return self.weighted(parts), {k: v.item() for k, v in parts.items()}
