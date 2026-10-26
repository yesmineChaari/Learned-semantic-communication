"""
Frozen ResNet-50 feature extractor used as the label-free semantic term of the training loss
(DIV2K has no labels). It is a training signal only: it is NOT used for evaluation, where the
referees are CLIP and EfficientNet-B0 (a different network than the one the loss optimises, so
the evaluation cannot be gamed by the loss).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import ResNet50_Weights


class ResNet50Features(nn.Module):
    """Frozen torchvision ResNet-50 (IMAGENET1K_V1). forward(x): x (B,3,H,W) in [0,1] ->
    ImageNet normalisation -> (B, 2048) features after global average pooling.
    No resizing: works on 128x128 crops and larger."""

    def __init__(self, device="cpu"):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1
        # Building draws random numbers (layer initialisation, overwritten by the pretrained
        # weights): restore the RNG state so that creating it never changes a run (cf. build_lpips).
        cuda_devices = [torch.device(device)] if torch.device(device).type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            net = torchvision.models.resnet50(weights=weights)
        net.fc = nn.Identity()
        self.net = net.to(device).eval().requires_grad_(False)
        t = weights.transforms()
        self.register_buffer("mean", torch.tensor(t.mean, device=device).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(t.std, device=device).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        """Stay in eval mode whatever the parent does: a parent .train() call must never put the
        BatchNorm layers in training mode (they would use batch statistics and update their
        running statistics, which breaks the frozen feature extractor)."""
        super().train(False)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)


def feature_distance(x: torch.Tensor, x_hat: torch.Tensor, net: ResNet50Features) -> torch.Tensor:
    """1 - cosine similarity of net(x) and net(x_hat), one value per image (B,).
    Gradients flow to x_hat; the features of x are computed without gradient."""
    with torch.no_grad():
        f = net(x)
    f_hat = net(x_hat)
    return 1.0 - F.cosine_similarity(f, f_hat, dim=1)
