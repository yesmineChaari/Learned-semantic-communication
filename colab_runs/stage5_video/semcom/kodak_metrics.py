"""
Evaluation metrics for Kodak, one value per image (shape (B,)) from batches (B,3,H,W) in [0,1].

What each one measures:
  psnr, ms_ssim   pixel fidelity and multi-scale structural similarity (ms_ssim in [0,1]).
  lpips           perceptual distance (VGG), lower is better.
  clip            semantic similarity: cosine between CLIP (ViT-B/32, LAION-2B) image embeddings of
                  x and x_hat, higher is better.
  agree_effb0     task-level semantic agreement: 100 if an ImageNet EfficientNet-B0 gives the same
                  top-1 class for x_hat and x, else 0 (the mean is a percentage).

EfficientNet-B0 is deliberately a different network from the ResNet-50 used inside the semantic loss
of system C on DIV2K: it is an independent referee, so a gain cannot come from C having trained
against the very network that judges it. CLIP is independent of both and measures semantic similarity
without any class list.

Networks are frozen, in eval mode and built inside fork_rng, so building them never changes the RNG
state (noise and data order of a run). Preprocessing is done on tensors, without a PIL round trip.
"""
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from pytorch_msssim import ms_ssim as _ms_ssim
from torchvision.transforms import InterpolationMode

from semcom.metrics import build_lpips, lpips_dist, psnr

CLIP_MODEL, CLIP_PRETRAINED, CLIP_SIZE = "ViT-B-32", "laion2b_s34b_b79k", 224
EFFB0_WEIGHTS = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1


def resize_crop(x: torch.Tensor, resize: int, crop: int, mode: str) -> torch.Tensor:
    """Resize the shorter side to `resize` (antialiased), then center crop crop x crop. x: (B,3,H,W)."""
    h, w = x.shape[-2:]
    scale = resize / min(h, w)
    size = (max(resize, round(h * scale)), max(resize, round(w * scale)))
    x = F.interpolate(x, size=size, mode=mode, antialias=True, align_corners=False)
    top, left = (size[0] - crop) // 2, (size[1] - crop) // 2
    return x[..., top:top + crop, left:left + crop]


def _normalize(x: torch.Tensor, mean, std) -> torch.Tensor:
    mean = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


class KodakMetrics:
    """Builds LPIPS, CLIP and EfficientNet-B0 once; call per_image(x, x_hat) for all the metrics."""

    def __init__(self, device):
        self.device = device
        cuda_devices = [torch.device(device)] if torch.device(device).type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            self.lpips = build_lpips(device)
            clip_model, _, _ = open_clip.create_model_and_transforms(CLIP_MODEL, pretrained=CLIP_PRETRAINED)
            self.clip = clip_model.to(device).eval().requires_grad_(False)
            self.effb0 = torchvision.models.efficientnet_b0(weights=EFFB0_WEIGHTS).to(device).eval().requires_grad_(False)
        eff = EFFB0_WEIGHTS.transforms()   # resize size, crop size, interpolation and statistics of the weights
        self.eff_resize, self.eff_crop = eff.resize_size[0], eff.crop_size[0]
        self.eff_mode = {InterpolationMode.BICUBIC: "bicubic", InterpolationMode.BILINEAR: "bilinear"}[eff.interpolation]
        self.eff_mean, self.eff_std = eff.mean, eff.std
        self.classes = EFFB0_WEIGHTS.meta["categories"]

    @torch.no_grad()
    def clip_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """L2-normalized CLIP image embeddings (B,512) of images in [0,1]."""
        x = resize_crop(x.clamp(0, 1), CLIP_SIZE, CLIP_SIZE, "bicubic")
        z = self.clip.encode_image(_normalize(x, OPENAI_DATASET_MEAN, OPENAI_DATASET_STD))
        return F.normalize(z.float(), dim=-1)

    @torch.no_grad()
    def effb0_top1(self, x: torch.Tensor) -> torch.Tensor:
        """EfficientNet-B0 top-1 ImageNet class index (B,) of images in [0,1]."""
        x = resize_crop(x.clamp(0, 1), self.eff_resize, self.eff_crop, self.eff_mode)
        return self.effb0(_normalize(x, self.eff_mean, self.eff_std)).argmax(dim=1)

    @torch.no_grad()
    def reference(self, x: torch.Tensor) -> dict:
        """CLIP embeddings and EfficientNet top-1 labels of the originals, computed once and reused."""
        return {"clip": self.clip_embedding(x), "label": self.effb0_top1(x)}

    @torch.no_grad()
    def per_image(self, x: torch.Tensor, x_hat: torch.Tensor, ref=None) -> dict:
        """All metrics, each a tensor (B,). ref = self.reference(x) avoids recomputing the originals."""
        ref = self.reference(x) if ref is None else ref
        x_hat = x_hat.clamp(0, 1)
        return {
            "psnr": psnr(x, x_hat),
            "ms_ssim": _ms_ssim(x, x_hat, data_range=1.0, size_average=False),
            "lpips": lpips_dist(x, x_hat, self.lpips),
            "clip": (ref["clip"] * self.clip_embedding(x_hat)).sum(dim=-1),
            "agree_effb0": 100.0 * (self.effb0_top1(x_hat) == ref["label"]).float(),
        }
