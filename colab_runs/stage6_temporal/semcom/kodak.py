"""
Kodak (24 lossless 768x512 photos, some in portrait 512x768): download and load as tensors.

Images are kept at full size and orientation (both sizes are divisible by 4). kodak_mean gives the
per-channel mean colour used as the replacement of a lost image, mean_image expands it to a full image.
"""
import os
import urllib.request

import numpy as np
import torch
from PIL import Image

KODAK_URL = "https://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"
N_KODAK = 24
SIZES = {(768, 512), (512, 768)}   # PIL (width, height)


def _is_valid(path: str) -> bool:
    """True if path is an image PIL can fully decode with a Kodak size."""
    try:
        with Image.open(path) as im:
            im.load()
            return im.size in SIZES
    except Exception:
        return False


def download_kodak(root: str) -> str:
    """Download the 24 Kodak PNGs into <root>/kodak/ (files already there and valid are skipped)."""
    folder = os.path.join(root, "kodak")
    os.makedirs(folder, exist_ok=True)
    for i in range(1, N_KODAK + 1):
        path = os.path.join(folder, f"kodim{i:02d}.png")
        if os.path.isfile(path) and _is_valid(path):
            continue
        request = urllib.request.Request(KODAK_URL.format(i), headers={"User-Agent": "Mozilla/5.0"})
        tmp = path + ".tmp"
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as f:
            f.write(response.read())
        if not _is_valid(tmp):
            os.remove(tmp)
            raise RuntimeError(f"downloaded {KODAK_URL.format(i)} but it is not a valid Kodak image")
        os.replace(tmp, path)   # atomic: a partial download never carries the final name
    return folder


def load_kodak(root: str, n_images=None) -> list:
    """[(name, image)] in file order, image (3,H,W) float32 in [0,1]; n_images keeps only the first ones."""
    folder = download_kodak(root)
    names = sorted(f for f in os.listdir(folder) if f.endswith(".png"))[:n_images]
    out = []
    for name in names:
        with Image.open(os.path.join(folder, name)) as im:
            array = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        out.append((os.path.splitext(name)[0], torch.from_numpy(array).permute(2, 0, 1).contiguous()))
    return out


def kodak_mean(images) -> torch.Tensor:
    """Per-channel mean over all pixels of all given images, shape (3,1,1). images: [(name, (3,H,W))]."""
    total = sum(img.sum(dim=(1, 2), dtype=torch.float64) for _, img in images)
    count = sum(img.shape[1] * img.shape[2] for _, img in images)
    return (total / count).float().view(3, 1, 1)


def mean_image(mean: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Constant image (3,h,w) of the given (3,1,1) colour (what the receiver shows for a lost image)."""
    return mean.expand(3, h, w).clone()
