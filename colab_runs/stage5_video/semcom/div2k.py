"""
DIV2K (800 train + 100 valid high resolution photos, about 2040 px on the long side): download and load crops.

Design:
- prepare_div2k downloads the official zips and converts every PNG once into an uint8 HWC .npy file. Reading a crop
  from a memory-mapped .npy touches only the pixels needed, whereas decoding a 2K PNG for each sample is far too slow,
  and keeping 800 decoded images in RAM (about 10 GB) is not possible on Colab with several workers.
- All randomness (crop position, flip) comes from the torch global RNG only, so a DataLoader seeded with
  torch.manual_seed gives the same crops on every run (each worker is seeded from the base seed by PyTorch).
"""
import io
import os
import urllib.request
import zipfile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

DIV2K_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/{}.zip"
SPLITS = {"train": "DIV2K_train_HR", "valid": "DIV2K_valid_HR"}   # zip stem == folder name inside the zip
N_IMAGES = {"train": 800, "valid": 100}
CHUNK = 4 * 1024 * 1024


def _download(url: str, path: str) -> None:
    """Stream url to path through a .tmp file, so a partial download never carries the final name."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = path + ".tmp"
    with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as f:
        while True:
            chunk = response.read(CHUNK)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)


def prepare_div2k(root: str, splits=("train", "valid")) -> None:
    """Download <root>/<stem>.zip if missing and write <root>/npy/<split>/<name>.npy (uint8 HWC RGB) for each image.

    PNGs are decoded straight from the zip (no extracted copy on disk). Idempotent: existing zips and .npy are skipped.
    """
    os.makedirs(root, exist_ok=True)
    for split in splits:
        stem = SPLITS[split]
        zip_path = os.path.join(root, stem + ".zip")
        out_dir = os.path.join(root, "npy", split)
        os.makedirs(out_dir, exist_ok=True)
        if len([f for f in os.listdir(out_dir) if f.endswith(".npy")]) >= N_IMAGES[split]:
            print(f"[div2k] {split}: {N_IMAGES[split]} npy files already there")
            continue
        if not os.path.isfile(zip_path):
            print(f"[div2k] {split}: downloading {DIV2K_URL.format(stem)}")
            _download(DIV2K_URL.format(stem), zip_path)
        print(f"[div2k] {split}: converting PNGs to npy")
        with zipfile.ZipFile(zip_path) as zf:
            members = sorted(n for n in zf.namelist() if n.lower().endswith(".png"))
            for i, member in enumerate(members, 1):
                name = os.path.splitext(os.path.basename(member))[0]
                target = os.path.join(out_dir, name + ".npy")
                if not os.path.isfile(target):
                    with Image.open(io.BytesIO(zf.read(member))) as im:
                        array = np.asarray(im.convert("RGB"), dtype=np.uint8)
                    tmp = target + ".tmp.npy"   # np.save would append .npy to another suffix
                    np.save(tmp, array)
                    os.replace(tmp, target)
                if i % 100 == 0:
                    print(f"[div2k] {split}: {i}/{len(members)}")


def _list_npy(root: str, split: str, n_images) -> list:
    """Sorted .npy paths of a split (first n_images if given); clear error if prepare_div2k was not run."""
    folder = os.path.join(root, "npy", split)
    names = sorted(f for f in os.listdir(folder) if f.endswith(".npy")) if os.path.isdir(folder) else []
    if len(names) < N_IMAGES[split]:
        raise FileNotFoundError(
            f"{folder} has {len(names)} .npy files, expected {N_IMAGES[split]}: call prepare_div2k(root) first")
    return [os.path.join(folder, n) for n in names[:n_images]]


def _to_tensor(patch: np.ndarray) -> torch.Tensor:
    """uint8 HWC array (or memmap slice) -> float32 CHW tensor in [0,1]."""
    return torch.from_numpy(np.ascontiguousarray(patch)).permute(2, 0, 1).float() / 255


class DIV2KCrops(Dataset):
    """Training set: len = n_images * crops_per_image, item i uses image i % n_images.

    Returns (x, 0) with x (3,crop,crop) float32 in [0,1]: a uniformly random crop and a horizontal flip with p = 0.5.
    The 0 is a dummy label so that `for x, y in loader` works unchanged.
    """

    def __init__(self, root: str, split: str = "train", crops_per_image: int = 16, crop: int = 128, n_images=None):
        self.paths = _list_npy(root, split, n_images)
        self.crops_per_image = crops_per_image
        self.crop = crop

    def __len__(self) -> int:
        return len(self.paths) * self.crops_per_image

    def __getitem__(self, i: int):
        image = np.load(self.paths[i % len(self.paths)], mmap_mode="r")
        h, w, _ = image.shape
        assert self.crop <= h and self.crop <= w, f"crop {self.crop} larger than image {h}x{w}"
        top = int(torch.randint(0, h - self.crop + 1, (1,)))
        left = int(torch.randint(0, w - self.crop + 1, (1,)))
        x = _to_tensor(image[top:top + self.crop, left:left + self.crop])
        if torch.rand(1).item() < 0.5:
            x = x.flip(-1)
        return x, 0


class DIV2KVal(Dataset):
    """Validation: the deterministic center crop (crop x crop) of each image of the split, returns (x, 0)."""

    def __init__(self, root: str, split: str = "valid", crop: int = 512, n_images=None):
        self.paths = _list_npy(root, split, n_images)
        self.crop = crop

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        image = np.load(self.paths[i], mmap_mode="r")
        h, w, _ = image.shape
        assert self.crop <= h and self.crop <= w, f"crop {self.crop} larger than image {h}x{w}"
        top, left = (h - self.crop) // 2, (w - self.crop) // 2
        return _to_tensor(image[top:top + self.crop, left:left + self.crop]), 0
