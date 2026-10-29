"""
UVG video clips: download a few sequences and turn their first frames into small RGB PNGs.

UVG ships each sequence as a 7z holding one raw 8-bit planar YUV 4:2:0 (I420) file of 1920x1080 frames.
We keep only the first n_frames of a few clips and downscale them to 512x288 (both divisible by 4, 16:9),
so that the video experiments run on frames of the same kind as the images of the other systems.
The conversion follows BT.709 limited range (the standard for HD video): Y' in [16,235], Cb/Cr in [16,240],
chroma upsampled by pixel repetition. The downscale is done on the full-resolution float RGB with an
antialiased bicubic filter, then rounded to 8 bits. Frames are stored as PNG in <root>/uvg/<clip>/0001.png...
"""
import os
import shutil
import tempfile
import urllib.request

import numpy as np
import py7zr
import torch
import torch.nn.functional as F
from PIL import Image

UVG_URL = "https://ultravideo.fi/video/{}_1920x1080_120fps_420_8bit_YUV_RAW.7z"
UVG_CLIPS = ("Beauty", "Bosphorus", "Jockey")
UVG_SIZE = (288, 512)           # (H, W) of the stored frames
UVG_SOURCE_SIZE = (1080, 1920)  # (H, W) of the raw frames in the archives


def yuv420_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> torch.Tensor:
    """uint8 planes (H,W), (H/2,W/2), (H/2,W/2) -> (3,H,W) float32 RGB in [0,1], BT.709 limited range."""
    luma = (torch.from_numpy(y).float() - 16.0) / 219.0
    pb = (torch.from_numpy(u).float() - 128.0) / 224.0
    pr = (torch.from_numpy(v).float() - 128.0) / 224.0
    pb = pb.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
    pr = pr.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
    r = luma + 1.5748 * pr
    g = luma - 0.1873 * pb - 0.4681 * pr
    b = luma + 1.8556 * pb
    return torch.stack([r, g, b]).clamp(0.0, 1.0)


def _download(url: str, path: str) -> None:
    """Download url to path (written under a .tmp name first, so a partial download never carries the final name)."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = path + ".tmp"
    with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as f:
        shutil.copyfileobj(response, f, length=1 << 20)
    os.replace(tmp, path)


def _extract_yuv(archive: str, folder: str) -> str:
    """Extract the single .yuv member of the 7z into folder and return its path."""
    with py7zr.SevenZipFile(archive) as z:
        members = [n for n in z.getnames() if n.lower().endswith(".yuv")]
        if len(members) != 1:
            raise RuntimeError(f"{archive} should hold exactly one .yuv file, found {members}")
        z.extract(path=folder, targets=members)
    return os.path.join(folder, members[0])


def _frames_to_png(yuv_path: str, folder: str, n_frames: int, size, source) -> None:
    """Convert the first n_frames of a raw I420 file to size and write them as 0001.png... into folder."""
    h, w = source
    luma_n, chroma_n = h * w, (h // 2) * (w // 2)
    with open(yuv_path, "rb") as f:
        for i in range(n_frames):
            y = np.fromfile(f, np.uint8, luma_n)
            u = np.fromfile(f, np.uint8, chroma_n)
            v = np.fromfile(f, np.uint8, chroma_n)
            if v.size != chroma_n:
                raise RuntimeError(f"{yuv_path} holds only {i} complete frames, {n_frames} requested")
            rgb = yuv420_to_rgb(y.reshape(h, w), u.reshape(h // 2, w // 2), v.reshape(h // 2, w // 2))
            small = F.interpolate(rgb[None], size=size, mode="bicubic", antialias=True, align_corners=False)
            pixels = (small[0].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
            Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(os.path.join(folder, f"{i + 1:04d}.png"))


def _is_valid_clip(folder: str, n_frames: int, size) -> bool:
    """True if folder holds 0001.png..<n_frames>.png (more frames are allowed), each fully decodable with the
    expected size."""
    if not os.path.isdir(folder):
        return False
    expected = [f"{i:04d}.png" for i in range(1, n_frames + 1)]
    if not set(expected) <= set(os.listdir(folder)):
        return False
    try:
        for name in expected:
            with Image.open(os.path.join(folder, name)) as im:
                im.load()
                if im.size != (size[1], size[0]):   # PIL gives (width, height)
                    return False
    except Exception:
        return False
    return True


def prepare_uvg(root: str, clips=UVG_CLIPS, n_frames: int = 60, size=UVG_SIZE, source=UVG_SOURCE_SIZE) -> str:
    """Make <root>/uvg/<clip>/0001.png ... <n_frames>.png for each clip; returns <root>/uvg.
    A clip whose folder already holds at least these n_frames valid PNGs of the right size is skipped (no download)."""
    assert size[0] % 4 == 0 and size[1] % 4 == 0, f"frame size {size} must be divisible by 4"
    top = os.path.join(root, "uvg")
    raw = os.path.join(top, "_raw")
    for clip in clips:
        folder = os.path.join(top, clip)
        if _is_valid_clip(folder, n_frames, size):
            continue
        os.makedirs(raw, exist_ok=True)
        archive = os.path.join(raw, f"{clip}.7z")
        print(f"[uvg] {clip}: downloading", flush=True)
        _download(UVG_URL.format(clip), archive)
        with tempfile.TemporaryDirectory(dir=raw) as scratch:
            print(f"[uvg] {clip}: extracting", flush=True)
            yuv_path = _extract_yuv(archive, scratch)
            print(f"[uvg] {clip}: converting {n_frames} frames to {size[1]}x{size[0]}", flush=True)
            tmp = folder + ".tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            _frames_to_png(yuv_path, tmp, n_frames, size, source)
        os.remove(archive)
        shutil.rmtree(folder, ignore_errors=True)
        os.replace(tmp, folder)   # atomic: a partly converted clip never carries the final name
    shutil.rmtree(raw, ignore_errors=True)
    return top


def load_uvg(root: str, clips=UVG_CLIPS, n_frames: int = 60, size=UVG_SIZE) -> list:
    """[(name, image)] with name '<clip>/<frame:04d>' (frame from 1), clips in the given order then frames in order,
    image (3,H,W) float32 in [0,1]. Calls prepare_uvg first."""
    top = prepare_uvg(root, clips, n_frames, size)
    out = []
    for clip in clips:
        for i in range(1, n_frames + 1):
            with Image.open(os.path.join(top, clip, f"{i:04d}.png")) as im:
                array = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            out.append((f"{clip}/{i:04d}", torch.from_numpy(array).permute(2, 0, 1).contiguous()))
    return out
