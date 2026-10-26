"""
System A: classical separated scheme (JPEG + 5G LDPC + QAM over AWGN).

Two variants share the same symbol budget k (complex symbols per image):
- A-practical: the image is JPEG-compressed at the highest quality that fits the bit budget of
  one modulation and coding scheme (MCS), protected by a 5G NR LDPC code, mapped to QAM and sent
  through our own `channel.awgn`. The receiver demaps, decodes and decompresses the JPEG.
- A-ideal: a capacity-achieving code, so the budget is the Shannon bound k * log2(1 + SNR) bits.

Every MCS uses codewords of n = 6144 coded bits: it divides k * m exactly for k = 98,304 and
196,608 with m = 2, 4, 6, so every MCS transmits exactly k symbols with no padding of symbols.
The "lost image" rule (what to score when the JPEG cannot be decoded) is applied by the caller.
"""
import io
import math
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import Demapper, Mapper

from semcom import channel

N_CW = 6144  # coded bits per LDPC codeword, same for every MCS


@dataclass(frozen=True)
class MCS:
    """Modulation order m (bits per QAM symbol) and code rate rate_num / rate_den."""
    name: str
    m: int
    rate_num: int
    rate_den: int

    @property
    def info_per_cw(self) -> int:
        """Information bits carried by one codeword."""
        assert (N_CW * self.rate_num) % self.rate_den == 0
        return N_CW * self.rate_num // self.rate_den

    @property
    def rate(self) -> float:
        return self.rate_num / self.rate_den


MCS_TABLE = {s.name: s for s in [
    MCS("QPSK-1/2", 2, 1, 2),
    MCS("QPSK-3/4", 2, 3, 4),
    MCS("16QAM-1/2", 4, 1, 2),
    MCS("16QAM-3/4", 4, 3, 4),
    MCS("64QAM-2/3", 6, 2, 3),
]}


def num_codewords(k: int, mcs: MCS) -> int:
    """Number of codewords needed to fill exactly k QAM symbols."""
    assert (k * mcs.m) % N_CW == 0, f"k*m = {k * mcs.m} is not a multiple of {N_CW}"
    return k * mcs.m // N_CW


def info_budget(k: int, mcs: MCS) -> int:
    """Information bits (JPEG payload) that fit in k symbols with this MCS."""
    return num_codewords(k, mcs) * mcs.info_per_cw


def ideal_budget(k: int, snr_db: float) -> int:
    """A-ideal budget in bits: Shannon capacity of the complex AWGN channel over k symbols."""
    return math.floor(k * math.log2(1 + 10 ** (snr_db / 10)))


# ---------------------------------------------------------------- JPEG

def to_uint8_image(img: torch.Tensor) -> Image.Image:
    """(3, H, W) float in [0, 1] -> 8-bit RGB PIL image."""
    arr = (img.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr, "RGB")


def jpeg_encode(img: torch.Tensor, quality: int) -> bytes:
    """Baseline JPEG with optimized Huffman tables and default chroma subsampling."""
    buf = io.BytesIO()
    to_uint8_image(img).save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def jpeg_table(img: torch.Tensor, qualities=range(1, 96)) -> dict:
    """Encode the image at every quality once, so fitting many budgets is a lookup."""
    pil = to_uint8_image(img)
    table = {}
    for q in qualities:
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=q, optimize=True)
        table[q] = buf.getvalue()
    return table


def jpeg_fit(table: dict, budget_bits: int):
    """Highest quality whose file fits the budget. Returns (bytes, quality), or (None, None).

    File size is not guaranteed monotone in quality, so every entry is checked.
    """
    fitting = [q for q, data in table.items() if len(data) * 8 <= budget_bits]
    if not fitting:
        return None, None
    q = max(fitting)
    return table[q], q


def jpeg_decode(data: bytes, size_hw: tuple):
    """Decode JPEG bytes to a (3, H, W) float tensor in [0, 1].

    Returns None if decoding fails or the decoded size is not size_hw. Truncated files are
    rejected because Pillow's default (ImageFile.LOAD_TRUNCATED_IMAGES = False) is left untouched.
    """
    try:
        pil = Image.open(io.BytesIO(data))
        pil.load()
        pil = pil.convert("RGB")
    except Exception:
        return None
    if (pil.height, pil.width) != tuple(size_hw):
        return None
    arr = np.asarray(pil, dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


# ---------------------------------------------------------------- bits <-> bytes

def bytes_to_bits(data: bytes, n_bits: int, device) -> torch.Tensor:
    """Bytes to a float 0/1 tensor of length n_bits (MSB first), zero padded."""
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    assert len(bits) <= n_bits, f"{len(bits)} bits do not fit in {n_bits}"
    out = np.zeros(n_bits, dtype=np.float32)
    out[:len(bits)] = bits
    return torch.from_numpy(out).to(device)


def bits_to_bytes(bits: torch.Tensor, n_bytes: int) -> bytes:
    """First n_bytes bytes of a 0/1 tensor (MSB first)."""
    b = bits.reshape(-1)[:n_bytes * 8].round().to(torch.uint8).cpu().numpy()
    return np.packbits(b).tobytes()


# ---------------------------------------------------------------- link

def sionna_device(device) -> str:
    """Device name in Sionna's form: 'cpu' or 'cuda:<index>' (Sionna rejects a bare 'cuda')."""
    d = torch.device(device)
    if d.type == "cpu":
        return "cpu"
    return f"cuda:{d.index if d.index is not None else torch.cuda.current_device()}"


class LinkSim:
    """5G LDPC + QAM link for one MCS on one device (built once, reused for all images)."""

    def __init__(self, mcs: MCS, device, num_iter: int = 20):
        self.mcs = mcs
        self.device = device = sionna_device(device)
        self.encoder = LDPC5GEncoder(k=mcs.info_per_cw, n=N_CW, num_bits_per_symbol=mcs.m, device=device)
        self.decoder = LDPC5GDecoder(self.encoder, num_iter=num_iter, hard_out=True,
                                     return_infobits=True, device=device)
        self.mapper = Mapper("qam", mcs.m, device=device)
        self.demapper = Demapper("app", "qam", mcs.m, device=device)

    @torch.no_grad()
    def transmit(self, info_bits: torch.Tensor, snr_db: float, chunk: int = 256) -> torch.Tensor:
        """(n_cw, info_per_cw) float bits -> decoded hard bits of the same shape.

        Noise is drawn from the torch global RNG of the tensor's device (the caller seeds it).
        Codewords are processed `chunk` at a time to bound memory.
        """
        no = 10 ** (-snr_db / 10)  # noise variance per complex symbol (symbol power is 1)
        out = []
        for part in info_bits.split(chunk):
            x = self.mapper(self.encoder(part))                          # (c, n/m) complex64
            z = channel.awgn(torch.view_as_real(x), snr_db)              # (c, n/m, 2)
            y = torch.view_as_complex(z.contiguous())
            out.append(self.decoder(self.demapper(y, no)))
        return torch.cat(out)


def send_image_practical(jpeg: bytes, k: int, sim: LinkSim, snr_db: float, device) -> bytes:
    """Send a JPEG file over the link and return the received bytes.

    The JPEG is zero padded to exactly num_codewords(k, mcs) codewords. The receiver is assumed
    to know the JPEG length (side information, not counted in the budget), so it keeps only the
    first len(jpeg) received bytes.
    """
    n_cw = num_codewords(k, sim.mcs)
    bits = bytes_to_bits(jpeg, n_cw * sim.mcs.info_per_cw, device).reshape(n_cw, sim.mcs.info_per_cw)
    rx = sim.transmit(bits, snr_db)
    return bits_to_bytes(rx, len(jpeg))
