"""
Temporal coding of video latents over an AWGN channel: keyframes plus selective residual updates.

The scheme works on the power-normalized latents z_t (c, H, W) of a DeepJSCC encoder (the model is
the frame-by-frame one, unchanged). A clip is processed on its own (the state resets at its first
frame). Frame t is a keyframe if t % gop == 0, a P-frame otherwise.
  Keyframe  z_t is sent as is: y_t = z_t + sigma * n_t, k complex symbols. The transmitter keeps the
            clean copy s = z_t as its model of the receiver state.
  P-frame   d = z_t - s is cut into blocks of BLOCK x BLOCK latent positions (all c channels). The
            n_sel = round(p * n_blocks) blocks of largest energy are sent as g * d_sel, where
            g = sqrt(m) / ||d_sel|| gives the m = 64 * n_sel sent complex symbols an average power of
            exactly 1, like every system. The receiver adds the noisy, rescaled update at the sent
            positions: y_t = y_{t-1} + mask * (g * d_sel + sigma * n_t) / g. The transmitter updates
            s = s + d_sel. Block indices and g are side information, charged in symbols.
Assumptions: no feedback (the transmitter tracks the CLEAN receiver state, it does not see the
noise); the block indices (bitmap or list, whichever is shorter) and the 32-bit gain g are received
without error, charged at the Shannon rate log2(1 + SNR) bits per symbol (same idealization as
A-ideal); the noise of frame t is its own draw n_t, used at the sent positions only. With
n_sel = 0 nothing is sent (y_t = y_{t-1}, 0 symbols). With d_sel = 0 the gain is undefined, so the
update is skipped but the symbols are still charged (fixed rate).
"""
import math

import torch

from semcom.channel import _snr_to_sigma

BLOCK = 4                     # side of a block, in latent positions
BLOCK_SYMBOLS_PER_CHANNEL = BLOCK * BLOCK // 2   # complex symbols per channel in a block
GAIN_BITS = 32                # bits describing g
MIN_NORM = 1e-12              # below this the residual is treated as zero


def block_energy(d: torch.Tensor) -> torch.Tensor:
    """Energy (H/BLOCK, W/BLOCK) of each block of a residual d (c, H, W)."""
    c, h, w = d.shape
    sq = d.pow(2).sum(dim=0)
    return sq.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).sum(dim=(1, 3))


def block_mask(energy: torch.Tensor, n_sel: int, shape: tuple) -> torch.Tensor:
    """Float mask (c, H, W): 1 on the n_sel blocks of largest energy, 0 elsewhere."""
    flat = torch.zeros(energy.numel(), dtype=energy.dtype, device=energy.device)
    flat[torch.topk(energy.reshape(-1), n_sel).indices] = 1.0
    blocks = flat.reshape(energy.shape)
    pixels = blocks.repeat_interleave(BLOCK, dim=0).repeat_interleave(BLOCK, dim=1)
    return pixels.expand(shape).contiguous()


def side_bits(n_sel: int, n_blocks: int) -> int:
    """Bits of side information of a P-frame: block bitmap or index list (the shorter) plus the gain."""
    if n_sel == 0:
        return 0
    return min(n_blocks, n_sel * math.ceil(math.log2(n_blocks))) + GAIN_BITS


def side_symbols(bits: int, snr_db: float) -> int:
    """Complex symbols that carry `bits` at the Shannon rate log2(1 + SNR) bits per symbol."""
    if bits == 0:
        return 0
    return math.ceil(bits / math.log2(1 + 10 ** (snr_db / 10)))


def transmit_clip(z: torch.Tensor, noise: torch.Tensor, snr_db: float, gop: int, p: float) -> tuple:
    """Send one clip. z (T, c, H, W): power-normalized latents. noise (T, c, H, W): standard normal
    draws, one per frame. Returns (y, symbols): the received latents (T, c, H, W) and the number of
    complex symbols spent on each frame (a list of T ints, side information included)."""
    sigma = _snr_to_sigma(snr_db, z)
    k = z[0].numel() // 2
    n_blocks = (z.shape[2] // BLOCK) * (z.shape[3] // BLOCK)
    n_sel = round(p * n_blocks)
    m = n_sel * BLOCK_SYMBOLS_PER_CHANNEL * z.shape[1]
    ys, symbols = [], []
    for t in range(z.shape[0]):
        if t % gop == 0:
            y, state = z[t] + sigma * noise[t], z[t]
            symbols.append(k)
        else:
            y = ys[-1]
            if n_sel == 0:
                symbols.append(0)
            else:
                d = z[t] - state
                mask = block_mask(block_energy(d), n_sel, d.shape)
                d_sel = d * mask
                norm = float(d_sel.norm())
                if norm >= MIN_NORM:
                    g = math.sqrt(m) / norm
                    y = y + mask * (g * d_sel + sigma * noise[t]) / g
                    state = state + d_sel
                symbols.append(m + side_symbols(side_bits(n_sel, n_blocks), snr_db))
        ys.append(y)
    return torch.stack(ys), symbols
