"""
Wireless channel simulation.

Conventions used everywhere in this project:
- The encoder outputs a real tensor z of shape (B, C, H, W).
- We read its values in pairs: consecutive pairs (real, imag) form one complex symbol.
  So a sample with N real values carries k = N / 2 complex symbols ("channel uses").
- Average power per complex symbol is fixed to 1 (power constraint).
- SNR is given in dB. Noise variance per complex symbol = 1 / SNR_linear,
  split equally between the real and imaginary parts.
"""
import torch


def num_symbols(z: torch.Tensor) -> int:
    """Number of complex symbols k carried by ONE sample of z."""
    return z[0].numel() // 2


def power_normalize(z: torch.Tensor) -> torch.Tensor:
    """Scale each sample so that its average power per complex symbol is exactly 1.

    For one sample: sum of squares of all real values = sum of |symbol|^2 over k symbols.
    We want that sum to equal k (so the average per symbol is 1).
    """
    B = z.shape[0]
    flat = z.reshape(B, -1)
    k = flat.shape[1] // 2
    norm = flat.norm(dim=1, keepdim=True)            # sqrt(sum of squares), one per sample
    flat = flat * (k ** 0.5) / (norm + 1e-8)          # now sum of squares = k
    return flat.reshape(z.shape)


def _snr_to_sigma(snr_db, z: torch.Tensor) -> torch.Tensor:
    """Noise standard deviation PER REAL DIMENSION, broadcastable to z.

    snr_db can be a Python float (same SNR for the whole batch)
    or a tensor of shape (B,) (a different SNR for each sample).
    """
    snr_db = torch.as_tensor(snr_db, dtype=z.dtype, device=z.device)
    snr_lin = 10 ** (snr_db / 10)
    sigma = torch.sqrt(1.0 / (2.0 * snr_lin))
    if sigma.dim() == 1:                                 # (B,) -> (B,1,1,1)
        sigma = sigma.view(-1, *([1] * (z.dim() - 1)))
    return sigma


def awgn(z: torch.Tensor, snr_db) -> torch.Tensor:
    """Additive White Gaussian Noise channel: y = z + n."""
    sigma = _snr_to_sigma(snr_db, z)
    return z + sigma * torch.randn_like(z)


def rayleigh(z: torch.Tensor, snr_db) -> torch.Tensor:
    """Slow Rayleigh fading (extension, not used for the reported results).

    One complex gain h ~ CN(0, 1) per image (the whole image sees the same fade).
    y = h * x + n. The receiver knows h perfectly and divides by it (equalization).
    """
    B = z.shape[0]
    shape = z.shape
    zc = z.reshape(B, -1, 2)                                      # (B, k, 2) = (real, imag)
    x = torch.complex(zc[..., 0], zc[..., 1])                     # (B, k)
    h = torch.complex(torch.randn(B, 1, device=z.device), torch.randn(B, 1, device=z.device)) / (2 ** 0.5)
    snr_db = torch.as_tensor(snr_db, dtype=z.dtype, device=z.device)
    snr_lin = 10 ** (snr_db / 10)
    sigma = torch.sqrt(1.0 / (2.0 * snr_lin))
    if sigma.dim() == 1:
        sigma = sigma.view(-1, 1)
    n = torch.complex(torch.randn_like(x.real), torch.randn_like(x.real)) * sigma
    y = h * x + n
    x_hat = y / h                                                  # zero-forcing equalization
    return torch.stack([x_hat.real, x_hat.imag], dim=-1).reshape(shape)


def channel(z: torch.Tensor, snr_db, kind: str = "awgn") -> torch.Tensor:
    if kind == "awgn":
        return awgn(z, snr_db)
    if kind == "rayleigh":
        return rayleigh(z, snr_db)
    raise ValueError(f"unknown channel {kind}")
