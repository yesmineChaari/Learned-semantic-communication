"""
STEP 1 sanity check: does the channel really produce the SNR we ask for?

We create random "encoder outputs", normalize their power, pass them through AWGN,
then MEASURE the signal power and the noise power and compare with the target SNR.
If the measured SNR does not match the requested one, everything later is wrong.

Run:  python check_channel.py
"""
import torch

from semcom.channel import power_normalize, awgn, num_symbols

torch.manual_seed(0)

# Pretend this is the encoder output for 16 images of 32x32 with c=8:
# shape (16, 8, 8, 8) -> 512 real values per image -> k = 256 complex symbols
z = torch.randn(16, 8, 8, 8) * 5 + 3          # deliberately wrong scale and offset
print(f"k = {num_symbols(z)} complex symbols per image")
print(f"power per symbol BEFORE normalization: {(z.reshape(16, -1) ** 2).sum(1).mean() / num_symbols(z):.3f}")

x = power_normalize(z)
p_per_symbol = (x.reshape(16, -1) ** 2).sum(1) / num_symbols(x)
print(f"power per symbol AFTER normalization:  {p_per_symbol.mean():.4f}  (must be 1.0000)\n")

print(f"{'target SNR (dB)':>16} | {'measured SNR (dB)':>18}")
print("-" * 38)
for snr_db in [-5, 0, 5, 10, 15, 20]:
    y = awgn(x, snr_db)
    noise = y - x
    signal_power = (x ** 2).sum() / (x.numel() / 2)    # per complex symbol
    noise_power = (noise ** 2).sum() / (x.numel() / 2)  # per complex symbol
    measured = 10 * torch.log10(signal_power / noise_power)
    print(f"{snr_db:>16} | {measured.item():>18.2f}")
