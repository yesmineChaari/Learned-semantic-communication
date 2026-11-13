### Channel sanity check (check_channel.py)

| Check | Target | Measured | Error |
|---|---|---|---|
| Complex symbols per image (c = 8, 32x32) | 256 | 256 | - |
| Power per symbol before normalization | - | 67.695 | - |
| Power per symbol after normalization | 1.0000 | 1.0000 | +0.0000 |
| Measured SNR at -5 dB (dB) | -5.00 | -5.06 | -0.06 |
| Measured SNR at 0 dB (dB) | 0.00 | 0.02 | +0.02 |
| Measured SNR at 5 dB (dB) | 5.00 | 5.01 | +0.01 |
| Measured SNR at 10 dB (dB) | 10.00 | 9.96 | -0.04 |
| Measured SNR at 15 dB (dB) | 15.00 | 15.09 | +0.09 |
| Measured SNR at 20 dB (dB) | 20.00 | 20.06 | +0.06 |

- Output of check_channel.py run from colab_runs/stage6_temporal/ with a fixed seed (torch.manual_seed(0)); raw output in channel_check.txt.
