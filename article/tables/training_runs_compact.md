### Training runs used in the article (compact)

| Run | System | Dataset | c (k/n) | Train SNR (dB) | Loss | Epochs | Val PSNR | Hours |
|---|---|---|---|---|---|---|---|---|
| `B_cifar_c8_snr1` | B | CIFAR-10 | 8 (1/12) | 1 | MSE | 30 | 21.88 dB @ 1 dB | 0.13 |
| `B_cifar_c8_snr10` | B | CIFAR-10 | 8 (1/12) | 10 | MSE | 30 | 26.20 dB @ 10 dB | 0.14 |
| `B_cifar_c8_snr20` | B | CIFAR-10 | 8 (1/12) | 20 | MSE | 30 | 29.19 dB @ 20 dB | 0.13 |
| `B_cifar_c8_rand` | B | CIFAR-10 | 8 (1/12) | U[0, 20] | MSE | 30 | 25.85 dB @ 10 dB | 0.13 |
| `B_cifar_c16_rand` | B | CIFAR-10 | 16 (1/6) | U[0, 20] | MSE | 30 | 27.39 dB @ 10 dB | 0.13 |
| `C_cifar_c8_rand` | C | CIFAR-10 | 8 (1/12) | U[0, 20] | MSE + 0.03 LPIPS + 3e-05 CE(H1) | 30 | 25.06 dB @ 10 dB | 0.59 |
| `C_cifar_c16_rand` | C | CIFAR-10 | 16 (1/6) | U[0, 20] | MSE + 0.03 LPIPS + 3e-05 CE(H1) | 30 | 26.41 dB @ 10 dB | 0.61 |
| `C_cifar_c8_rand_s0` | C | CIFAR-10 | 8 (1/12) | U[0, 20] | MSE + 0.03 LPIPS | 30 | 25.17 dB @ 10 dB | 0.60 |
| `H1 (ResNet-18)` | helper | CIFAR-10 | - | - | cross-entropy | 60 | 94.48 % test acc. | 0.92 |
| `H2 (MobileNetV2)` | helper | CIFAR-10 | - | - | cross-entropy | 60 | 92.36 % test acc. | 0.84 |
| `B_div2k_c8_rand` | B | DIV2K | 8 (1/12) | U[0, 20] | MSE | 100 | 28.97 dB @ 10 dB | 0.55 |
| `C_div2k_c8_rand` | C | DIV2K | 8 (1/12) | U[0, 20] | MSE + 0.03 LPIPS | 100 | 27.83 dB @ 10 dB | 4.42 |
| `C_div2k_c8_rand_s0.01` | C | DIV2K | 8 (1/12) | U[0, 20] | MSE + 0.03 LPIPS + 0.01 (1 - cos ResNet-50) | 100 | 27.54 dB @ 10 dB | 4.19 |
| `B_div2k_c4_rand` | B | DIV2K | 4 (1/24) | U[0, 20] | MSE | 100 | 27.40 dB @ 10 dB | 0.54 |
| `B_div2k_c2_rand` | B | DIV2K | 2 (1/48) | U[0, 20] | MSE | 100 | 24.83 dB @ 10 dB | 0.54 |

- Compact view of training_runs: same rows and values, only the columns needed in the article (val PSNR = last epoch, at the validation SNR shown; helpers: test accuracy).
