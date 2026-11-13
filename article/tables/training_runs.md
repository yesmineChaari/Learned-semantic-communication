### Training runs used in the article

| Run | Stage | System | Dataset | Train image size | c | k/n | Train SNR (dB) | Loss | Epochs | Iterations | Batch | Final validation result | Training time (h) | GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `B_cifar_c8_snr1` | 1 | B | CIFAR-10 | 32x32 | 8 | 1/12 | 1 | MSE | 30 | 23,430 | 64 | 21.88 dB @ 1 dB | 0.13 | Colab T4 (*) |
| `B_cifar_c8_snr10` | 1 | B | CIFAR-10 | 32x32 | 8 | 1/12 | 10 | MSE | 30 | 23,430 | 64 | 26.20 dB @ 10 dB | 0.14 | Colab T4 (*) |
| `B_cifar_c8_snr20` | 1 | B | CIFAR-10 | 32x32 | 8 | 1/12 | 20 | MSE | 30 | 23,430 | 64 | 29.19 dB @ 20 dB | 0.13 | Colab T4 (*) |
| `B_cifar_c8_rand` | 1 | B | CIFAR-10 | 32x32 | 8 | 1/12 | U[0, 20] | MSE | 30 | 23,430 | 64 | 25.85 dB @ 10 dB | 0.13 | Colab T4 (*) |
| `B_cifar_c16_rand` | 1 | B | CIFAR-10 | 32x32 | 16 | 1/6 | U[0, 20] | MSE | 30 | 23,430 | 64 | 27.39 dB @ 10 dB | 0.13 | Colab T4 (*) |
| `C_cifar_c8_rand` | 2 | C | CIFAR-10 | 32x32 | 8 | 1/12 | U[0, 20] | MSE + 0.03 LPIPS + 3e-05 CE(H1) | 30 | 23,430 | 64 | 25.06 dB @ 10 dB | 0.59 | Colab T4 (*) |
| `C_cifar_c16_rand` | 2 | C | CIFAR-10 | 32x32 | 16 | 1/6 | U[0, 20] | MSE + 0.03 LPIPS + 3e-05 CE(H1) | 30 | 23,430 | 64 | 26.41 dB @ 10 dB | 0.61 | Colab T4 (*) |
| `C_cifar_c8_rand_s0` | 2 | C | CIFAR-10 | 32x32 | 8 | 1/12 | U[0, 20] | MSE + 0.03 LPIPS | 30 | 23,430 | 64 | 25.17 dB @ 10 dB | 0.60 | Colab T4 (*) |
| `H1 (ResNet-18)` | 2 | helper | CIFAR-10 | 32x32 | - | - | - | cross-entropy | 60 | 23,460 | 128 | 94.48 % test acc. | 0.92 | Colab T4 (*) |
| `H2 (MobileNetV2)` | 2 | helper | CIFAR-10 | 32x32 | - | - | - | cross-entropy | 60 | 23,460 | 128 | 92.36 % test acc. | 0.84 | Colab T4 (*) |
| `B_div2k_c8_rand` | 4 | B | DIV2K | 128x128 crops | 8 | 1/12 | U[0, 20] | MSE | 100 | 40,000 | 32 | 28.97 dB @ 10 dB | 0.55 | Kaggle T4 (*) |
| `C_div2k_c8_rand` | 4 | C | DIV2K | 128x128 crops | 8 | 1/12 | U[0, 20] | MSE + 0.03 LPIPS | 100 | 40,000 | 32 | 27.83 dB @ 10 dB | 4.42 | Kaggle T4 (*) |
| `C_div2k_c8_rand_s0.01` | 4 | C | DIV2K | 128x128 crops | 8 | 1/12 | U[0, 20] | MSE + 0.03 LPIPS + 0.01 (1 - cos ResNet-50) | 100 | 40,000 | 32 | 27.54 dB @ 10 dB | 4.19 | Kaggle T4 (*) |
| `B_div2k_c4_rand` | 6 | B | DIV2K | 128x128 crops | 4 | 1/24 | U[0, 20] | MSE | 100 | 40,000 | 32 | 27.40 dB @ 10 dB | 0.54 | Kaggle T4 (*) |
| `B_div2k_c2_rand` | 6 | B | DIV2K | 128x128 crops | 2 | 1/48 | U[0, 20] | MSE | 100 | 40,000 | 32 | 24.83 dB @ 10 dB | 0.54 | Kaggle T4 (*) |

- (*) The GPU model is not printed in any committed log or config. The platform is certain (out_root of the config: Google Drive means Colab, /kaggle/working means Kaggle). The T4 is the GPU named in the notebook instructions (Colab: 'a Tesla T4'; Kaggle: accelerator 'GPU T4 x2', one GPU used by train.py) and is consistent with the epoch times; it is not verified run by run.
- Iterations = epochs x batches per epoch (drop_last: 50000 // batch for CIFAR-10; 800 images x crops per image // batch for DIV2K, checked against the console line 'iterations per epoch'; helpers have no drop_last, so ceil(50000 / batch)).
- Final validation result: val PSNR of the last epoch at the validation SNR of the log (middle of the training range, or the fixed training SNR); CIFAR-10 helpers: test accuracy of the last epoch.
- Training time = sum of the 'seconds' column of log.csv (wall clock of each epoch including its validation). Set-up, downloads and the time lost in an interrupted session are not included, and a resumed run cannot be told from an uninterrupted one in the log. Every log has exactly one row per epoch and the per-epoch times are steady, so no restart shows in the numbers.
- Stage 1 runs also appear in stage2_results/runs/: config.json and log.csv are byte-identical in both copies (checked by the script); the stage 2 copy is read.
