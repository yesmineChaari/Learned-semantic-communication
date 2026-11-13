### Tuning of the loss weights of system C

| Dataset | Run | lambda_p | lambda_s | Epochs | Max PSNR drop vs B (dB) | Mean LPIPS | Mean H1 agreement (%) | Mean ResNet-50 feature distance | Result | Selected |
|---|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | `B_tune` | - | - | 30 | 0.00 | 0.2323 | 55.43 | - | reference B | - |
| CIFAR-10 | `C_tune_p0.01_s0.0001` | 0.01 | 0.0001 | 30 | 0.37 | 0.1942 | 73.97 | - | pass | no |
| CIFAR-10 | `C_tune_p0.01_s0.0003` | 0.01 | 0.0003 | 30 | 1.40 | 0.2082 | 74.35 | - | pass | no |
| CIFAR-10 | `C_tune_p0.03_s3e-05` | 0.03 | 3e-05 | 30 | 0.96 | 0.1856 | 72.20 | - | pass | yes |
| CIFAR-10 | `C_tune_p0.03_s0.0001` | 0.03 | 0.0001 | 30 | 1.41 | 0.1905 | 73.78 | - | pass | no |
| CIFAR-10 | `C_tune_p0.03_s0.0003` | 0.03 | 0.0003 | 30 | 1.44 | 0.1925 | 75.48 | - | pass | no |
| CIFAR-10 | `C_tune_p0.1_s0.1` | 0.1 | 0.1 | 30 | 10.80 | 0.5061 | 70.53 | - | fail | no |
| CIFAR-10 | `C_tune_p0.5_s0.1` | 0.5 | 0.1 | 30 | 9.82 | 0.3669 | 69.45 | - | fail | no |
| CIFAR-10 | `C_tune_p1_s0.1` | 1 | 0.1 | 30 | 9.11 | 0.3120 | 68.52 | - | fail | no |
| DIV2K | `B_div2k_tune` | - | - | 25 | 0.00 | 0.3563 | - | 0.1089 | reference B | - |
| DIV2K | `C_div2k_tune_p0.01_s0` | 0.01 | 0 | 25 | -0.00 | 0.3022 | - | 0.0804 | pass | no |
| DIV2K | `C_div2k_tune_p0.03_s0` | 0.03 | 0 | 25 | 0.47 | 0.2977 | - | 0.0819 | pass | yes |
| DIV2K | `C_div2k_tune_p0.03_s0.01` | 0.03 | 0.01 | 25 | 0.82 | 0.3084 | - | 0.0723 | pass | no |
| DIV2K | `C_div2k_tune_p0.03_s0.03` | 0.03 | 0.03 | 25 | 0.95 | 0.3148 | - | 0.0721 | pass | no |
| DIV2K | `C_div2k_tune_p0.03_s0.1` | 0.03 | 0.1 | 25 | 2.46 | 0.3627 | - | 0.0810 | fail | no |
| DIV2K | `C_div2k_tune_p0.1_s0` | 0.1 | 0 | 25 | 1.35 | 0.3149 | - | 0.0930 | pass | no |

- A run passes when its PSNR is at most 2 dB below the reference B run at every tuning SNR (0, 5, 10, 15, 20 dB), the default of tune_report.py (--max_drop).
- CIFAR-10: the last 5000 training images held out from training, 5 noise repeats; DIV2K: the 100 validation images (512x512 centre crops), 2 repeats. Never the test sets.
- Selected = the setting that was then trained in full (lambda_p and lambda_s of the config of C_cifar_c8_rand and C_div2k_c8_rand). The CSV flag 'selected' is not used because the stage 2 reports were made in sub-steps, each with its own winner (the rescaled grid also lists settings that appear in the lambda_s report; the first occurrence is kept).
- H1 agreement is measured with the network used in the C loss on CIFAR-10; the ResNet-50 distance (1 - cos of pooled features) with the network used in the C loss on DIV2K, so neither is an independent referee.
