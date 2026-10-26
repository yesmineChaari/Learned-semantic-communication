# Learned Semantic Communication for Image and Video Transmission

INSAT RT5, Futurs Réseaux Mobiles, Subject 07 (2026/2027).

We compare three ways of sending images over a noisy wireless channel with the same symbol budget:

| System | Description | Status |
|---|---|---|
| A | Separated scheme: JPEG + channel coding + modulation | done on Kodak (stage 3) |
| B | Syntactic DeepJSCC, trained with MSE | done (stage 1) |
| C | Semantic DeepJSCC, same network, perceptual + semantic loss | done on CIFAR-10 (stage 2) |

## Project layout

Each Colab stage has its own self-contained folder in `colab_runs/`, holding its notebook and the exact code it ran. A folder is never modified after its runs are done: when the next stage needs code changes, it starts from a copy in a new folder. This keeps the code behind every result available as is.

| Folder | Runs | Status |
|---|---|---|
| `colab_runs/stage1_B_cifar/` | System B on CIFAR-10: runs 1 to 5, mismatch and bandwidth sweeps | done |
| `colab_runs/stage2_C_cifar/` | Helper classifiers H1/H2, re-evaluation of B (last epoch), lambda tuning on a holdout, system C runs 6 and 7, ablation without the semantic term, lambda_s dose-response (runs 8 to 10 skipped) | done |
| `colab_runs/stage3_A_kodak/` | System A on the 24 Kodak images: A-ideal (Shannon bound) and A-practical (5G LDPC + QAM, 5 MCS, via Sionna), same symbol budget as B and C (ratio 1/12) | done |
| `colab_runs/stage4_div2k_kodak/` | Systems B and C trained on DIV2K (random 128x128 crops), lambda tuning of C on the DIV2K validation photos, runs 11 and 12, evaluation of B and C on Kodak with the same budget, noise and metrics as A, figures comparing A, B and C | ready to run |

The outputs of each stage, as produced on Colab, are in `stage<N>_results/` at the root: training logs and configs (`runs/`), result CSVs (`results/`) and figures (`figures/`). Checkpoints and datasets are not in the repository.

Inside a stage folder:

```
semcom/channel.py   power normalization, AWGN channel, Rayleigh fading (extension)
semcom/models.py    DeepJSCC encoder / decoder
semcom/metrics.py   PSNR, SSIM (one value per image)
semcom/paths.py     output path helpers (runs/, results/, figures/, data/ under --out_root)
check_channel.py    sanity check of the channel
train.py            training (writes runs/<name>/)
eval_sweep.py       evaluation over a range of SNRs (writes a CSV)
plots.py            figures from CSVs
requirements.txt    libraries
01_stage1_B_cifar.ipynb   the Colab notebook of this stage
```

## Setup

All commands are run from inside a stage folder, for example:

```bash
cd colab_runs/stage1_B_cifar
pip install -r requirements.txt
```

A GPU is strongly recommended (Google Colab or Kaggle, T4 is enough).

## Conventions

- Pixels are in [0, 1].
- The encoder output is read as pairs (real, imaginary) = complex symbols.
- Average power per complex symbol is normalized to 1.
- Noise variance per complex symbol = 1 / SNR (linear), split equally between real and imaginary parts.
- Bandwidth ratio k/n = c / 96 (c = encoder output channels): c = 8 gives 1/12, c = 16 gives 1/6.

## Running on Google Colab

1. Open the stage notebook (for example `colab_runs/stage1_B_cifar/01_stage1_B_cifar.ipynb`) in Colab and select a T4 GPU (Runtime > Change runtime type).
2. Add a Colab secret named `GH_TOKEN`: a fine-grained GitHub token with read-only access to this repo, with notebook access turned on.
3. Run all.

Outputs go to `/content/drive/MyDrive/semcom_outputs` on Google Drive. After a disconnection, Run all again and training resumes.

## Outputs and resuming

Every script takes `--out_root` (default `.`). Under it:

```
<out_root>/runs/<name>/   one folder per training run
<out_root>/results/       CSVs from eval_sweep.py
<out_root>/figures/       figures from plots.py
<out_root>/data/          datasets
```

Relative `--out`, `--csv` and `--log` paths are resolved under `--out_root`; absolute paths are used as is.

Each run folder holds:

- `config.json`: all settings plus the system letter.
- `log.csv`: one line per epoch.
- `model.pt`: weights with the best validation PSNR, used for evaluation.
- `last.pt`: full state after the latest epoch, saved atomically every epoch.

`--resume` continues from `last.pt`. The settings must match the saved ones, otherwise training stops and lists the differences. If the run is already finished, it does nothing. Without `--resume`, an existing run is never overwritten.

## Reproducing the results

Stage 1 (system B, CIFAR-10):

```bash
cd colab_runs/stage1_B_cifar

# 1. channel sanity check: measured SNR must match target SNR
python check_channel.py

# 2. train system B on CIFAR-10 at ratio 1/12
python train.py --name B_cifar_c8_snr1  --c 8 --snr 1
python train.py --name B_cifar_c8_snr10 --c 8 --snr 10
python train.py --name B_cifar_c8_snr20 --c 8 --snr 20
python train.py --name B_cifar_c8_rand  --c 8 --snr_min 0 --snr_max 20

# 2b. run 5: ratio 1/6, random SNR (for the bandwidth comparison)
python train.py --name B_cifar_c16_rand --c 16 --snr_min 0 --snr_max 20

# 3. evaluate over SNR from -5 to 25 dB
python eval_sweep.py --runs B_cifar_c8_snr1 B_cifar_c8_snr10 B_cifar_c8_snr20 B_cifar_c8_rand \
                     --out results/cifar_B_mismatch.csv

# 4. figures
python plots.py --log runs/B_cifar_c8_snr10/log.csv --out figures/train_B_snr10.png
python plots.py --csv results/cifar_B_mismatch.csv --metric psnr --group train_snr --out figures/B_mismatch_psnr.png
python plots.py --csv results/cifar_B_mismatch.csv --metric ssim --group train_snr --out figures/B_mismatch_ssim.png

# 5. bandwidth sweep: ratio 1/12 vs 1/6, both trained with random SNR
python eval_sweep.py --runs B_cifar_c8_rand B_cifar_c16_rand --out results/cifar_B_bandwidth.csv
python plots.py --csv results/cifar_B_bandwidth.csv --metric psnr --group run --out figures/B_bandwidth_psnr.png
python plots.py --csv results/cifar_B_bandwidth.csv --metric ssim --group run --out figures/B_bandwidth_ssim.png
```

All random seeds are fixed (training seed 42; evaluation noise seeded per SNR and repeat, identical for every model; validation noise is seeded too, so validation PSNR is comparable across epochs).

## Results CSV format

`run, system, c, ratio, channel, train_snr, test_snr, metric, mean, std`

Every system writes this same format so `plots.py` can compare them directly.

## Reference

E. Bourtsoulatze, D. Burth Kurka, D. Gündüz, "Deep Joint Source-Channel Coding for Wireless Image Transmission," IEEE Trans. Cognitive Communications and Networking, 2019.
