# Learned Semantic Communication for Image and Video Transmission

An end-to-end study of deep joint source-channel coding (DeepJSCC) for sending images and video over a noisy wireless channel, compared against a classical digital link built from JPEG, 5G NR LDPC codes and QAM.

Three transmitters share the same channel, the same symbol budget and the same seeded noise:

| System | What it is |
|---|---|
| **A, separated** | JPEG + 5G NR LDPC + QAM, simulated with NVIDIA Sionna. *A-practical* runs the real link (5 modulation and coding schemes, real decoding). *A-ideal* gets error-free bits at the Shannon capacity and perfect SNR knowledge: an upper bound, not a real system. |
| **B, syntactic DeepJSCC** | A convolutional autoencoder whose latent is sent directly as complex channel symbols, trained with MSE. |
| **C, semantic DeepJSCC** | The same network as B, trained with MSE + LPIPS + an optional semantic feature term. Only the loss differs from B. |

The study scales from CIFAR-10 to high-resolution photos (DIV2K for training, Kodak for testing), then to video (UVG), and ends with a temporal video coder that reuses the image models and sends only the parts of the latent that change.

## Highlights

- **No cliff effect.** Every digital MCS of A works perfectly above its threshold and loses the whole image below it. B and C degrade gracefully as the SNR drops.
- **Perceptual quality for little PSNR.** On CIFAR-10, C improves LPIPS and gains 13 to 16 points of agreement with an independent classifier at low SNR, for at most 1.3 dB of PSNR. At a bandwidth ratio of 1/12 it matches B at 1/6 on classifier agreement up to 10 dB.
- **High-resolution photos.** On Kodak, C has the best LPIPS up to 10 dB and a better CLIP score than B at every SNR. A-practical loses every image below 1.5 dB.
- **Video.** On UVG the ranking is the same as on Kodak. Learned schemes flicker more than the ideal digital link.
- **Temporal coding.** Keyframes plus top-p latent block updates save 21 to 56% of the channel symbols at the quality of frame-by-frame B at a quarter of the budget, with no retraining. The gain disappears on fast motion (Jockey).

<p align="center">
  <img src="stage4_results/figures/kodak_ABC_psnr_main.png" width="48%" alt="PSNR on Kodak versus SNR for A-ideal, A-practical, B and C">
  <img src="stage4_results/figures/kodak_ABC_lpips.png" width="48%" alt="LPIPS on Kodak versus SNR for A-ideal, A-practical, B and C">
</p>
<p align="center">
  <img src="stage4_results/figures/kodak_visual_grid.png" width="90%" alt="Reconstructions of a Kodak image by B and C at several SNRs">
</p>
<p align="center">
  <img src="stage6_results/figures/F11_rate_psnr.png" width="60%" alt="Quality versus channel symbols per frame for the temporal video coder">
</p>

## How it works

### Channel and fair comparison

| Rule | Where in the code |
|---|---|
| Same number of complex channel symbols k for A, B and C (k = c x H x W / 32, bandwidth ratio k/n = c / 96) | `semcom/models.py`, budget functions in `semcom/separated.py` |
| Average power 1 per complex symbol | `power_normalize` in `semcom/channel.py`, used by every system |
| AWGN with noise variance 1 / SNR per complex symbol, split equally between real and imaginary parts | `semcom/channel.py` |
| Same noise realisation: the generator is reset with `1000 x repeat + int(10 x SNR)` before sending | every evaluation script and the demo |
| Metrics computed per image, then averaged | `semcom/metrics.py`, `semcom/kodak_metrics.py` |
| Networks that judge meaning (classifier H2, CLIP, EfficientNet-B0) never appear in a training loss | `semcom/classifiers.py`, `semcom/kodak_metrics.py` |
| The last-epoch model is evaluated, never a hand-picked checkpoint | `load_run` in the evaluation scripts |

### DeepJSCC (B and C)

```
  image --> encoder --> power normalization --> AWGN channel --> decoder --> image
            (5 conv layers)   (power 1 per symbol)   (adds noise)    (5 transposed conv layers)
```

- 143,443 parameters at c = 8. Fully convolutional, so one trained model handles any image size.
- B: `train.py --loss mse`. C: `train.py --loss semantic`, loss in `semcom/losses.py`. The semantic term uses a frozen classifier (CIFAR-10) or frozen ResNet-50 features (DIV2K).
- Trained with an SNR drawn uniformly in [0, 20] dB, so a single model serves every channel condition.

### Separated digital link (A)

```
  image --> JPEG --> LDPC (5G NR) --> QAM --> AWGN --> demapping --> LDPC decoding --> JPEG decoding --> image
```

- The JPEG quality is the highest one whose file fits the bit budget of the chosen MCS.
- If decoding fails, the image counts as lost.
- A-ideal skips the link and receives `k log2(1 + SNR)` bits without errors.

### Temporal video coder

```
  frame 0          frames 1 .. N-1                                 frame N
  keyframe:        update: send only the fraction p of latent      keyframe ...
  send everything  blocks that changed most since the last frame
```

- Reuses the trained encoder and decoder of B or C as they are.
- The side information telling the receiver which blocks were updated is counted in the rate.
- With N = 1 it reduces exactly to frame-by-frame transmission (checked at full scale: identical to within 1e-7 dB).

## Repository layout

```
colab_runs/
  stage1_B_cifar/        B on CIFAR-10: channel check, train/test SNR mismatch, bandwidth 1/12 vs 1/6
  stage2_C_cifar/        C on CIFAR-10: helper classifiers, loss-weight tuning, ablation, dose-response
  stage3_A_kodak/        A on Kodak: link check, A-ideal, A-practical (5 MCS)
  stage4_div2k_kodak/    B and C trained on DIV2K, A, B and C compared on Kodak
  stage5_video/          A, B and C frame by frame on 3 UVG clips
  stage6_temporal/       temporal video coder and rate gain against frame by frame
stage1_results/ ... stage6_results/
                         outputs of each experiment: run configs and logs, result CSVs, figures, console logs
demo/                    interactive web demo and the two trained models it uses (B and C)
```

Each experiment folder is self-contained: its notebook, its scripts, its own copy of the `semcom/` library and its `requirements.txt`. A folder is frozen once its runs are done, and the next experiment starts from a copy. The code next to each result is therefore exactly the code that produced it. The most complete version is `colab_runs/stage6_temporal/`.

Checkpoints (`*.pt`), archives and datasets are not tracked, except the two demo models.

### Code in `colab_runs/stage6_temporal/`

```
  notebook  (*.ipynb)    installs, then calls the scripts with their arguments; no logic
     |
  scripts   (*.py)       one experiment each: train, evaluate, check or plot
     |
  library   (semcom/)    systems, channel, losses, metrics, datasets
```

| File | Role |
|---|---|
| `train.py` | Train B or C (`--loss mse` or `--loss semantic`) on CIFAR-10 or DIV2K, resumable |
| `train_classifier.py` | Train the CIFAR-10 helper classifiers H1 (ResNet-18, used in the loss of C) and H2 (MobileNetV2, evaluation only) |
| `eval_sweep.py` | Evaluate runs over a range of SNRs on CIFAR-10 or DIV2K validation |
| `eval_separated.py`, `eval_kodak.py` | Evaluate A, then B and C, on Kodak with the same budget, noise and metrics |
| `eval_video.py`, `eval_temporal.py` | Frame-by-frame and temporal evaluation on UVG, with per-frame CSVs |
| `check_channel.py`, `check_separated.py` | Sanity checks of the channel and of the digital link |
| `tune_report.py`, `rate_gain.py` | Loss-weight selection from holdout sweeps, rate saving of the temporal coder |
| `plots.py`, `plot_video_frames.py`, `plot_temporal.py`, `make_*_grid.py` | Every figure, built from CSVs only |
| `semcom/channel.py` | Power normalization, AWGN (Rayleigh fading available) |
| `semcom/models.py` | DeepJSCC encoder and decoder |
| `semcom/separated.py` | JPEG + 5G LDPC + QAM link via Sionna |
| `semcom/temporal.py` | Keyframes plus selective latent block updates |
| `semcom/losses.py`, `semcom/features.py`, `semcom/classifiers.py` | Loss of C and the frozen networks it uses |
| `semcom/metrics.py`, `semcom/kodak_metrics.py` | PSNR, SSIM, MS-SSIM, LPIPS, CLIP score, classifier agreement |
| `semcom/div2k.py`, `semcom/kodak.py`, `semcom/uvg.py`, `semcom/paths.py` | Dataset download and preparation, output paths |

## Getting started

```bash
git clone <this repo>
cd colab_runs/stage6_temporal
pip install -r requirements.txt
export PYTHONUTF8=1          # Windows only
```

A T4-class GPU is enough for training. The checks below run on a CPU in a few minutes. Datasets are downloaded on first use: CIFAR-10 (torchvision), Kodak, DIV2K (`semcom.div2k.prepare_div2k`) and three UVG clips (`semcom.uvg.prepare_uvg`, about 2.3 GB).

### Quick checks

1. **Channel.** `python check_channel.py` prints the power per symbol (1.00) and the measured SNR, within about 0.1 dB of the target from -5 to 20 dB.
2. **Model, budget and power.**

   ```bash
   python -c "
   import torch
   from semcom.models import DeepJSCC
   from semcom.channel import power_normalize, num_symbols
   m = DeepJSCC(c=8).eval(); x = torch.rand(2, 3, 128, 128)
   with torch.no_grad(): z = power_normalize(m.encoder(x)); y = m(x, 10.0)
   k = num_symbols(z)
   print('k', k, 'k/n', k / (3*128*128), 'power', float(z[0].pow(2).sum() / k), 'range', float(y.min()), float(y.max()), 'params', sum(p.numel() for p in m.parameters()))"
   ```

   Expected: `k 4096`, `k/n 0.0833`, `power 1.0`, a range inside [0, 1], `params 143443`.
3. **Temporal coder reduces to frame by frame when N = 1.**

   ```bash
   python -c "
   import torch
   from semcom.channel import power_normalize
   from semcom.temporal import transmit_clip
   z = power_normalize(torch.randn(6, 8, 72, 128)); n = torch.randn_like(z)
   y, sym = transmit_clip(z, n, 5.0, gop=1, p=0.3)
   sigma = (1 / (2 * 10 ** 0.5)) ** 0.5
   print(torch.allclose(y, z + sigma * n), sym[0] == z[0].numel() // 2)"
   ```

   Expected: `True True`.
4. **Training end to end.** `python train.py --name debug --epochs 2 --subset 5000 --out_root /tmp/semcom` trains B on CIFAR-10 for two short epochs. `runs/debug/` then holds `config.json`, `log.csv` and `last.pt`. Re-running the same command refuses to overwrite the run.
5. **Digital link** (needs Sionna). `python check_separated.py --n_cw 16 --snrs 0 2 4 6 8 10 12 14 16 --out_root /tmp/semcom` checks the QAM power, uncoded QPSK against the theoretical bit error rate, and the block error rate of each MCS.

### Typical workflow

```
  train.py  -->  runs/<name>/last.pt  -->  eval_*.py  -->  results/*.csv  -->  plots.py  -->  figures/*.png
```

```bash
python train.py --name B_cifar_c8_rand --c 8 --snr_min 0 --snr_max 20 --out_root $OUT
python eval_sweep.py --runs B_cifar_c8_rand --out results/cifar_B.csv --out_root $OUT
python plots.py --csv results/cifar_B.csv --metric psnr --group run --out figures/B_psnr.png --out_root $OUT
```

Every script takes `--out_root` and writes under it to `runs/`, `results/`, `figures/` and `data/`. A run folder holds `config.json`, a per-epoch `log.csv` and `last.pt`, saved atomically every epoch. `--resume` continues an interrupted run after checking that the settings match.

## Interactive demo (CPU)

`demo/app.py` is a Gradio app that runs A, B and C live with the same budget and the same noise, using the two trained DIV2K models in `demo/models/` (1.7 MB each).

```bash
pip install -r demo/requirements.txt
python demo/app.py --prepare_uvg    # once: downloads and converts the Bosphorus clip (about 0.7 GB)
python demo/app.py                  # http://127.0.0.1:7860
```

- **Send one image**: a Kodak image (or your own) at a chosen SNR through A-ideal, A-practical, B and C, with PSNR, MS-SSIM, LPIPS, CLIP and a classifier label for each.
- **SNR sweep**: PSNR and LPIPS from -5 to 25 dB, showing the cliff of A and the graceful degradation of B and C.
- **Video**: 60 Bosphorus frames sent frame by frame and with the temporal coder at a chosen keyframe period N and update fraction p.

## Reproducing the results

Each experiment notebook contains the exact commands, in order, that produced the matching `stage<N>_results/` folder:

| Experiment | Notebook | Platform |
|---|---|---|
| 1. B on CIFAR-10 | `colab_runs/stage1_B_cifar/01_stage1_B_cifar.ipynb` | Colab |
| 2. C on CIFAR-10 | `colab_runs/stage2_C_cifar/02_stage2_C_cifar.ipynb` | Colab (one tuning step also on Kaggle) |
| 3. A on Kodak | `colab_runs/stage3_A_kodak/03_stage3_A_kodak.ipynb` | Colab |
| 4. DIV2K training, Kodak comparison | `colab_runs/stage4_div2k_kodak/04_stage4_div2k_kodak_kaggle.ipynb` | Kaggle (Colab version included) |
| 5. Frame-by-frame video | `colab_runs/stage5_video/05_stage5_video_kaggle.ipynb` | Kaggle |
| 6. Temporal video | `colab_runs/stage6_temporal/06_stage6_temporal_kaggle.ipynb` | Kaggle |

The notebooks clone the repository, install the stage's `requirements.txt` and call the scripts; a GitHub token can be provided as a `GH_TOKEN` secret. On Colab, outputs go to Google Drive and a disconnected run resumes with Run all. On Kaggle, use Save & Run All; experiments 5 and 6 take the trained models of experiment 4 as notebook input instead of retraining them.

Figures can be rebuilt without any training: copy `stage<N>_results/results/*.csv` into `$OUT/results/` and run the plotting cells of the notebook. Figures are never edited by hand.

## Results format

All evaluation scripts write the same CSV columns, so one plotting script can put every system on the same axes:

```
run, system, c, ratio, channel, train_snr, test_snr, metric, mean, std
```

Kodak and UVG files add a `dataset` column (`kodak`, `uvg`, `uvg_<clip>`).

## References

- E. Bourtsoulatze, D. Burth Kurka, D. Gündüz, "Deep Joint Source-Channel Coding for Wireless Image Transmission," IEEE Trans. Cognitive Communications and Networking, 2019.
- R. Zhang, P. Isola, A. Efros, E. Shechtman, O. Wang, "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric" (LPIPS), CVPR 2018.
- J. Hoydis et al., "Sionna: An Open-Source Library for Next-Generation Physical Layer Research."
- Kodak Lossless True Color Image Suite.
- E. Agustsson, R. Timofte, "NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study" (DIV2K), CVPRW 2017.
- A. Mercat, M. Viitanen, J. Vanne, "UVG Dataset: 50/120fps 4K Sequences for Video Codec Analysis and Development," ACM MMSys 2020.
- OpenCLIP, open-source implementation of CLIP.
