# Learned Semantic Communication for Image and Video Transmission

INSAT RT5, Futurs Réseaux Mobiles, Subject 07 (2026/2027).

We compare three ways of sending images and video over a simulated AWGN channel with the same symbol budget and the same noise. The separated scheme (A) is the classical baseline. The two learned schemes (B and C) use the same network and differ only by the training loss. The study goes from CIFAR-10 to DIV2K and Kodak, then to UVG video, and ends with a temporal video extension.

| System | Description | Status |
|---|---|---|
| A | Separated scheme: JPEG + 5G LDPC + QAM (Sionna). Two versions: A-practical (fixed MCS, real decoding) and A-ideal (Shannon bound, perfect knowledge of the SNR) | done (stages 3 to 5) |
| B | Syntactic DeepJSCC, trained with MSE | done (stages 1, 2, 4 to 6) |
| C | Semantic DeepJSCC, same network as B, loss = MSE + lambda_p LPIPS + lambda_s semantic term (lambda_s = 0 was selected on DIV2K, see stage 4) | done (stages 2, 4 to 6) |

## Repository layout

Each stage has its own self-contained folder in `colab_runs/`, holding its notebook and the exact code it ran (scripts, its own copy of `semcom/`, `requirements.txt`). A folder is never modified after its runs are done: when the next stage needs a code change, it starts from a copy in a new folder. So the code behind every result is available as it was run.

| Folder | What it ran | Where | Status |
|---|---|---|---|
| `colab_runs/stage1_B_cifar/` | System B on CIFAR-10: channel check, mismatch study (train SNR 1, 10, 20 dB and U[0,20] dB), bandwidth c = 8 vs c = 16 | Colab | done |
| `colab_runs/stage2_C_cifar/` | Helper classifiers H1 and H2, re-evaluation of B (last epoch), lambda tuning on a holdout, system C (c = 8 and c = 16), ablation without the semantic term, dose-response on lambda_s | Colab (tuning step 1b also has a Kaggle notebook) | done |
| `colab_runs/stage3_A_kodak/` | System A on the 24 Kodak images: link check, A-ideal, A-practical (5 MCS) | Colab | done |
| `colab_runs/stage4_div2k_kodak/` | B and C trained on DIV2K (random 128x128 crops), lambda tuning on DIV2K validation photos, evaluation of A, B and C on Kodak | Kaggle (a Colab notebook with the same commands is also provided) | done |
| `colab_runs/stage5_video/` | Frame-by-frame video: A, B and C on 3 UVG clips | Kaggle | done |
| `colab_runs/stage6_temporal/` | Extension: temporal video coding (keyframes + latent block updates) and rate gain against frame by frame | Kaggle | done |

| Other folder | Content |
|---|---|
| `stage1_results/` to `stage6_results/` | Output of the matching stage, copied from Drive or from the Kaggle output: training logs and configs (`runs/`), result CSVs (`results/`), figures (`figures/`), console logs (`console/`, stages 2 to 6), helper classifier logs (`classifiers/`, stage 2) |
| `demo/` | Live demo app (`app.py`) and the two trained models it uses (B and C, `demo/models/runs/`) |

Checkpoints (`*.pt`), zip files and datasets are not in the repository, except the two demo models.

## Architecture

### Three layers

The code has three layers. Each layer only uses the one below it.

```
  1. Notebooks   (colab_runs/<stage>/*.ipynb)
        |        run the scripts on a GPU, contain no logic
        v
  2. Scripts     (colab_runs/<stage>/*.py)
        |        one experiment each: train, evaluate, check or plot
        v
  3. Library     (colab_runs/<stage>/semcom/)
                 the systems, the channel, the losses, the metrics, the datasets
```

| Layer | Files | What they do |
|---|---|---|
| Notebooks | `*.ipynb` | Clone the repo, install the libraries, then call the scripts with the right arguments |
| Scripts | `train.py`, `train_classifier.py` | Train B or C, and the CIFAR-10 helper classifiers |
| | `eval_sweep.py`, `eval_kodak.py`, `eval_separated.py`, `eval_video.py`, `eval_temporal.py` | Send images or video frames through a system at many SNRs and write one CSV |
| | `check_channel.py`, `check_separated.py` | Check the channel and the link of system A |
| | `tune_report.py`, `rate_gain.py` | Turn CSVs into a decision (loss weights of C) or a number (rate saving) |
| | `plots.py`, `plot_*.py`, `make_*_grid.py` | Make figures from the CSVs only |
| Library | `models.py`, `separated.py`, `temporal.py` | Systems B and C, system A, temporal video coding |
| | `channel.py` | Power normalization and AWGN channel, shared by all systems |
| | `losses.py`, `features.py`, `classifiers.py` | Loss of system C and the frozen networks it uses |
| | `metrics.py`, `kodak_metrics.py` | PSNR, SSIM, MS-SSIM, LPIPS, CLIP, classifier agreement |
| | `div2k.py`, `kodak.py`, `uvg.py`, `paths.py` | Datasets and output folders |

### How an experiment runs

```
  train.py  -->  runs/<name>/last.pt  -->  eval_*.py  -->  results/*.csv  -->  plots.py  -->  figures/*.png
```

Every evaluation script writes the same CSV columns, so one plotting script can put A, B and C on the same figure.

### The systems

**B and C: DeepJSCC** (`semcom/models.py`)

```
  image --> encoder --> power normalization --> AWGN channel --> decoder --> image
            (5 conv layers)   (power 1 per symbol)   (adds noise)    (5 transposed conv layers)
```

- B and C use exactly the same network (143,443 parameters at c = 8). Only the training loss differs.
- B is trained with the MSE (`train.py --loss mse`).
- C is trained with MSE + LPIPS + a semantic term (`train.py --loss semantic`, code in `semcom/losses.py`). The semantic term is a frozen classifier on CIFAR-10, or a frozen ResNet-50 on DIV2K.
- The network only has convolutions, so the same trained model works for every image size.

**A: separated scheme** (`semcom/separated.py`)

```
  image --> JPEG --> LDPC code (5G NR) --> QAM --> AWGN channel --> demapping --> LDPC decoding --> JPEG decoding --> image
```

- The JPEG quality is the highest one whose file fits the bit budget.
- A-practical runs the real link above with Sionna, for 5 modulation and coding schemes. If the JPEG cannot be decoded, the image counts as lost.
- A-ideal skips the link: it gets `k log2(1 + SNR)` bits (the Shannon limit) without errors. It is an upper bound, not a real system.

**Temporal video** (`semcom/temporal.py`)

```
  frame 0          frame 1 .. N-1                                   frame N
  keyframe:        update: send only the p fraction of latent       keyframe ...
  send everything  blocks that changed most since the last frame
```

- It reuses the trained encoder and decoder of B or C, with no retraining.
- The cost of telling the receiver which blocks were sent is counted in the rate.

### Fair comparison

| Rule | Where in the code |
|---|---|
| Same number of channel symbols k for A, B and C (k = c x H x W / 32) | `semcom/models.py`, the budget functions in `semcom/separated.py` |
| Same transmit power: 1 per complex symbol | `power_normalize` in `semcom/channel.py`, used by every system |
| Same noise: the random generator is reset with `1000 x repeat + int(10 x SNR)` before sending | every `eval_*.py` script and the demo |
| Same metrics, computed per image then averaged | `semcom/metrics.py`, `semcom/kodak_metrics.py` |
| The networks that judge the meaning (H2, CLIP, EfficientNet-B0) are never used in a training loss | `semcom/classifiers.py`, `semcom/kodak_metrics.py` |
| The model of the last epoch is evaluated, never a hand-picked one | `load_run` in the evaluation scripts |

## How to check the code

Everything below runs on a CPU in a few minutes, from inside the latest stage folder:

```bash
cd colab_runs/stage6_temporal
pip install -r requirements.txt
export PYTHONUTF8=1          # on Windows
```

1. **Channel.** `python check_channel.py` prints the power per symbol (must be 1.00) and the measured SNR, which must be within about 0.1 dB of the target from -5 to 20 dB.
2. **Model, budget and power.** This snippet checks k, k/n = 1/12, the power after normalization, the output range and the number of parameters:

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

   Expected output: `k 4096`, `k/n 0.0833`, `power 1.0`, a range inside [0, 1] and `params 143443`.
3. **Temporal coder.** With N = 1 (every frame a keyframe), the temporal coder must give exactly frame-by-frame transmission:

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

   Expected output: `True True`.
4. **Training end to end.** `python train.py --name debug --epochs 2 --subset 5000 --out_root /tmp/semcom` downloads CIFAR-10 and trains B for 2 short epochs. The loss must go down and `runs/debug/` must contain `config.json`, `log.csv` and `last.pt`. Running the same command again stops with an error (a run is never overwritten), and adding `--resume` does nothing because the run is finished.
5. **Link of system A** (needs Sionna). `python check_separated.py --out_root /tmp/semcom` checks the QAM power, that uncoded QPSK matches the theoretical bit error rate, and the block error rate of each MCS. On a CPU, use fewer codewords and SNR points, for example `--n_cw 16 --snrs 0 2 4 6 8 10 12 14 16`.
6. **Results against the CSVs.** Every figure in `stage<N>_results/figures/` can be rebuilt from `stage<N>_results/results/*.csv` with the `plots.py` lines of the section "Reproducing the results". Figures are never edited by hand.
7. **Everything together.** The live demo (section "Live demo" below) runs A, B and C on a Kodak image with the same k and the same noise, and shows the cliff of A and the gradual degradation of B and C.

Two checks were also run at full scale, and their outputs are in the results folders. On Kodak, the PSNR plateau of each MCS equals the PSNR of A-ideal at the Shannon SNR of that MCS (`stage3_results`). On video, the temporal coder with N = 1 reproduces the frame-by-frame results of stage 5 to within 1e-7 dB: `rate_gain.py` prints this check as `G9(a) PASS` (`stage6_results`).

## Code overview

This is the content of the latest folder, `colab_runs/stage6_temporal/`. The last column gives the stage where the file first appeared.

| File | Role | First in |
|---|---|---|
| `check_channel.py` | Checks that the measured SNR matches the target SNR and that the power is 1 | stage 1 |
| `train.py` | Training of B and C (`--loss mse` or `--loss semantic`), CIFAR-10 or DIV2K, resumable | stage 1 (semantic loss: stage 2, `--dataset div2k`: stage 4) |
| `eval_sweep.py` | Evaluates trained runs over a range of SNRs on CIFAR-10 and writes a CSV | stage 1 |
| `plots.py` | Every curve figure, made from CSVs only (also training curves from `log.csv`) | stage 1 |
| `train_classifier.py` | Trains the frozen CIFAR-10 classifiers H1 (ResNet-18) and H2 (MobileNetV2) | stage 2 |
| `tune_report.py` | Applies the lambda selection criterion to holdout sweeps | stage 2 |
| `make_visual_grid.py` | Visual grid of CIFAR-10 reconstructions | stage 2 |
| `check_separated.py` | Checks the link of system A (BLER of each MCS vs SNR, writes `A_bler.csv`) | stage 3 |
| `eval_separated.py` | Evaluates system A (A-ideal and A-practical) on Kodak | stage 3 |
| `eval_kodak.py` | Evaluates B and C on Kodak, same budget, noise and metrics as A | stage 4 |
| `make_kodak_grid.py` | Visual grid on one Kodak image | stage 4 |
| `eval_video.py` | Frame-by-frame evaluation of A, B and C on UVG clips, with per-frame CSV | stage 5 |
| `plot_video_frames.py` | A metric frame by frame for each system | stage 5 |
| `eval_temporal.py` | Temporal video coding of B and C on UVG (keyframe every N frames, top-p latent block updates) | stage 6 |
| `rate_gain.py` | Rate gain of the temporal scheme against frame by frame | stage 6 |
| `plot_temporal.py` | Rate figures and per-frame figures of the temporal scheme | stage 6 |
| `semcom/channel.py` | Power normalization, AWGN channel (Rayleigh fading as an extension) | stage 1 |
| `semcom/models.py` | DeepJSCC encoder and decoder | stage 1 |
| `semcom/metrics.py` | PSNR, SSIM, LPIPS (one value per image) | stage 1 |
| `semcom/paths.py` | Output paths under `--out_root` (`runs/`, `results/`, `figures/`, `data/`) | stage 1 |
| `semcom/classifiers.py` | H1 and H2 (CIFAR-10 classifiers) | stage 2 |
| `semcom/losses.py` | Loss of system C | stage 2 |
| `semcom/separated.py` | System A: JPEG, 5G LDPC, QAM, via Sionna | stage 3 |
| `semcom/kodak.py` | Kodak download and loading | stage 3 |
| `semcom/kodak_metrics.py` | Metrics per image on Kodak (PSNR, MS-SSIM, LPIPS, CLIP, EfficientNet-B0 agreement) | stage 3 |
| `semcom/div2k.py` | DIV2K download and crops | stage 4 |
| `semcom/features.py` | Frozen ResNet-50 features for the semantic term of C on DIV2K (training only, not used for evaluation) | stage 4 |
| `semcom/uvg.py` | UVG clips download and conversion to small PNG frames | stage 5 |
| `semcom/temporal.py` | Keyframes plus selective latent block updates | stage 6 |
| `requirements.txt` | Libraries | stage 1 (extended later) |
| `06_stage6_temporal_kaggle.ipynb` | The notebook of the stage | stage 6 |

## Setup

All commands are run from inside a stage folder:

```bash
cd colab_runs/stage6_temporal
pip install -r requirements.txt
```

- A GPU is strongly recommended (T4 is enough). Small tests run on CPU with `--subset` or few epochs.
- From stage 3 on, the requirements include Sionna (`sionna-no-rt==2.2.0`), `open_clip_torch` (CLIP metric) and, from stage 5, `py7zr` (UVG archives). Install the `requirements.txt` of the stage you want to re-run.
- Datasets are downloaded by the scripts and notebooks and are never committed: CIFAR-10 (torchvision, under `<out_root>/data`), Kodak (from `r0k.us`, by `eval_separated.py` and `eval_kodak.py`), DIV2K (`semcom.div2k.prepare_div2k`), UVG (`semcom.uvg.prepare_uvg`, 3 clips, about 2.3 GB downloaded).

## Live demo (CPU, no GPU needed)

A local web app runs the trained systems live: `demo/app.py` (Gradio). It uses the trained B and C models stored in `demo/models/` (runs 11 and 12, 1.7 MB each) and imports the code of `colab_runs/stage6_temporal` without changing it.

```bash
pip install -r demo/requirements.txt
python demo/app.py --prepare_uvg    # once: downloads and converts the Bosphorus clip (about 0.7 GB download)
python demo/app.py                  # opens http://127.0.0.1:7860 in the browser
```

On Windows, set `PYTHONUTF8=1` first. Kodak is downloaded on first start if `demo/data/kodak/` is empty. Start-up takes about 30 s.

- **Send one image**: one Kodak image (or an uploaded one) at a chosen SNR through A-ideal, A-practical (JPEG + 5G LDPC + QAM, real decoding), B and C, with the same symbol budget k and the same seeded noise. The images appear in about 4 s, then the metrics (PSNR, MS-SSIM, LPIPS, CLIP, EfficientNet-B0 label) after about 25 s.
- **SNR sweep (cliff effect)**: PSNR and LPIPS from -5 to 25 dB for one image (about 80 s). A-practical is flat, then collapses below its threshold. B and C degrade gracefully.
- **Video: frame by frame vs temporal**: the 60 Bosphorus frames sent frame by frame and with keyframes plus latent updates (N, p), at a chosen SNR. Shows the three clips and a table of symbols per frame, PSNR and tPSNR (about 10 s).

## Running on Colab and on Kaggle

The notebooks only call the scripts. They clone this repo from GitHub, go into the stage folder and run the commands.

**Colab (stages 1 to 3):**

1. Open the stage notebook (for example `colab_runs/stage1_B_cifar/01_stage1_B_cifar.ipynb`) and select a T4 GPU (Runtime > Change runtime type).
2. Add a Colab secret named `GH_TOKEN`: a fine-grained GitHub token with read-only access to this repo, with notebook access turned on. The token is sent only as an HTTP header, never printed and never stored in the clone.
3. Run all. Outputs go to `/content/drive/MyDrive/semcom_outputs` on Google Drive. After a disconnection, Run all again and training resumes.

**Kaggle (stages 4, 5, 6, and the optional Kaggle notebook of stage 2):**

1. Create a notebook from the `*_kaggle.ipynb` file, set Accelerator to GPU T4, Internet on, and attach the secret `GH_TOKEN` (Add-ons > Secrets).
2. Use Save Version > Save & Run All: it runs in the background and the browser can be closed.
3. Outputs go to `/kaggle/working/semcom_outputs`, which Kaggle keeps as the output of the run. Datasets are downloaded to `/tmp` at every run and are not kept.
4. A later run gets earlier outputs back through Add Input > Your Work (notebook output). Stage 4 has 5 steps (variable `STEP`), one run each, each run taking the previous output as input. Stages 5 and 6 take the stage 4 notebook output (`semcom-stage4`, version of STEP 5) as input, because they reuse its trained models and do not retrain them. If a stage 6 run is interrupted, the output of the previous `semcom-stage6` version is also attached, and `--resume` skips finished trainings.
5. At the end each notebook zips its outputs (`stage<N>_results.zip`), which are then copied to `stage<N>_results/` at the repo root.

## Conventions

- Pixels are in [0, 1].
- The encoder output is read as pairs (real, imaginary) = complex symbols.
- Average power per complex symbol is normalized to 1.
- Noise variance per complex symbol = 1 / SNR (linear), split equally between real and imaginary parts.
- Bandwidth ratio k/n = c / 96 (c = encoder output channels): c = 8 gives 1/12, c = 16 gives 1/6. The same symbol budget k is used by A, B and C.
- Evaluation noise is seeded per (repeat, SNR), so every system sees the same noise.
- From stage 2 on, the last-epoch model (`last.pt`) is used for evaluation. Stage 1 evaluated the best-validation model (`model.pt`); stage 2 re-evaluates B with the last epoch for a fair comparison with C.
- All random seeds are fixed (training seed 42; validation noise is seeded too, so validation PSNR is comparable across epochs).
- B and C share the architecture and all hyperparameters; only the loss differs.

## Outputs and resuming

Every script takes `--out_root` (default `.`). Under it:

```
<out_root>/runs/<name>/   one folder per training run
<out_root>/results/       CSVs from the evaluation scripts
<out_root>/figures/       figures from the plot scripts
<out_root>/data/          datasets
```

Relative `--out`, `--csv` and `--log` paths are resolved under `--out_root`; absolute paths are used as is.

Each run folder holds:

- `config.json`: all settings plus the system letter.
- `log.csv`: one line per epoch.
- `model.pt` (stage 1 only): weights with the best validation PSNR. From stage 2 on, only `last.pt` is kept and evaluated.
- `last.pt`: full state after the latest epoch, saved atomically every epoch.

`--resume` continues from `last.pt`. The settings must match the saved ones, otherwise training stops and lists the differences. If the run is already finished, it does nothing. Without `--resume`, an existing run is never overwritten.

## Reproducing the results

In every command below, `$OUT` is the output folder of the stage: the folder that will hold `runs/`, `results/`, `figures/` and `data/`. The notebooks used `/content/drive/MyDrive/semcom_outputs` on Colab and `/kaggle/working/semcom_outputs` on Kaggle. Locally, any folder works, for example `export OUT=$PWD/outputs`. Each command is run from inside the stage folder. The notebooks also pipe the long trainings through `python -u ... 2>&1 | tee -a $OUT/console/<name>.txt` to keep a console log, and use `--resume`; both are omitted below. Training takes hours on a T4. Figures can be re-made alone from the CSVs of `stage<N>_results/results/`: copy them to `$OUT/results/` and run only the `plots.py` lines.

### Stage 1: system B on CIFAR-10 (`colab_runs/stage1_B_cifar`, Colab)

```bash
cd colab_runs/stage1_B_cifar

# channel sanity check: measured SNR must match target SNR
python check_channel.py

# training, ratio 1/12
python train.py --name B_cifar_c8_snr1  --c 8 --snr 1  --out_root $OUT
python train.py --name B_cifar_c8_snr10 --c 8 --snr 10 --out_root $OUT
python train.py --name B_cifar_c8_snr20 --c 8 --snr 20 --out_root $OUT
python train.py --name B_cifar_c8_rand  --c 8 --snr_min 0 --snr_max 20 --out_root $OUT
# training, ratio 1/6, random SNR (bandwidth comparison)
python train.py --name B_cifar_c16_rand --c 16 --snr_min 0 --snr_max 20 --out_root $OUT

# training curve                                                   -> figures/train_B_snr10.png
python plots.py --log runs/B_cifar_c8_snr10/log.csv --out figures/train_B_snr10.png --out_root $OUT

# mismatch study                                                   -> results/cifar_B_mismatch.csv
python eval_sweep.py --runs B_cifar_c8_snr1 B_cifar_c8_snr10 B_cifar_c8_snr20 B_cifar_c8_rand \
    --out results/cifar_B_mismatch.csv --out_root $OUT
python plots.py --csv results/cifar_B_mismatch.csv --metric psnr --group train_snr --out figures/B_mismatch_psnr.png --out_root $OUT
python plots.py --csv results/cifar_B_mismatch.csv --metric ssim --group train_snr --out figures/B_mismatch_ssim.png --out_root $OUT

# bandwidth study                                                  -> results/cifar_B_bandwidth.csv
python eval_sweep.py --runs B_cifar_c8_rand B_cifar_c16_rand --out results/cifar_B_bandwidth.csv --out_root $OUT
python plots.py --csv results/cifar_B_bandwidth.csv --metric psnr --group run --out figures/B_bandwidth_psnr.png --out_root $OUT
python plots.py --csv results/cifar_B_bandwidth.csv --metric ssim --group run --out figures/B_bandwidth_ssim.png --out_root $OUT
```

`figures/B_visual_grid.png` (also copied in `stage2_results/figures/`) was made by an inline cell of the stage 1 notebook (cell 24: it loads `runs/B_cifar_c8_rand/model.pt` and sends 6 CIFAR-10 test images at -5, 0, 5, 10 and 20 dB). It is not a script of the repo.

### Stage 2: system C on CIFAR-10 (`colab_runs/stage2_C_cifar`, Colab)

```bash
cd colab_runs/stage2_C_cifar
python check_channel.py

# helper classifiers: H1 (used inside the loss of C), H2 (independent referee, evaluation only)
python train_classifier.py --name H1_resnet18    --arch resnet18     --out_root $OUT
python train_classifier.py --name H2_mobilenetv2 --arch mobilenetv2  --out_root $OUT
H1=classifiers/H1_resnet18/model.pt
H2=classifiers/H2_mobilenetv2/model.pt
```

Re-evaluation of the stage 1 runs with the last epoch and the classifier metrics (needs the stage 1 runs in `$OUT/runs/`):

```bash
python eval_sweep.py --runs B_cifar_c8_snr1 B_cifar_c8_snr10 B_cifar_c8_snr20 B_cifar_c8_rand --h1 $H1 --h2 $H2 \
    --out results/cifar_B_mismatch_last.csv --out_root $OUT
python eval_sweep.py --runs B_cifar_c8_rand B_cifar_c16_rand --h1 $H1 --h2 $H2 \
    --out results/cifar_B_bandwidth_last.csv --out_root $OUT
python plots.py --csv results/cifar_B_mismatch_last.csv  --metric psnr --group train_snr --out figures/B_mismatch_psnr_last.png --out_root $OUT
python plots.py --csv results/cifar_B_bandwidth_last.csv --metric psnr --group run       --out figures/B_bandwidth_psnr_last.png --out_root $OUT
```

Lambda tuning on a 5000-image holdout (all tuning runs use `--holdout 5000`, c = 8, SNR U[0,20]). Step 1a, lambda_p in {0.1, 0.5, 1} with lambda_s = 0.1:

```bash
python train.py --name B_tune --loss mse --c 8 --snr_min 0 --snr_max 20 --holdout 5000 --out_root $OUT
python train.py --name C_tune_p0.1_s0.1 --loss semantic --lambda_p 0.1 --lambda_s 0.1 --helper $H1 \
    --c 8 --snr_min 0 --snr_max 20 --holdout 5000 --out_root $OUT
#   same command with --lambda_p 0.5 (C_tune_p0.5_s0.1) and --lambda_p 1 (C_tune_p1_s0.1)
python eval_sweep.py --runs B_tune C_tune_p0.1_s0.1 C_tune_p0.5_s0.1 C_tune_p1_s0.1 --split holdout --holdout 5000 \
    --n_images 5000 --snrs 0 5 10 15 20 --h1 $H1 --out results/tune_lambda_p.csv --out_root $OUT
python tune_report.py --csv results/tune_lambda_p.csv --out_root $OUT     # -> results/tune_lambda_p_report.csv
```

Step 1b, rescaled grid, lambda_p in {0.01, 0.03} and lambda_s in {0.0001, 0.0003} (run names `C_tune_p<P>_s<S>`; this step also has a Kaggle notebook with the same commands):

```bash
python train.py --name C_tune_p0.01_s0.0001 --loss semantic --lambda_p 0.01 --lambda_s 0.0001 --helper $H1 \
    --c 8 --snr_min 0 --snr_max 20 --holdout 5000 --out_root $OUT
#   same command for the 3 other pairs: (0.01, 0.0003), (0.03, 0.0001), (0.03, 0.0003)
python eval_sweep.py --runs B_tune C_tune_p0.01_s0.0001 C_tune_p0.01_s0.0003 C_tune_p0.03_s0.0001 C_tune_p0.03_s0.0003 \
    --split holdout --holdout 5000 --n_images 5000 --snrs 0 5 10 15 20 --h1 $H1 --out results/tune_rescaled.csv --out_root $OUT
python tune_report.py --csv results/tune_rescaled.csv --out_root $OUT     # -> results/tune_rescaled_report.csv
```

Step 2, neighbours of lambda_s around the pair selected in step 1b (lambda_p 0.03, lambda_s 0.0001): the lower neighbour 0.00003 is new, the upper neighbour 0.0003 was already trained in step 1b. The final choice is lambda_p = 0.03 and lambda_s = 0.00003.

```bash
python train.py --name C_tune_p0.03_s3e-05 --loss semantic --lambda_p 0.03 --lambda_s 3e-05 --helper $H1 \
    --c 8 --snr_min 0 --snr_max 20 --holdout 5000 --out_root $OUT
python eval_sweep.py --runs B_tune C_tune_p0.03_s0.0001 C_tune_p0.03_s3e-05 C_tune_p0.03_s0.0003 \
    --split holdout --holdout 5000 --n_images 5000 --snrs 0 5 10 15 20 --h1 $H1 --out results/tune_lambda_s.csv --out_root $OUT
python tune_report.py --csv results/tune_lambda_s.csv --out_root $OUT     # -> results/tune_lambda_s_report.csv
```

Final system C (full training set, 30 epochs, `LP` and `LS` are the selected values):

```bash
LP=0.03; LS=3e-05
python train.py --name C_cifar_c8_rand --c 8 --snr_min 0 --snr_max 20 --loss semantic --lambda_p $LP --lambda_s $LS \
    --helper $H1 --out_root $OUT
python plots.py --log runs/C_cifar_c8_rand/log.csv --log_col val_psnr_db --out figures/train_C_c8_rand_psnr.png --out_root $OUT
python plots.py --log runs/C_cifar_c8_rand/log.csv --log_col val_lpips   --out figures/train_C_c8_rand_lpips.png --out_root $OUT
python plots.py --log runs/C_cifar_c8_rand/log.csv --log_col train_loss  --out figures/train_C_c8_rand_loss.png --out_root $OUT
python plots.py --log runs/B_cifar_c8_rand/log.csv --log_col val_psnr_db --out figures/train_B_c8_rand_psnr.png --out_root $OUT
python eval_sweep.py --runs B_cifar_c8_rand C_cifar_c8_rand --h1 $H1 --h2 $H2 --out results/cifar_BC_c8.csv --out_root $OUT
for m in psnr ssim lpips agree_h1 agree_h2 acc_h2; do      # -> figures/BC_c8_<m>.png
  python plots.py --csv results/cifar_BC_c8.csv --metric $m --group run --out figures/BC_c8_$m.png --out_root $OUT
done
```

Bandwidth (C at c = 16, then B and C at both ratios):

```bash
python train.py --name C_cifar_c16_rand --c 16 --snr_min 0 --snr_max 20 --loss semantic --lambda_p $LP --lambda_s $LS \
    --helper $H1 --out_root $OUT
python eval_sweep.py --runs B_cifar_c8_rand C_cifar_c8_rand B_cifar_c16_rand C_cifar_c16_rand --h1 $H1 --h2 $H2 \
    --out results/cifar_BC_bandwidth.csv --out_root $OUT
for m in psnr lpips agree_h2; do                             # -> figures/BC_bandwidth_<m>.png
  python plots.py --csv results/cifar_BC_bandwidth.csv --metric $m --group run --out figures/BC_bandwidth_$m.png --out_root $OUT
done
```

Ablation without the semantic term (lambda_s = 0):

```bash
python train.py --name C_cifar_c8_rand_s0 --c 8 --snr_min 0 --snr_max 20 --loss semantic --lambda_p $LP --lambda_s 0 \
    --helper $H1 --out_root $OUT
python eval_sweep.py --runs C_cifar_c8_rand_s0 --h1 $H1 --h2 $H2 --out results/cifar_C_ablation_s0.csv --out_root $OUT
for m in psnr lpips agree_h1 agree_h2; do                   # -> figures/BC_ablation_<m>.png
  python plots.py --csv results/cifar_BC_c8.csv results/cifar_C_ablation_s0.csv --metric $m --group run \
      --out figures/BC_ablation_$m.png --out_root $OUT
done
```

Dose-response on lambda_s (reuses the holdout-trained tuning runs, no new training):

```bash
python eval_sweep.py --runs B_tune C_tune_p0.03_s3e-05 C_tune_p0.03_s0.0001 C_tune_p0.03_s0.0003 --h1 $H1 --h2 $H2 \
    --out results/cifar_C_dose_lambda_s.csv --out_root $OUT
for m in psnr lpips agree_h1 agree_h2; do                   # -> figures/C_dose_lambda_s_<m>.png
  python plots.py --csv results/cifar_C_dose_lambda_s.csv --metric $m --group run --out figures/C_dose_lambda_s_$m.png --out_root $OUT
done
```

Visual grid:

```bash
python make_visual_grid.py --runs B_cifar_c8_rand C_cifar_c8_rand_s0 C_cifar_c8_rand --out figures/BC_visual_grid.png --out_root $OUT
```

The notebook also has an optional section that trains C at fixed SNR 1, 10 and 20 dB (`C_cifar_c8_snr1`, `C_cifar_c8_snr10`, `C_cifar_c8_snr20`) for a mismatch study of C (`results/cifar_C_mismatch.csv`, `figures/C_mismatch_*.png`). These runs were skipped, so `stage2_results/` has no such files.

### Stage 3: system A on Kodak (`colab_runs/stage3_A_kodak`, Colab, needs Sionna)

```bash
cd colab_runs/stage3_A_kodak
python check_channel.py

# link check of each MCS (BLER vs SNR)                             -> results/A_bler.csv
python check_separated.py --n_cw 256 --out_root $OUT

# A-ideal (Shannon bound), SNR from -5 to 25 dB by steps of 0.5     -> results/kodak_A_ideal.csv
SNRS_IDEAL=$(python -c "print(' '.join(f'{-5 + 0.5 * i:g}' for i in range(61)))")
python eval_separated.py --mode ideal --snrs $SNRS_IDEAL --out results/kodak_A_ideal.csv --out_root $OUT

# A-practical (5 MCS, real LDPC decoding), 10 noise repeats          -> results/kodak_A_practical.csv
SNRS_A=$(python -c "print(' '.join(f'{s:g}' for s in [-5, -2.5] + [-1 + 0.5 * i for i in range(37)] + [17.5, 20, 22.5, 25]))")
python eval_separated.py --mode practical --snrs $SNRS_A --repeats 10 --out results/kodak_A_practical.csv --out_root $OUT

# figures                                                         -> figures/A_kodak_<metric>.png
for m in psnr ms_ssim lpips clip agree_effb0 success; do
  python plots.py --csv results/kodak_A_ideal.csv results/kodak_A_practical.csv --metric $m --group run \
      --out figures/A_kodak_$m.png --out_root $OUT
done
```

`$SNRS_A` (defined here) is reused in stages 4 and 5.

### Stage 4: B and C on DIV2K, A/B/C on Kodak (`colab_runs/stage4_div2k_kodak`, Kaggle)

The Kaggle notebook `04_stage4_div2k_kodak_kaggle.ipynb` runs the commands below as 5 steps (variable `STEP`), one Kaggle run each. All trainings share the options in `$D`. DIV2K is downloaded first:

```bash
cd colab_runs/stage4_div2k_kodak
python check_channel.py
python -c "from semcom.div2k import prepare_div2k; prepare_div2k('/tmp/div2k')"
D="--dataset div2k --div2k_root /tmp/div2k --batch 32 --c 8 --snr_min 0 --snr_max 20"
```

Step 1, tuning of lambda_p (25 epochs each, lambda_s = 0):

```bash
python train.py --name B_div2k_tune $D --epochs 25 --out_root $OUT
python train.py --name C_div2k_tune_p0.01_s0 $D --epochs 25 --loss semantic --lambda_p 0.01 --lambda_s 0 --out_root $OUT
#   same command with --lambda_p 0.03 (C_div2k_tune_p0.03_s0) and --lambda_p 0.1 (C_div2k_tune_p0.1_s0)
python eval_sweep.py --runs B_div2k_tune C_div2k_tune_p0.01_s0 C_div2k_tune_p0.03_s0 C_div2k_tune_p0.1_s0 \
    --split div2k_val --div2k_root /tmp/div2k --snrs 0 5 10 15 20 --repeats 2 --out results/tune_div2k_lp.csv --out_root $OUT
python tune_report.py --csv results/tune_div2k_lp.csv --ref B_div2k_tune --max_drop 2 --out_root $OUT
```

Step 2, tuning of lambda_s with the lambda_p selected in step 1 (`LP`, here 0.03):

```bash
LP=0.03
python train.py --name C_div2k_tune_p${LP}_s0.01 $D --epochs 25 --loss semantic --lambda_p $LP --lambda_s 0.01 --out_root $OUT
#   same command with --lambda_s 0.03 and --lambda_s 0.1
python eval_sweep.py --runs B_div2k_tune C_div2k_tune_p${LP}_s0 C_div2k_tune_p${LP}_s0.01 C_div2k_tune_p${LP}_s0.03 C_div2k_tune_p${LP}_s0.1 \
    --split div2k_val --div2k_root /tmp/div2k --snrs 0 5 10 15 20 --repeats 2 --out results/tune_div2k_ls.csv --out_root $OUT
python tune_report.py --csv results/tune_div2k_ls.csv --ref B_div2k_tune --max_drop 2 --pick largest_lambda_s \
    --lpips_ref_run C_div2k_tune_p${LP}_s0 --lpips_margin 0.01 --out_root $OUT
```

Step 3, final runs (100 epochs): run 11 is B, run 12 is C. The selected values for C are lambda_p = 0.03 and lambda_s = 0 (see `stage4_results/runs/C_div2k_c8_rand/config.json`), so run 12 has no explicit semantic term.

```bash
LS=0
python train.py --name B_div2k_c8_rand $D --epochs 100 --out_root $OUT
python train.py --name C_div2k_c8_rand $D --epochs 100 --loss semantic --lambda_p $LP --lambda_s $LS --out_root $OUT
python plots.py --log runs/B_div2k_c8_rand/log.csv --out figures/train_B_div2k.png --out_root $OUT
python plots.py --log runs/C_div2k_c8_rand/log.csv --out figures/train_C_div2k.png --out_root $OUT
python plots.py --log runs/C_div2k_c8_rand/log.csv --log_col val_lpips --out figures/train_C_div2k_lpips.png --out_root $OUT
```

Step 4, B and C on Kodak next to A. It needs the A CSVs of stage 3 in `$OUT/results/` (the notebook copies them from `stage3_results/results/`):

```bash
mkdir -p $OUT/results && cp ../../stage3_results/results/kodak_A_*.csv $OUT/results/
python eval_kodak.py --runs B_div2k_c8_rand C_div2k_c8_rand --snrs $SNRS_A --repeats 10 --out results/kodak_BC.csv --out_root $OUT
CSV="results/kodak_A_ideal.csv results/kodak_A_practical.csv results/kodak_BC.csv"
MAIN="A-ideal A-practical-best B_div2k_c8_rand C_div2k_c8_rand"
# figure with every MCS curve                                      -> figures/kodak_ABC_psnr.png
python plots.py --csv $CSV --metric psnr --group run \
    --runs A-ideal A-QPSK-1/2 A-QPSK-3/4 A-16QAM-1/2 A-16QAM-3/4 A-64QAM-2/3 A-practical-best B_div2k_c8_rand C_div2k_c8_rand \
    --out figures/kodak_ABC_psnr.png --out_root $OUT
# main figures                                                     -> figures/kodak_ABC_psnr_main.png
python plots.py --csv $CSV --metric psnr --group run --runs $MAIN --out figures/kodak_ABC_psnr_main.png --out_root $OUT
for m in lpips clip ms_ssim agree_effb0; do                         # -> figures/kodak_ABC_<m>.png
  python plots.py --csv $CSV --metric $m --group run --runs $MAIN --out figures/kodak_ABC_$m.png --out_root $OUT
done
# visual grid                                                      -> figures/kodak_visual_grid.png
python make_kodak_grid.py --runs B_div2k_c8_rand C_div2k_c8_rand --image kodim23 --snrs 0 5 10 20 --out figures/kodak_visual_grid.png --out_root $OUT
```

Step 5 (optional), C with lambda_s = 0.01 (`C_div2k_c8_rand_s0.01`, 100 epochs), on Kodak next to the others:

```bash
python train.py --name C_div2k_c8_rand_s0.01 $D --epochs 100 --loss semantic --lambda_p $LP --lambda_s 0.01 --out_root $OUT
python plots.py --log runs/C_div2k_c8_rand_s0.01/log.csv --out figures/train_C_div2k_s0.01.png --out_root $OUT
python eval_kodak.py --runs C_div2k_c8_rand_s0.01 --snrs $SNRS_A --repeats 10 --out results/kodak_C_s0.01.csv --out_root $OUT
for m in psnr ms_ssim lpips clip agree_effb0; do                   # -> figures/kodak_s0.01_<m>.png
  python plots.py --csv $CSV results/kodak_C_s0.01.csv --metric $m --group run \
      --runs A-ideal A-practical-best B_div2k_c8_rand C_div2k_c8_rand C_div2k_c8_rand_s0.01 \
      --out figures/kodak_s0.01_$m.png --out_root $OUT
done
python make_kodak_grid.py --runs B_div2k_c8_rand C_div2k_c8_rand C_div2k_c8_rand_s0.01 --image kodim23 --snrs 0 5 10 20 \
    --out figures/kodak_visual_grid_s0.01.png --out_root $OUT         # -> figures/kodak_visual_grid_s0.01.png
```

### Stage 5: frame-by-frame video on UVG (`colab_runs/stage5_video`, Kaggle)

No training. The three DIV2K models of stage 4 (`B_div2k_c8_rand`, `C_div2k_c8_rand`, `C_div2k_c8_rand_s0.01`) must be in `$OUT/runs/` (in the notebook they are copied from the stage 4 output attached as input). Clips: Beauty, Bosphorus, Jockey, first 60 frames, 512x288, k = 36,864 symbols per frame. `$SNRS_A` is defined in stage 3.

```bash
cd colab_runs/stage5_video
python check_channel.py
DATA=/tmp/data
python -c "from semcom.uvg import prepare_uvg; prepare_uvg('$DATA')"
RUNS="B_div2k_c8_rand C_div2k_c8_rand C_div2k_c8_rand_s0.01"

# B and C, then A (ideal and practical), 2 noise repeats per frame
python eval_video.py --runs $RUNS --snrs $SNRS_A --repeats 2 --data_root $DATA \
    --out results/uvg_BC.csv --frames_out results/uvg_BC_frames.csv --out_root $OUT
python eval_video.py --a_modes ideal practical --snrs $SNRS_A --repeats 2 --data_root $DATA \
    --out results/uvg_A.csv --frames_out results/uvg_A_frames.csv --out_root $OUT

# figures from the summary CSVs
MAIN="A-ideal A-practical-best B_div2k_c8_rand C_div2k_c8_rand C_div2k_c8_rand_s0.01"
CSVS="results/uvg_A.csv results/uvg_BC.csv"
for m in psnr ms_ssim lpips clip agree_effb0 tpsnr; do             # -> figures/uvg_<m>.png
  python plots.py --csv $CSVS --dataset uvg --metric $m --runs $MAIN --out figures/uvg_$m.png --out_root $OUT
done
python plots.py --csv $CSVS --dataset uvg --metric psnr \
    --runs A-ideal A-QPSK-1/2 A-QPSK-3/4 A-16QAM-1/2 A-16QAM-3/4 A-64QAM-2/3 A-practical-best B_div2k_c8_rand C_div2k_c8_rand \
    --out figures/uvg_psnr_all_mcs.png --out_root $OUT
for clip in Beauty Bosphorus Jockey; do                             # -> figures/uvg_<clip>_psnr.png
  python plots.py --csv $CSVS --dataset uvg_$clip --metric psnr --runs $MAIN --out figures/uvg_${clip}_psnr.png --out_root $OUT
done

# per-frame figures: merge the two per-frame CSVs, then plot
(cd $OUT/results && head -1 uvg_A_frames.csv > uvg_frames.csv && tail -n +2 -q uvg_A_frames.csv uvg_BC_frames.csv >> uvg_frames.csv)
for snr in 1.5 5; do for m in psnr tpsnr; do                        # -> figures/uvg_frames_<m>_<snr>dB.png
  python plot_video_frames.py --csv results/uvg_frames.csv --snr $snr --metric $m \
      --runs A-ideal A-practical-best B_div2k_c8_rand C_div2k_c8_rand --out figures/uvg_frames_${m}_${snr}dB.png --out_root $OUT
done; done
```

### Stage 6: temporal video, extension (`colab_runs/stage6_temporal`, Kaggle)

The temporal coder itself is not trained: it reuses B (run 11) and C (run 12) from stage 4, which must be in `$OUT/runs/`. Two new B models are trained at c = 4 and c = 2 (frame-by-frame references at k/2 and k/4), with the same settings as run 11 except c.

```bash
cd colab_runs/stage6_temporal
python check_channel.py
python -c "from semcom.div2k import prepare_div2k; prepare_div2k('/tmp/div2k')"
DATA=/tmp/data
python -c "from semcom.uvg import prepare_uvg; prepare_uvg('$DATA')"
D="--dataset div2k --div2k_root /tmp/div2k --batch 32 --snr_min 0 --snr_max 20 --epochs 100"

# reference models at k/2 (c = 4) and k/4 (c = 2)
for c in 4 2; do
  python train.py --name B_div2k_c${c}_rand $D --c $c --out_root $OUT
  python plots.py --log runs/B_div2k_c${c}_rand/log.csv --out figures/train_B_div2k_c${c}.png --out_root $OUT   # -> figures/train_B_div2k_c<c>.png
done

# frame-by-frame references                                        -> results/uvg_fbf_c<c>.csv, results/uvg_fbf_c<c>_frames.csv
for c in 4 2; do
  python eval_video.py --runs B_div2k_c${c}_rand --c $c --snrs 0 5 10 20 --repeats 2 --data_root $DATA \
      --out results/uvg_fbf_c$c.csv --frames_out results/uvg_fbf_c${c}_frames.csv --out_root $OUT
done
(cd $OUT/results
 head -1 uvg_fbf_c4.csv > uvg_fbf.csv && tail -n +2 -q uvg_fbf_c4.csv uvg_fbf_c2.csv >> uvg_fbf.csv
 head -1 uvg_fbf_c4_frames.csv > uvg_fbf_frames.csv && tail -n +2 -q uvg_fbf_c4_frames.csv uvg_fbf_c2_frames.csv >> uvg_fbf_frames.csv)

# temporal coding: keyframe every N in {4, 12, 60}, fraction p of latent blocks updated   -> results/uvg_temporal.csv
python eval_temporal.py --runs B_div2k_c8_rand C_div2k_c8_rand --gops 4 12 60 --ps 0 0.05 0.1 0.2 0.4 0.7 1 \
    --snrs 0 5 10 20 --repeats 2 --frames_snrs 0 10 --data_root $DATA \
    --out results/uvg_temporal.csv --frames_out results/uvg_temporal_frames.csv --out_root $OUT

# rate gain against frame by frame, and check G9(a) (N = 1 equals stage 5)   -> results/uvg_rate_gain.csv
python rate_gain.py --temporal results/uvg_temporal.csv --fbf results/uvg_fbf.csv --run B_div2k_c8_rand \
    --fbf_runs B_div2k_c2_rand B_div2k_c4_rand --headline_gop 12 \
    --stage5 ../../stage5_results/results/uvg_BC.csv --out results/uvg_rate_gain.csv --out_root $OUT

# figures
RATE="--temporal results/uvg_temporal.csv --fbf results/uvg_fbf.csv --dataset uvg --kind rate --gops 4 12 60 \
      --ref_run B_div2k_c8_rand --fbf_runs B_div2k_c2_rand B_div2k_c4_rand --extra_points C_div2k_c8_rand"
for m in psnr tpsnr lpips clip; do                                  # -> figures/F11_rate_<m>.png
  python plot_temporal.py $RATE --runs B_div2k_c8_rand --metric $m --out figures/F11_rate_$m.png --out_root $OUT
done
BC="--temporal results/uvg_temporal.csv --fbf results/uvg_fbf.csv --dataset uvg --kind rate \
    --ref_run B_div2k_c8_rand --fbf_runs B_div2k_c2_rand B_div2k_c4_rand --extra_points C_div2k_c8_rand"
for m in psnr lpips clip tpsnr; do                                  # -> figures/F11_BC_N12_<m>.png
  python plot_temporal.py $BC --runs B_div2k_c8_rand C_div2k_c8_rand --gops 12 --metric $m --out figures/F11_BC_N12_$m.png --out_root $OUT
done
for clip in Beauty Bosphorus Jockey; do                             # -> figures/F11_rate_psnr_<clip>_10dB.png
  python plot_temporal.py --temporal results/uvg_temporal.csv --fbf results/uvg_fbf.csv --kind rate \
      --dataset uvg_$clip --runs B_div2k_c8_rand --gops 4 12 60 --ref_run B_div2k_c8_rand \
      --fbf_runs B_div2k_c2_rand B_div2k_c4_rand --extra_points C_div2k_c8_rand --snrs 10 --metric psnr \
      --out figures/F11_rate_psnr_${clip}_10dB.png --out_root $OUT
done
SERIES="B_div2k_c8_rand:1:1 B_div2k_c8_rand:12:0.1 B_div2k_c8_rand:12:0.4 C_div2k_c8_rand:12:0.1"
for snr in 0 10; do for m in psnr tpsnr; do                         # -> figures/F11_frames_<m>_<snr>dB.png
  python plot_temporal.py --kind frames --frames_csv results/uvg_temporal_frames.csv --snr $snr --metric $m \
      --series $SERIES --out figures/F11_frames_${m}_${snr}dB.png --out_root $OUT
done; done
```

In the `--series` option of the per-frame figure, `name:N:p` means model, keyframe period, update fraction (`:1:1` is plain frame by frame).

## Main results

Figure files are in the `figures/` folder of the stage.

- Stage 1 (`B_mismatch_psnr.png`, `B_bandwidth_psnr.png`): B on CIFAR-10 has no cliff effect, each model is best near its training SNR, and c = 16 (1/6) is 1.2 to 1.7 dB above c = 8 (1/12).
- Stage 2 (`BC_c8_*.png`, `BC_bandwidth_*.png`, `BC_ablation_*.png`, `C_dose_lambda_s_*.png`): C (lambda_p 0.03, lambda_s 0.00003) has better LPIPS and +13 to 16 points of agreement with the independent classifier H2 at low SNR, for at most 1.3 dB of PSNR. C at c = 8 matches B at c = 16 on agreement up to 10 dB. Ablation and dose-response on lambda_s are included.
- Stage 3 (`A_kodak_psnr.png`, `A_kodak_success.png`): A on Kodak shows the cliff effect of each MCS, 1.5 to 2.2 dB from the Shannon limit.
- Stage 4 (`kodak_ABC_*.png`): C has the best LPIPS up to 10 dB and a better CLIP score than B at every SNR. A-ideal is above B in PSNR from about -3 dB (an upper bound, it needs to know the SNR). A-practical loses every image below 1.5 dB.
- Stage 5 (`uvg_*.png`): on UVG (Beauty, Bosphorus, Jockey, 60 frames, 512x288) the ranking is the same as on Kodak, and B and C flicker more than A-ideal (`uvg_tpsnr.png`, `uvg_frames_tpsnr_*dB.png`).
- Stage 6, extension (`F11_*.png`): with a keyframe every N = 12 frames and top-p latent block updates, 21 to 56% fewer symbols for the quality of B at k/4. The quality of B at k/2 is not reached below 20 dB (noise accumulates without feedback). The result is negative on Jockey (fast motion).

## Results CSV format

`run, system, c, ratio, channel, train_snr, test_snr, metric, mean, std`

Every system writes this same format so `plots.py` can compare them directly. From stage 3 on, the Kodak and UVG files add a `dataset` column (`kodak`, `uvg`, `uvg_<clip>`).

## References

- E. Bourtsoulatze, D. Burth Kurka, D. Gündüz, "Deep Joint Source-Channel Coding for Wireless Image Transmission," IEEE Trans. Cognitive Communications and Networking, 2019.
- R. Zhang, P. Isola, A. Efros, E. Shechtman, O. Wang, "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric" (LPIPS), CVPR 2018.
- J. Hoydis et al., "Sionna: An Open-Source Library for Next-Generation Physical Layer Research" (NVIDIA Sionna).
- Kodak Lossless True Color Image Suite (24 images).
- E. Agustsson, R. Timofte, "NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study" (DIV2K), CVPRW 2017.
- A. Mercat, M. Viitanen, J. Vanne, "UVG Dataset: 50/120fps 4K Sequences for Video Codec Analysis and Development," ACM MMSys 2020.
- OpenCLIP (`open_clip`), open-source implementation of CLIP, used for the CLIP score.
