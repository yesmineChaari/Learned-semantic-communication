# Learned Semantic Communication for Image and Video Transmission

INSAT RT5, Futurs Réseaux Mobiles, Subject 07 (2026/2027).

We compare three ways of sending images over a noisy wireless channel with the same symbol budget:

| System | Description | Status |
|---|---|---|
| A | Separated scheme: JPEG + channel coding + modulation | to do |
| B | Syntactic DeepJSCC, trained with MSE | **done (this stage)** |
| C | Semantic DeepJSCC, same network, perceptual + semantic loss | to do |

## Setup

```bash
pip install -r requirements.txt
```

A GPU is strongly recommended (Google Colab or Kaggle, T4 is enough).

## Project layout

```
semcom/channel.py   power normalization, AWGN channel, Rayleigh fading (extension)
semcom/models.py    DeepJSCC encoder / decoder
semcom/metrics.py   PSNR, SSIM (one value per image)
check_channel.py    sanity check of the channel
train.py            training (writes runs/<name>/)
eval_sweep.py       evaluation over a range of SNRs (writes a CSV)
plots.py            figures from CSVs
```

## Conventions

- Pixels are in [0, 1].
- The encoder output is read as pairs (real, imaginary) = complex symbols.
- Average power per complex symbol is normalized to 1.
- Noise variance per complex symbol = 1 / SNR (linear), split equally between real and imaginary parts.
- Bandwidth ratio k/n = c / 96 (c = encoder output channels): c = 8 gives 1/12, c = 16 gives 1/6.

## Reproducing the results

```bash
# 1. channel sanity check: measured SNR must match target SNR
python check_channel.py

# 2. train system B on CIFAR-10 at ratio 1/12
python train.py --name B_cifar_c8_snr1  --c 8 --snr 1
python train.py --name B_cifar_c8_snr10 --c 8 --snr 10
python train.py --name B_cifar_c8_snr20 --c 8 --snr 20
python train.py --name B_cifar_c8_rand  --c 8 --snr_min 0 --snr_max 20

# 3. evaluate over SNR from -5 to 25 dB
python eval_sweep.py --runs B_cifar_c8_snr1 B_cifar_c8_snr10 B_cifar_c8_snr20 B_cifar_c8_rand \
                     --out results/cifar_B_mismatch.csv

# 4. figures
python plots.py --log runs/B_cifar_c8_snr10/log.csv --out figures/train_B_snr10.png
python plots.py --csv results/cifar_B_mismatch.csv --metric psnr --group train_snr --out figures/B_mismatch_psnr.png
python plots.py --csv results/cifar_B_mismatch.csv --metric ssim --group train_snr --out figures/B_mismatch_ssim.png
```

All random seeds are fixed (training seed 42; evaluation noise seeded per SNR and repeat, identical for every model).

## Results CSV format

`run, system, c, ratio, channel, train_snr, test_snr, metric, mean, std`

Every system writes this same format so `plots.py` can compare them directly.

## Reference

E. Bourtsoulatze, D. Burth Kurka, D. Gündüz, "Deep Joint Source-Channel Coding for Wireless Image Transmission," IEEE Trans. Cognitive Communications and Networking, 2019.
