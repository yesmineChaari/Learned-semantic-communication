### Settings shared by all systems and experiments

| Group | Setting | Value |
|---|---|---|
| Training | Optimizer | Adam |
| Training | Learning rate | 0.001, divided by 10 at half of the epochs |
| Training | Batch size | 64 (CIFAR-10), 32 (DIV2K) |
| Training | Epochs | 30 (CIFAR-10), 100 (DIV2K) |
| Training | Random seed | 42 |
| Training | Model selection | last epoch, no best-epoch selection (all evaluated runs) |
| Training | Augmentation | CIFAR-10: random horizontal flip; DIV2K: random 128x128 crop and horizontal flip (p = 0.5), 16 crops per image per epoch |
| Training | Validation noise | seed 0, SNR in the middle of the training range |
| Training | Pixel range | [0, 1] |
| Channel | Channel | AWGN, noise variance 1 / SNR per complex symbol |
| Channel | Power normalization | per image, average power per complex symbol = 1 |
| Channel | Training SNR | fixed (1, 10 or 20 dB) or uniform in [0, 20] dB, drawn per image |
| Channel | Test noise seed | 1000 r + int(10 snr) for repeat r, identical for every system |
| Evaluation | Test SNR grid, CIFAR-10 | -5 to 25 (step 2.5) dB (13 points) |
| Evaluation | Test SNR grid, Kodak and UVG (B, C, A-practical) | -5, -2.5, -1 to 17.5 (step 0.5), 20, 22.5, 25 dB (43 points) |
| Evaluation | Test SNR grid, Kodak (A-ideal) | -5 to 25 (step 0.5) dB (61 points) |
| Evaluation | Test SNR grid, temporal video | 0, 5, 10, 20 dB (4 points) |
| Evaluation | Test set and noise repeats, CIFAR-10 | 2000 test images x 5 repeats |
| Evaluation | Test set and noise repeats, Kodak | 24 images x 10 repeats |
| Evaluation | Test set and noise repeats, UVG | 3 clips (Beauty, Bosphorus, Jockey) x 60 frames = 180 frames x 2 repeats |
| Evaluation | Image size and k per image, CIFAR-10 | 32x32: k = 256 (c = 8), 512 (c = 16) complex symbols |
| Evaluation | Image size and k per image, Kodak | 768x512: k = 98,304 (c = 8) complex symbols |
| Evaluation | Image size and k per image, UVG | 512x288: k = 36,864 (c = 8), 18,432 (c = 4), 9,216 (c = 2) complex symbols |
| Evaluation | Bandwidth ratio k/n | c / 96 (n = 3 H W real source values): 1/12 at c = 8 |
| Evaluation | Metrics, CIFAR-10 | PSNR, SSIM, LPIPS (VGG), H2 agreement, H2 accuracy, H1 agreement |
| Evaluation | Metrics, Kodak | PSNR, MS-SSIM, LPIPS (VGG), CLIP cosine, EfficientNet-B0 top-1 agreement |
| Evaluation | Metrics, UVG | PSNR, MS-SSIM, LPIPS (VGG), CLIP cosine, EfficientNet-B0 top-1 agreement, tPSNR |
| Evaluation | Referee, CIFAR-10 | H2 (MobileNetV2), never used in a loss: top-1 agreement between x and x_hat |
| Evaluation | Referees, Kodak and UVG | CLIP ViT-B-32 laion2b_s34b_b79k (cosine of image embeddings); EfficientNet-B0 (torchvision IMAGENET1K_V1) (top-1 agreement) |
| Networks inside the loss or the referees | Training only, CIFAR-10 | H1 (ResNet-18) cross-entropy term of the C loss; LPIPS (VGG) |
| Networks inside the loss or the referees | Training only, DIV2K | ResNet-50 (torchvision IMAGENET1K_V1) pooled features, 1 - cos term of the C loss; LPIPS (VGG) |

