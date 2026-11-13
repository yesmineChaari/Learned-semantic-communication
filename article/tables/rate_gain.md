### Rate saving and quality gain of the temporal scheme (B, UVG, groups of N = 12 frames)

| SNR (dB) | Saving k/4 (%) | Saving k/2 (%) | dPSNR k/4 (dB) | dPSNR k/2 (dB) | dtPSNR k/4 (dB) | dtPSNR k/2 (dB) |
|---|---|---|---|---|---|---|
| 0 | +56 | n.r. | +1.1 | -1.1 | +7.3 | +5.9 |
| 5 | +38 | n.r. | +1.2 | -0.7 | +4.9 | +3.9 |
| 10 | +27 | -25 | +1.2 | -0.3 | +2.3 | +2.2 |
| 20 | +21 | +7 | +1.1 | +0.1 | -0.9 | -0.2 |

- Run B_div2k_c8_rand, dataset uvg (3 clips pooled), groups of N = 12 frames. Rates are mean symbols per frame including side information; k is the full rate of the model (c = 8), k/2 and k/4 are the frame-by-frame B runs at c = 4 and c = 2.
- Saving = 1 - R_temporal / R_frame-by-frame, where R_temporal is the lowest temporal rate whose PSNR reaches the PSNR of frame-by-frame B at k/4 (resp. k/2), at the same test SNR. Positive means the temporal scheme needs fewer symbols.
- n.r. = not reached: no temporal point (any fraction p of updated blocks) attains the frame-by-frame PSNR of that rate.
- † = lower bound on the saving: the lowest temporal point already exceeds the target PSNR (bound = upper in uvg_rate_gain.csv), so the true rate is lower and the true saving higher.
- dPSNR and dtPSNR = temporal minus frame-by-frame B at equal rate (k/4, k/2); positive favours the temporal scheme. Both curves are interpolated linearly in log2 of the rate, without extrapolation.
