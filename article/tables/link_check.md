### Validation of the system A link (LDPC n = 6144, QAM, AWGN)

| MCS | Modulation | Code rate | Spectral efficiency (bit/symbol) | Shannon threshold (dB) | Measured threshold (dB) | Gap (dB) |
|---|---|---|---|---|---|---|
| QPSK-1/2 | 4-QAM | 0.500 | 1.000 | 0.00 | 1.5 | 1.50 |
| QPSK-3/4 | 4-QAM | 0.750 | 1.500 | 2.62 | 4.5 | 1.88 |
| 16QAM-1/2 | 16-QAM | 0.500 | 2.000 | 4.77 | 7.0 | 2.23 |
| 16QAM-3/4 | 16-QAM | 0.750 | 3.000 | 8.45 | 10.5 | 2.05 |
| 64QAM-2/3 | 64-QAM | 0.667 | 4.000 | 11.76 | 14.0 | 2.24 |

- Measured threshold = lowest SNR from which every higher SNR of the grid has BLER of at most 0.01 (grid -2 to 16 dB, step 0.5 dB, 256 codewords per point); the script checks it against the thresholds printed in A_check_separated.txt. Shannon threshold = 10 log10(2^eff - 1) with eff = bits per QAM symbol x code rate.
