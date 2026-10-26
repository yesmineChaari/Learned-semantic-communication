"""
Sanity check of system A's link: 5G LDPC + QAM over our AWGN channel.

1. QAM constellations and mapped codewords must have average power 1.
2. SNR measured after channel.awgn on QAM symbols must match the target.
3. Uncoded QPSK BER must match theory Q(sqrt(SNR_lin)).
4. BLER and BER of every MCS versus SNR, and the SNR threshold (BLER <= 1% from there on)
   next to the Shannon SNR of the same spectral efficiency. Written to a CSV.

Run:  python check_separated.py [--n_cw 64] [--device cpu]
"""
import argparse
import csv
import math
import os
import time

import torch

from semcom import channel
from semcom.paths import resolve
from semcom.separated import MCS_TABLE, N_CW, LinkSim

p = argparse.ArgumentParser()
p.add_argument("--out_root", default=".")
p.add_argument("--out", default="results/A_bler.csv")
p.add_argument("--n_cw", type=int, default=64)
p.add_argument("--snrs", type=float, nargs="+", default=[-2 + 0.5 * i for i in range(37)])
p.add_argument("--mcs", nargs="+", default=list(MCS_TABLE), choices=list(MCS_TABLE))
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()
device = args.device


def q_func(x: float) -> float:
    return 0.5 * math.erfc(x / math.sqrt(2))


def qam_through_awgn(x: torch.Tensor, snr_db: float) -> torch.Tensor:
    """Complex symbols through channel.awgn (same conversion as LinkSim)."""
    z = channel.awgn(torch.view_as_real(x), snr_db)
    return torch.view_as_complex(z.contiguous())


sims = {name: LinkSim(MCS_TABLE[name], device) for name in args.mcs}

# 1. Power
print("1. Average power per symbol (must be about 1)")
torch.manual_seed(0)
for name, sim in sims.items():
    u = torch.randint(0, 2, (16, sim.mcs.info_per_cw), device=device).float()
    x = sim.mapper(sim.encoder(u))
    pts = sim.mapper.constellation.points
    print(f"  {name:>10}: constellation {pts.abs().pow(2).mean().item():.4f}, "
          f"mapped codewords {x.abs().pow(2).mean().item():.4f}")

# 2. Measured SNR
print("\n2. Measured SNR after channel.awgn on QAM symbols")
print(f"{'target SNR (dB)':>16} | {'measured SNR (dB)':>18}")
print("-" * 38)
sim0 = next(iter(sims.values()))
x = sim0.mapper(sim0.encoder(torch.randint(0, 2, (64, sim0.mcs.info_per_cw), device=device).float()))
for snr_db in [-5, 0, 10, 20]:
    y = qam_through_awgn(x, float(snr_db))
    measured = 10 * math.log10(x.abs().pow(2).sum().item() / (y - x).abs().pow(2).sum().item())
    print(f"{snr_db:>16} | {measured:>18.2f}")

# 3. Uncoded QPSK BER
print("\n3. Uncoded QPSK BER vs theory Q(sqrt(SNR_lin))")
print(f"{'SNR (dB)':>9} | {'measured':>10} | {'theory':>10} | {'bits':>9}")
print("-" * 48)
qpsk = LinkSim(MCS_TABLE["QPSK-1/2"], device)
for snr_db, n_bits in [(0, 2_000_000), (4, 2_000_000), (8, 4_000_000)]:
    torch.manual_seed(snr_db)
    bits = torch.randint(0, 2, (n_bits // 2, 2), device=device).float()
    y = qam_through_awgn(qpsk.mapper(bits.reshape(1, -1)), float(snr_db))
    llr = qpsk.demapper(y, 10 ** (-snr_db / 10))
    ber = ((llr > 0).float() != bits.reshape(1, -1)).float().mean().item()
    print(f"{snr_db:>9} | {ber:>10.3e} | {q_func(math.sqrt(10 ** (snr_db / 10))):>10.3e} | {n_bits:>9}")

# 4. BLER / BER of each MCS
print(f"\n4. Coded link, {args.n_cw} codewords of n = {N_CW} per point")
rows = []
for mi, (name, sim) in enumerate(sims.items()):
    mcs = sim.mcs
    print(f"\n{name} (m = {mcs.m}, R = {mcs.rate:.3f}, k_info = {mcs.info_per_cw})")
    print(f"{'SNR (dB)':>9} | {'BLER':>7} | {'BER':>10}")
    print("-" * 33)
    bler_by_snr = []
    for si, snr_db in enumerate(args.snrs):
        torch.manual_seed(1000 * mi + si)
        u = torch.randint(0, 2, (args.n_cw, mcs.info_per_cw), device=device).float()
        v = sim.transmit(u, snr_db)
        err = v != u
        bler = err.any(dim=1).float().mean().item()
        ber = err.float().mean().item()
        bler_by_snr.append(bler)
        rows.append([name, mcs.m, mcs.rate, snr_db, bler, ber, args.n_cw])
        print(f"{snr_db:>9.1f} | {bler:>7.3f} | {ber:>10.3e}")
    thr = None
    for i, s in enumerate(args.snrs):
        if all(b <= 0.01 for b in bler_by_snr[i:]):
            thr = s
            break
    shannon = 10 * math.log10(2 ** (mcs.m * mcs.rate) - 1)
    thr_txt = f"{thr:.1f} dB" if thr is not None else "not reached"
    print(f"-> {name}: threshold (BLER <= 0.01) {thr_txt}, Shannon {shannon:.2f} dB")

out = resolve(args.out_root, args.out)
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mcs", "m", "rate", "snr_db", "bler", "ber", "n_cw"])
    w.writerows(rows)
print(f"\nwrote {out}")

# Timing
sim = next(iter(sims.values()))
u = torch.randint(0, 2, (args.n_cw, sim.mcs.info_per_cw), device=device).float()
t0 = time.time()
sim.transmit(u, 10.0)
print(f"time per codeword ({sim.mcs.name}, {device}): {(time.time() - t0) / args.n_cw * 1000:.1f} ms")
