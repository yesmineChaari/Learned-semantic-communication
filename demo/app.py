"""Live demo: learned semantic communication (DeepJSCC, systems B and C) against the classical
separated scheme (system A: JPEG + channel code) over an AWGN channel. CPU only.

  python demo/app.py [--port 7860] [--share]
  python demo/app.py --prepare_uvg        (downloads the Bosphorus clip used by the video tab)

Code of the project is imported from colab_runs/stage6_temporal (frozen, never edited here).
Noise convention: before each system uses the channel, torch.manual_seed(1000 * r + int(snr * 10)),
r being the noise realization chosen in the UI, so B and C see exactly the same noise.
"""
import argparse
import hashlib
import math
import os
import sys
import tempfile
import time

sys.dont_write_bytecode = True
DEMO = os.path.dirname(os.path.abspath(__file__))
STAGE = os.path.join(DEMO, "..", "colab_runs", "stage6_temporal")
sys.path.insert(0, os.path.normpath(STAGE))

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from semcom.channel import awgn, power_normalize
from semcom.kodak import kodak_mean, load_kodak, mean_image
from semcom.kodak_metrics import KodakMetrics
from semcom.metrics import lpips_dist, psnr
from semcom.models import DeepJSCC
from semcom.separated import (MCS_TABLE, LinkSim, ideal_budget, info_budget, jpeg_decode, jpeg_fit,
                              jpeg_table, send_image_practical)
from semcom.temporal import transmit_clip

DEVICE = "cpu"
MODELS_DIR = os.path.join(DEMO, "models")
DATA_DIR = os.path.join(DEMO, "data")
UVG_DIR = os.path.join(DATA_DIR, "uvg", "Bosphorus")
N_FRAMES, BATCH, TPSNR_CAP = 60, 12, 100.0
AUTO = "auto (best MCS for this SNR, transmitter must know the SNR)"
# Lowest SNR (dB) at which every Kodak image was received intact, per MCS (our link-level results).
THRESHOLDS = [("QPSK-1/2", 1.5), ("QPSK-3/4", 4.5), ("16QAM-1/2", 7.0), ("16QAM-3/4", 11.0), ("64QAM-2/3", 14.5)]
COLORS = {"B": "#138A86", "C": "#5B3CC4", "A-ideal": "#1B1740", "A-practical": "#8A8A99"}
SNR_GRID = [-5 + 2.5 * i for i in range(13)]


def load_run(run: str) -> DeepJSCC:
    """DeepJSCC of a finished run stored in demo/models/runs/<run>/last.pt (same logic as eval_sweep.load_run)."""
    ckpt = torch.load(os.path.join(MODELS_DIR, "runs", run, "last.pt"), map_location=DEVICE, weights_only=False)
    cfg = ckpt["config"]
    model = DeepJSCC(c=cfg["c"], channel_kind=cfg["channel"]).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    return model.eval().requires_grad_(False)


def seed_noise(snr: float, r: int) -> None:
    """Seed the global RNG as in the project's evaluation."""
    torch.manual_seed(1000 * int(r) + int(snr * 10))


def auto_mcs(snr: float) -> str:
    """Highest-rate MCS whose measured threshold is at or below snr (QPSK-1/2 below all thresholds)."""
    ok = [name for name, thr in THRESHOLDS if thr <= snr]
    return ok[-1] if ok else THRESHOLDS[0][0]


def to_numpy(x: torch.Tensor) -> np.ndarray:
    """(3,H,W) float in [0,1] -> (H,W,3) uint8."""
    return (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def prepare_upload(img: np.ndarray) -> torch.Tensor:
    """Uploaded RGB array -> (3,H,W) float. Long side at most 768, then H and W cropped to multiples of
    64, with H*W a multiple of 3 (so that the LDPC codewords fill k symbols exactly for every MCS).
    This is stricter than 'multiple of 4' because system A needs whole codewords."""
    pil = Image.fromarray(img).convert("RGB")
    scale = min(1.0, 768 / max(pil.size))
    pil = pil.resize((max(1, round(pil.width * scale)), max(1, round(pil.height * scale))), Image.LANCZOS)
    h, w = pil.height // 64 * 64, pil.width // 64 * 64
    while w >= 192 and (h * w) % 3:
        w -= 64
    if h < 64 or w < 192:
        raise gr.Error("Image too small: need at least 64 x 192 pixels after resizing.")
    x = torch.from_numpy(np.asarray(pil.crop((0, 0, w, h)), dtype=np.float32) / 255.0)
    return x.permute(2, 0, 1).contiguous()


class Demo:
    """Models, metrics and caches shared by the three tabs."""

    def __init__(self) -> None:
        print("loading Kodak ...", flush=True)
        self.kodak = dict(load_kodak(DATA_DIR))
        self.mean = kodak_mean(list(self.kodak.items()))
        print("loading metrics (LPIPS, CLIP, EfficientNet-B0) ...", flush=True)
        self.km = KodakMetrics(DEVICE)
        self.models = {}
        for key, run in (("B", "B_div2k_c8_rand"), ("C", "C_div2k_c8_rand")):
            print(f"loading model {key} ({run}) ...", flush=True)
            self.models[key] = load_run(run)
        self.sims, self.tables, self.refs = {}, {}, {}

    def sim(self, mcs: str) -> LinkSim:
        """LinkSim of an MCS, built on first use."""
        if mcs not in self.sims:
            self.sims[mcs] = LinkSim(MCS_TABLE[mcs], DEVICE)
        return self.sims[mcs]

    def table(self, x: torch.Tensor) -> dict:
        """JPEG table of an image (qualities 1..100), cached by image content."""
        key = hashlib.md5(x.numpy().tobytes()).hexdigest()
        if key not in self.tables:
            self.tables[key] = jpeg_table(x, range(1, 101))
        return self.tables[key]

    def reference(self, x: torch.Tensor) -> dict:
        """CLIP embedding and EfficientNet label of an original (1,3,H,W), cached by content."""
        key = hashlib.md5(x.numpy().tobytes()).hexdigest()
        if key not in self.refs:
            self.refs[key] = self.km.reference(x)
        return self.refs[key]

    @torch.no_grad()
    def deepjscc(self, key: str, x: torch.Tensor, snr: float, r: int):
        """(received image, sent latents, received latents) of system B or C for x (1,3,H,W)."""
        model = self.models[key]
        z = power_normalize(model.encoder(x))
        seed_noise(snr, r)
        y = awgn(z, snr)
        return model.decoder(y).clamp(0, 1), z, y

    @torch.no_grad()
    def system_a(self, x: torch.Tensor, snr: float, r: int, mcs: str | None):
        """A-ideal (mcs None) or A-practical. Returns (image (3,H,W), info string, lost flag)."""
        size = tuple(x.shape[-2:])
        k = 8 * size[0] * size[1] // 32
        table = self.table(x[0])
        lost = mean_image(self.mean, *size)
        if mcs is None:
            jpeg, q = jpeg_fit(table, ideal_budget(k, snr))
            got = jpeg
        else:
            jpeg, q = jpeg_fit(table, info_budget(k, MCS_TABLE[mcs]))
            seed_noise(snr, r)
            got = send_image_practical(jpeg, k, self.sim(mcs), snr, DEVICE) if jpeg is not None else None
        if jpeg is None:
            return lost, "LOST (the JPEG does not fit the budget), receiver shows the mean colour", True
        img = jpeg_decode(got, size)
        if img is None:
            return lost, "LOST (decoding failed), receiver shows the mean colour", True
        note = f"JPEG quality {q}, {len(jpeg) * 8:,} bits"
        return img, note + ("" if got == jpeg else ", received with bit errors"), False

    def describe(self, x: torch.Tensor, x_hat: torch.Tensor, note: str) -> str:
        """Markdown metrics line of a received image."""
        x_hat = x_hat.unsqueeze(0) if x_hat.dim() == 3 else x_hat
        m = self.km.per_image(x, x_hat, self.reference(x))
        ref_label = int(self.reference(x)["label"])
        label = int(self.km.effb0_top1(x_hat))
        mark = "✓" if label == ref_label else "✗"
        return (f"PSNR {float(m['psnr']):.2f} dB  \nMS-SSIM {float(m['ms_ssim']):.3f}  \n"
                f"LPIPS {float(m['lpips']):.3f} (lower is better)  \nCLIP similarity {float(m['clip']):.3f}  \n"
                f"EfficientNet-B0 sees: {self.km.classes[label]} {mark}  \n{note}")

    def tab1(self, name: str, upload, snr: float, mcs_choice: str, r: int):
        """Send one image through A-ideal, A-practical, B and C. Generator: first yields the received
        images (a few seconds), then the same outputs with the metrics (LPIPS is slow on CPU)."""
        x = prepare_upload(upload)[None] if upload is not None else self.kodak[name][None]
        h, w = x.shape[-2:]
        mcs = auto_mcs(snr) if mcs_choice == AUTO else mcs_choice
        k = 8 * h * w // 32
        info = (f"Image {w} x {h}, n = 3HW = {3 * h * w:,} values, k = {k:,} complex symbols (ratio k/n = 1/12). "
                f"A-ideal bit budget at {snr:g} dB: {ideal_budget(k, snr):,} bits.")
        recv, notes, tags = [], [], ["A-ideal", f"A-practical ({mcs})", "B", "C"]
        for mc in (None, mcs):
            img, note, _ = self.system_a(x, snr, r, mc)
            recv.append(img[None])
            notes.append(note)
        for key in ("B", "C"):
            recv.append(self.deepjscc(key, x, snr, r)[0])
            notes.append("")
        outs = [to_numpy(x[0])] + [to_numpy(img[0]) for img in recv]
        pending = ["**Original**"] + [f"**{t}**  \n{n}  \n_computing metrics..._" for t, n in zip(tags, notes)]
        yield (info, *outs, *pending)
        orig_label = self.km.classes[int(self.reference(x)["label"])]
        texts = [f"**Original**  \nEfficientNet-B0 sees: {orig_label}"]
        texts += [f"**{t}**  \n" + self.describe(x, img, n) for t, img, n in zip(tags, recv, notes)]
        yield (info, *outs, *texts)

    def tab2(self, name: str, mcs: str, progress=None):
        """PSNR (full image) and LPIPS (central 256 x 256 crop, for speed) versus SNR of the four systems. Returns (table, figure)."""
        x = self.kodak[name][None]
        k = 8 * x.shape[-2] * x.shape[-1] // 32
        rows = {s: {"psnr": [], "lpips": []} for s in COLORS}
        for i, snr in enumerate(SNR_GRID):
            if progress is not None:
                progress((i, len(SNR_GRID)), desc=f"SNR {snr:g} dB")
            recv = {"A-ideal": self.system_a(x, snr, 0, None)[0][None], "A-practical": self.system_a(x, snr, 0, mcs)[0][None]}
            recv.update({key: self.deepjscc(key, x, snr, 0)[0] for key in ("B", "C")})
            for s, img in recv.items():
                rows[s]["psnr"].append(float(psnr(x, img)))
                rows[s]["lpips"].append(float(lpips_dist(center_crop(x), center_crop(img), self.km.lpips)))
        return rows, sweep_figure(rows, mcs)

    @torch.no_grad()
    def tab3(self, frames: torch.Tensor, snr: float, gop: int, p: float, key: str, r: int = 0):
        """Frame by frame (gop 1, p 1) against temporal coding on a clip (T,3,H,W).
        Returns (original, frame-by-frame, temporal) frame stacks and the summary table."""
        model = self.models[key]
        z = torch.cat([power_normalize(model.encoder(frames[b:b + BATCH])) for b in range(0, len(frames), BATCH)])
        seed_noise(snr, r)   # one draw per batch, as eval_temporal.draw_noise
        noise = torch.cat([torch.randn(z[b:b + BATCH].shape) for b in range(0, len(z), BATCH)])
        out = {}
        for tag, (g, q) in {"fbf": (1, 1.0), "temporal": (gop, p)}.items():
            y, symbols = transmit_clip(z, noise, snr, g, q)
            x_hat = torch.cat([model.decoder(y[b:b + BATCH]) for b in range(0, len(y), BATCH)]).clamp(0, 1)
            out[tag] = (x_hat, symbols, psnr(frames, x_hat).numpy(), tpsnr(frames, x_hat))
        (xf, sf, pf, tf), (xt, st, pt, tt) = out["fbf"], out["temporal"]
        saving = 100 * (1 - np.mean(st) / np.mean(sf))
        summary = (f"| | symbols per frame | mean PSNR (dB) | tPSNR (dB) |\n|---|---|---|---|\n"
                   f"| Frame by frame | {np.mean(sf):,.0f} | {pf.mean():.2f} | {np.nanmean(tf):.2f} |\n"
                   f"| Temporal (N = {gop}, p = {p}) | {np.mean(st):,.0f} | {pt.mean():.2f} | {np.nanmean(tt):.2f} |\n\n"
                   f"Temporal coding uses **{saving:.1f}%** fewer symbols here, but this is not a saving at equal "
                   f"quality: compare the PSNR too (the rate saving in our results is measured at equal PSNR against "
                   f"frame-by-frame models trained at lower rates). tPSNR is the PSNR between the reconstructed and "
                   f"the original frame differences (flicker measure, higher is steadier).")
        return (frames, xf, xt), summary

    def load_clip(self) -> torch.Tensor | None:
        """The 60 Bosphorus frames (T,3,H,W), or None if the clip is not prepared."""
        if not clip_ready():
            return None
        from semcom.uvg import load_uvg
        return torch.stack([img for _, img in load_uvg(DATA_DIR, ("Bosphorus",), N_FRAMES)])


def tpsnr(frames: torch.Tensor, x_hat: torch.Tensor) -> np.ndarray:
    """Temporal PSNR (T,) between reconstructed and original frame differences (NaN for frame 0).
    Reimplemented from eval_video.tpsnr (that module pulls in the whole evaluation stack)."""
    out = np.full(len(frames), np.nan)
    mse = ((x_hat[1:] - x_hat[:-1]) - (frames[1:] - frames[:-1])).pow(2).mean(dim=(1, 2, 3))
    out[1:] = [TPSNR_CAP if m == 0 else min(TPSNR_CAP, 10 * math.log10(1 / float(m))) for m in mse]
    return out


def center_crop(x: torch.Tensor, size: int = 256) -> torch.Tensor:
    """Central size x size crop of (1,3,H,W); LPIPS of the sweep is computed on it to keep the sweep fast on CPU."""
    h, w = x.shape[-2:]
    top, left = (h - size) // 2, (w - size) // 2
    return x[..., top:top + size, left:left + size]


def clip_ready() -> bool:
    """True if the Bosphorus clip holds the 60 PNG frames."""
    return os.path.isdir(UVG_DIR) and len([f for f in os.listdir(UVG_DIR) if f.endswith(".png")]) >= N_FRAMES


def sweep_figure(rows: dict, mcs: str) -> plt.Figure:
    """PSNR and LPIPS versus SNR, one curve per system."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, label in ((axes[0], "psnr", "PSNR (dB), higher is better"), (axes[1], "lpips", "LPIPS, lower is better")):
        for s, color in COLORS.items():
            ax.plot(SNR_GRID, rows[s][metric], marker="o", color=color, ls="--" if s == "A-practical" else "-",
                    label=f"A-practical ({mcs})" if s == "A-practical" else s)
        ax.set(xlabel="SNR (dB)", ylabel=label)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    return fig


def write_gif(frames: torch.Tensor, path: str) -> str:
    """Animated GIF of (T,3,H,W) frames at 12 fps."""
    imgs = [Image.fromarray(to_numpy(f)) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=83, loop=0)
    return path


def build_ui(demo_app: Demo) -> gr.Blocks:
    """The three-tab Gradio interface."""
    kodak_names = sorted(demo_app.kodak)
    mcs_names = list(MCS_TABLE)
    with gr.Blocks(title="Learned semantic communication: live demo") as ui:
        gr.Markdown("# Learned semantic communication: live demo\n"
                    "Image transmission over an AWGN channel with the same symbol budget k for every system.")
        with gr.Tab("Send one image"):
            with gr.Row():
                name = gr.Dropdown(kodak_names, value="kodim23", label="Kodak image")
                upload = gr.Image(label="Or upload your own image (used instead)", type="numpy", height=120)
            with gr.Row():
                snr = gr.Slider(-5, 25, value=5, step=0.5, label="SNR (dB)")
                mcs = gr.Dropdown([AUTO] + mcs_names, value=AUTO, label="A-practical MCS")
                noise_r = gr.Number(value=0, precision=0, label="Noise realization")
            go = gr.Button("Transmit", variant="primary")
            info = gr.Markdown()
            labels = ["Original", "A-ideal (JPEG + ideal capacity code)", "A-practical (JPEG + 5G LDPC + QAM)",
                      "B: DeepJSCC, MSE", "C: DeepJSCC, semantic loss"]
            images, texts = [], []
            with gr.Row():
                for lab in labels:
                    with gr.Column(min_width=160):
                        images.append(gr.Image(label=lab, interactive=False))
                        texts.append(gr.Markdown())
            ins, outs = [name, upload, snr, mcs, noise_r], [info, *images, *texts]
            go.click(demo_app.tab1, ins, outs, trigger_mode="always_last")
            snr.release(demo_app.tab1, ins, outs, trigger_mode="always_last")
        with gr.Tab("SNR sweep (cliff effect)"):
            with gr.Row():
                name2 = gr.Dropdown(kodak_names, value="kodim23", label="Kodak image")
                mcs2 = gr.Dropdown(mcs_names, value="QPSK-3/4", label="A-practical MCS")
            go2 = gr.Button("Run sweep", variant="primary")
            plot2 = gr.Plot()
            gr.Markdown("A-practical is flat above its threshold and collapses below it (cliff effect), "
                        "while B and C degrade gracefully. PSNR is computed on the full image, LPIPS on its central 256 x 256 crop "
                        "(to keep the sweep fast on CPU).")

            def sweep(n: str, m: str, progress=gr.Progress()):
                return demo_app.tab2(n, m, progress)[1]
            go2.click(sweep, [name2, mcs2], plot2)
        with gr.Tab("Video: frame by frame vs temporal"):
            if not clip_ready():
                gr.Markdown("The Bosphorus clip is missing. Prepare it with `python demo/app.py --prepare_uvg`, "
                            "then restart the app.")
            else:
                with gr.Row():
                    snr3 = gr.Slider(-5, 25, value=0, step=0.5, label="SNR (dB)")
                    gop = gr.Dropdown([4, 12, 60], value=12, label="Keyframe period N")
                    frac = gr.Dropdown([0.05, 0.1, 0.2, 0.4, 0.7, 1.0], value=0.1, label="Update fraction p")
                    system = gr.Radio(["B", "C"], value="B", label="System")
                go3 = gr.Button("Transmit the clip", variant="primary")
                with gr.Row():
                    gifs = [gr.Image(label=lab, format="gif", interactive=False)
                            for lab in ("Original", "Frame by frame", "Temporal")]
                summary = gr.Markdown()
                clip = {}

                def video(s: float, g: int, q: float, key: str, progress=gr.Progress()):
                    progress(0, desc="Encoding, transmitting, decoding 60 frames")
                    if "frames" not in clip:
                        clip["frames"] = demo_app.load_clip()
                    seqs, text = demo_app.tab3(clip["frames"], s, int(g), float(q), key)
                    tmp = tempfile.mkdtemp()
                    paths = [write_gif(sq, os.path.join(tmp, f"{n}.gif")) for sq, n in zip(seqs, ("orig", "fbf", "temporal"))]
                    return (*paths, text)
                go3.click(video, [snr3, gop, frac, system], [*gifs, summary])
    ui.queue(default_concurrency_limit=1)
    return ui


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--prepare_uvg", action="store_true", help="download and convert the Bosphorus clip, then exit")
    args = parser.parse_args()
    if args.prepare_uvg:
        from semcom.uvg import prepare_uvg
        prepare_uvg(DATA_DIR, clips=("Bosphorus",), n_frames=N_FRAMES)
        return
    ui = build_ui(Demo())
    ui.launch(server_name="127.0.0.1", server_port=args.port, share=args.share, inbrowser=True)


if __name__ == "__main__":
    main()
