"""Block diagrams of the article (figure family F0), drawn with matplotlib only.

Writes a vector PDF and a 300-dpi PNG of each figure:
  F0_systems   (full width)    the three systems A, B, C sharing one channel and the same k
  F0_encoder   (single column) layer stack of the DeepJSCC encoder and decoder
  F0_temporal  (full width)    temporal video scheme (keyframes and P-frame updates)

All visible text lives in LABELS (switch the article language by editing it only).
Facts were checked against semcom/models.py, channel.py, temporal.py, losses.py, separated.py.

Usage (from the repo root):  python article/make_block_diagrams.py [--out article/figures]
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

# ---------------------------------------------------------------- text (edit here to translate)
LABELS = {
    # shared
    "x": r"$x$",
    "x_hat": r"$\hat{x}$",
    "channel_title": "AWGN\nchannel",
    "channel_eq": r"$y = x + n$",
    "noise": r"$n$",
    "channel_note": (r"Same channel for A, B and C:  $y = x + n$,  $n \sim \mathcal{CN}(0,\,1/\mathrm{SNR})$,  "
                     "average power per complex symbol = 1,  $k$ complex symbols per image"),
    "legend_solid": "transmission path",
    "legend_dashed": "training only (loss, gradients)",
    "legend_side": "side information",
    # systems figure
    "title_A": "A  Separated scheme (JPEG + LDPC + QAM)",
    "title_B": "B  Syntactic DeepJSCC",
    "title_C": "C  Semantic DeepJSCC (same network as B)",
    "jpeg_enc": "JPEG\nencoder",
    "ldpc_enc": "5G NR LDPC\nencoder\n$n = 6144$",
    "qam_map": "QAM mapper\nQPSK, 16-QAM,\n64-QAM (5 MCS)",
    "demapper": "Soft\ndemapper\n(LLRs)",
    "ldpc_dec": "LDPC\ndecoder",
    "jpeg_dec": "JPEG\ndecoder",
    "A_note_left": ("JPEG quality chosen to fit the bit budget.\n"
                    r"A-ideal: bit budget $k\,\log_2(1+\mathrm{SNR})$," "\nerror-free (Shannon bound)"),
    "A_note_right": "lost image replaced\nby the mean image",
    "encoder_E": "CNN encoder $E$\n(5 conv, PReLU)",
    "decoder_D": "CNN decoder $D$\n(transposed conv,\nsigmoid)",
    "power_norm": "Power\nnormalization\n" r"$z\sqrt{k}/\|z\|$",
    "z": r"$z$",
    "loss_B": r"$\mathrm{MSE}(x,\hat{x})$",
    "loss_C": (r"$\mathrm{MSE}+\lambda_p\,\mathrm{LPIPS}(x,\hat{x})+\lambda_s\,L_{\mathrm{sem}}$" "\n"
               r"$L_{\mathrm{sem}}$ = cross-entropy of frozen ResNet-18 (CIFAR-10)" "\n"
               r"or $1-\cos$ of frozen ResNet-50 features (DIV2K)"),
    "gradients": r"gradients to $E$, $D$",
    # encoder figure
    "enc_title": "Encoder $E$   (shapes C×H×W)",
    "dec_title": "Decoder $D$",
    "enc_in": "Input image  3×32×32",
    "enc_l1": "Conv 3→16, s2, PReLU\n16×16×16",
    "enc_l2": "Conv 16→32, s2, PReLU\n32×8×8",
    "enc_l3": "Conv 32→32, s1, PReLU\n32×8×8",
    "enc_l4": "Conv 32→32, s1, PReLU\n32×8×8",
    "enc_l5": "Conv 32→c, s1, no activation\nc×8×8",
    "enc_norm": "Power normalization\n$z\\sqrt{k}/\\|z\\|$",
    "enc_channel": "AWGN channel",
    "dec_l1": "Deconv c→32, s1, PReLU\n32×8×8",
    "dec_l2": "Deconv 32→32, s1, PReLU\n32×8×8",
    "dec_l3": "Deconv 32→32, s1, PReLU\n32×8×8",
    "dec_l4": "Deconv 32→16, s2, PReLU\n16×16×16",
    "dec_l5": "Deconv 16→3, s2, sigmoid\n3×32×32",
    "dec_out": r"Output $\hat{x}$  3×32×32",
    "enc_notes": ("All kernels 5×5.   $k/n = c/96$:  c = 8 → 1/12,  c = 16 → 1/6,\n"
                  "c = 4 → 1/24,  c = 2 → 1/48.   143,443 parameters for c = 8.\n"
                  "Fully convolutional: the same network runs on 128×128 crops,\n"
                  "768×512 Kodak images and 512×288 video frames."),
    # temporal figure
    "tl_group": r"Group of $N$ frames",
    "tl_legend": "K: keyframe (full latent, $k$ symbols)\nP: P-frame (selective update)",
    "tx_title": "Transmitter",
    "rx_title": "Receiver",
    "t_x": r"$x_t$",
    "t_E": "Encoder $E$\n+ power\nnorm.",
    "t_z": r"$z_t$",
    "t_d": r"$d_t$",
    "t_select": "Keep the\n$\\mathrm{round}(p\\cdot 576)$\nblocks of\nlargest energy",
    "t_gain": "Gain $g$\n(avg power 1)",
    "t_state_tx": "Transmitter copy\n$\\hat{z}_{t-1}$ (clean)",
    "t_state_rx": "Receiver state\n$\\hat{z}_{t-1}$ (noisy)",
    "t_update_tx": r"$\hat{z}\leftarrow\hat{z}+d_{\mathrm{sel}}$",
    "t_div": r"$\div\, g$",
    "t_zhat": r"$\hat{z}_t$",
    "t_D": "Decoder\n$D$",
    "t_side": "side information: block indices and $g$ (error-free, charged at the Shannon rate)",
    "t_note": ("Block = 4×4 latent positions × 8 channels = 64 complex symbols = one 16×16 pixel macroblock "
               "(576 blocks per 512×288 frame).\n"
               "Keyframe: $z_t$ is sent in full, as in frame-by-frame coding, and both states are reset to it.\n"
               "No feedback: the receiver state accumulates the channel noise until the next keyframe.\n"
               "$E$ and $D$ are those of B or C, unchanged (no retraining)."),
}

# ---------------------------------------------------------------- style
INK = "#1a1a1a"
GREY = "#6b6b6b"
FILL_NET = "#e6e6e6"      # neural blocks
FILL_BAND = "#e1edf7"     # channel (accent 1, light)
BLUE = "#0072B2"          # accent 1: channel and side information
ORANGE = "#D55E00"        # accent 2: semantic loss
FILL_ORANGE = "#fbe6d6"
FILL_PANEL = "#f5f5f5"
FONT = 7.0

COL_W, FULL_W = 3.5, 7.16  # IEEE two-column widths in inches


@dataclass(frozen=True)
class Box:
    """Rectangle given by its centre; exposes anchor points for arrows."""
    cx: float
    cy: float
    w: float
    h: float

    @property
    def left(self) -> tuple:
        return (self.cx - self.w / 2, self.cy)

    @property
    def right(self) -> tuple:
        return (self.cx + self.w / 2, self.cy)

    @property
    def top(self) -> tuple:
        return (self.cx, self.cy + self.h / 2)

    @property
    def bottom(self) -> tuple:
        return (self.cx, self.cy - self.h / 2)


def new_canvas(width: float, height: float) -> tuple:
    """Figure whose axes cover it entirely, with data units equal to inches."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def block(ax, cx, cy, w, h, text, fc="white", ec=INK, lw=0.8, ls="-") -> Box:
    """Rounded box with centred text."""
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=FONT, color=INK, zorder=4, linespacing=1.15)
    return Box(cx, cy, w, h)


def label(ax, x, y, text, ha="center", va="center", color=INK, style="normal") -> None:
    ax.text(x, y, text, ha=ha, va=va, fontsize=FONT, color=color, fontstyle=style, zorder=5, linespacing=1.15)


def path(ax, pts, dashed=False, color=INK, lw=0.8, arrow=True) -> None:
    """Polyline through pts; with arrow=True the last segment carries the arrowhead."""
    ls = (0, (3, 2)) if dashed else "-"
    body = pts[:-1] if arrow else pts
    if len(body) >= 2:
        xs, ys = zip(*body)
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=2, solid_capstyle="butt")
    if arrow:
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=6.5, lw=lw, ls=ls,
                                     color=color, shrinkA=0, shrinkB=0, zorder=2))


def adder(ax, cx, cy, sign="+", r=0.1) -> Box:
    """Summing junction: circle with a sign inside."""
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=INK, lw=0.8, zorder=3))
    ax.text(cx, cy, sign, ha="center", va="center", fontsize=FONT + 1, zorder=4, color=INK)
    return Box(cx, cy, 2 * r, 2 * r)


def chain(ax, boxes) -> None:
    """Horizontal arrows between consecutive boxes."""
    for a, b in zip(boxes[:-1], boxes[1:]):
        path(ax, [a.right, b.left])


def legend(ax, x, y, side_info: bool = False) -> None:
    """Line legend: solid = transmission, dashed = training only (optionally dashed blue = side information)."""
    path(ax, [(x, y), (x + 0.3, y)])
    label(ax, x + 0.36, y, LABELS["legend_solid"], ha="left")
    x2 = x + 0.36 + 0.95
    path(ax, [(x2, y), (x2 + 0.3, y)], dashed=True, color=GREY)
    label(ax, x2 + 0.36, y, LABELS["legend_dashed"], ha="left")
    if side_info:
        x3 = x2 + 0.36 + 1.75
        path(ax, [(x3, y), (x3 + 0.3, y)], dashed=True, color=BLUE)
        label(ax, x3 + 0.36, y, LABELS["legend_side"], ha="left")


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- F0_systems
def channel_band(ax, x: float, w: float, y0: float, y1: float, rows: list) -> dict:
    """Vertical channel band with one noise adder per row y; returns the adders by row index."""
    ax.add_patch(Rectangle((x - w / 2, y0), w, y1 - y0, fc=FILL_BAND, ec=BLUE, lw=0.9, zorder=1))
    adders = {}
    for i, y in enumerate(rows):
        adders[i] = adder(ax, x, y)
        path(ax, [(x, y + 0.36), (x, y + 0.1)], color=BLUE)
        label(ax, x + 0.07, y + 0.3, LABELS["noise"], ha="left", color=BLUE)
        label(ax, x, y - 0.27, LABELS["channel_eq"], color=BLUE)
    return adders


def row_of_boxes(ax, x0: float, y: float, specs: list, h: float = 0.62, gap: float = 0.12) -> list:
    """Boxes laid left to right from x0; specs = [(width, label key), ...]."""
    boxes, x = [], x0
    for w, key in specs:
        boxes.append(block(ax, x + w / 2, y, w, h, LABELS[key]))
        x += w + gap
    return boxes


def draw_systems(out: Path) -> None:
    """Three rows (A, B, C) around one shared vertical channel band."""
    fig, ax = new_canvas(FULL_W, 6.0)
    ys = {"A": 4.9, "B": 3.3, "C": 1.8}
    band_x = 3.55
    adders = channel_band(ax, band_x, 0.9, 1.42, 5.95, list(ys.values()))
    label(ax, band_x, 5.65, LABELS["channel_title"], color=BLUE)
    x_end, xhat = 6.95, 7.05

    # A: separated scheme
    y, ad = ys["A"], adders[0]
    label(ax, 0.1, y + 0.55, LABELS["title_A"], ha="left")
    left = row_of_boxes(ax, 0.4, y, [(0.66, "jpeg_enc"), (0.78, "ldpc_enc"), (0.9, "qam_map")])
    right = row_of_boxes(ax, 4.12, y, [(0.72, "demapper"), (0.66, "ldpc_dec"), (0.66, "jpeg_dec")])
    label(ax, 0.1, y, LABELS["x"])
    path(ax, [(0.2, y), left[0].left])
    chain(ax, left)
    path(ax, [left[-1].right, ad.left])
    path(ax, [ad.right, right[0].left])
    chain(ax, right)
    path(ax, [right[-1].right, (x_end, y)])
    label(ax, xhat, y, LABELS["x_hat"])
    label(ax, 0.45, y - 0.5, LABELS["A_note_left"], ha="left", va="top", style="italic")
    label(ax, 7.1, y - 0.5, LABELS["A_note_right"], ha="right", va="top", style="italic")

    # B and C: same network, different loss
    for key, ad, loss_text, ec, fc, loss_cy, loss_w, loss_h in (
            ("B", adders[1], LABELS["loss_B"], INK, "white", 2.55, 1.5, 0.34),
            ("C", adders[2], LABELS["loss_C"], ORANGE, FILL_ORANGE, 0.95, 3.0, 0.62)):
        y = ys[key]
        label(ax, 0.1, y + 0.5, LABELS[f"title_{key}"], ha="left")
        enc = block(ax, 0.95, y, 1.1, 0.62, LABELS["encoder_E"], fc=FILL_NET)
        norm = block(ax, 2.4, y, 0.95, 0.62, LABELS["power_norm"], fc=FILL_NET)
        dec = block(ax, 5.2, y, 1.25, 0.62, LABELS["decoder_D"], fc=FILL_NET)
        label(ax, 0.1, y, LABELS["x"])
        path(ax, [(0.2, y), enc.left])
        path(ax, [enc.right, norm.left])
        path(ax, [norm.right, ad.left])
        path(ax, [ad.right, dec.left])
        path(ax, [dec.right, (x_end, y)])
        label(ax, xhat, y, LABELS["x_hat"])
        label(ax, (enc.right[0] + norm.left[0]) / 2, y + 0.11, LABELS["z"])
        # training only: x and x_hat feed the loss, its gradients flow back to E and D
        loss = block(ax, x_end - loss_w / 2 - 0.1, loss_cy, loss_w, loss_h, loss_text, fc=fc, ec=ec, ls="--")
        path(ax, [(0.1, y - 0.1), (0.1, loss_cy), loss.left], dashed=True, color=GREY)
        path(ax, [(xhat, y - 0.1), (xhat, loss_cy), loss.right], dashed=True, color=GREY)
        path(ax, [(dec.cx, loss.top[1]), dec.bottom], dashed=True, color=GREY)
        label(ax, dec.cx + 0.06, (loss.top[1] + dec.bottom[1]) / 2, LABELS["gradients"], ha="left", color=GREY)

    label(ax, FULL_W / 2, 0.38, LABELS["channel_note"], color=BLUE)
    legend(ax, 0.1, 0.12)
    save(fig, out, "F0_systems")


# ---------------------------------------------------------------- F0_encoder
def draw_encoder(out: Path) -> None:
    """Encoder going down on the left, decoder going up on the right (U shape)."""
    fig, ax = new_canvas(COL_W, 5.75)
    lx, rx, bw, bh = 0.86, 2.64, 1.6, 0.42
    ys = [5.05 - i * 0.62 for i in range(7)]   # row 0 = images, rows 1..5 = layers, row 6 = norm / channel
    label(ax, lx, 5.6, LABELS["enc_title"])
    label(ax, rx, 5.6, LABELS["dec_title"])

    def column(cx: float, keys: list) -> list:
        """Boxes of one column: images white, channel blue, layers grey."""
        out_boxes = []
        for i, (k, y) in enumerate(zip(keys, ys)):
            fc, ec = ("white", INK) if i == 0 else (FILL_NET, INK)
            if k == "enc_channel":
                fc, ec = FILL_BAND, BLUE
            out_boxes.append(block(ax, cx, y, bw, bh, LABELS[k], fc=fc, ec=ec))
        return out_boxes

    enc = column(lx, ["enc_in", "enc_l1", "enc_l2", "enc_l3", "enc_l4", "enc_l5", "enc_norm"])
    dec = column(rx, ["dec_out", "dec_l5", "dec_l4", "dec_l3", "dec_l2", "dec_l1", "enc_channel"])
    for a, b in zip(enc[:-1], enc[1:]):
        path(ax, [a.bottom, b.top])
    for a, b in zip(dec[1:], dec[:-1]):
        path(ax, [a.top, b.bottom])
    path(ax, [enc[-1].right, dec[-1].left])
    label(ax, COL_W / 2, 0.7, LABELS["enc_notes"], va="top")
    save(fig, out, "F0_encoder")


# ---------------------------------------------------------------- F0_temporal
def draw_timeline(ax, y: float) -> None:
    """Frames K P P ... P K with the group length N (first K to last P) marked by a bracket."""
    names = ["K", "P", "P", "...", "P", "K"]
    w, gap, x0 = 0.34, 0.06, 1.55
    for i, n in enumerate(names):
        cx = x0 + i * (w + gap) + w / 2
        if n == "...":
            label(ax, cx, y, "…")
        else:
            is_key = n == "K"
            block(ax, cx, y, w, 0.26, n, fc=FILL_BAND if is_key else "white", ec=BLUE if is_key else INK)
    first, last = x0, x0 + 4 * (w + gap) + w  # left edge of K, right edge of the last P
    by = y - 0.21
    ax.plot([first, first, last, last], [by + 0.06, by, by, by + 0.06], color=INK, lw=0.8, zorder=2)
    label(ax, (first + last) / 2, by - 0.1, r"$N$")
    label(ax, 0.1, y, LABELS["tl_group"], ha="left")
    label(ax, x0 + 6 * (w + gap) + 0.15, y, LABELS["tl_legend"], ha="left")


def draw_temporal(out: Path) -> None:
    """P-frame processing chain; the keyframe case is described in the note."""
    fig, ax = new_canvas(FULL_W, 4.45)
    draw_timeline(ax, 4.2)
    y, nh = 2.55, 0.62
    ax.add_patch(Rectangle((0.05, 0.75), 3.5, 2.5, fc=FILL_PANEL, ec=GREY, lw=0.6, zorder=0))
    ax.add_patch(Rectangle((4.45, 0.75), 2.66, 2.5, fc=FILL_PANEL, ec=GREY, lw=0.6, zorder=0))
    band_x = 4.0
    ax.add_patch(Rectangle((band_x - 0.3, 0.75), 0.6, 2.5, fc=FILL_BAND, ec=BLUE, lw=0.9, zorder=1))
    label(ax, band_x, 1.0, LABELS["channel_title"], color=BLUE)
    label(ax, 1.8, 0.87, LABELS["tx_title"], color=GREY)
    label(ax, 5.78, 0.87, LABELS["rx_title"], color=GREY)
    chan = adder(ax, band_x, y)
    path(ax, [(band_x, y + 0.36), (band_x, y + 0.1)], color=BLUE)
    label(ax, band_x + 0.07, y + 0.3, LABELS["noise"], ha="left", color=BLUE)

    # transmitter
    label(ax, 0.17, y, LABELS["t_x"])
    enc = block(ax, 0.72, y, 0.55, nh, LABELS["t_E"], fc=FILL_NET)
    sub = adder(ax, 1.38, y, "−")
    sel = block(ax, 2.18, y, 0.98, nh, LABELS["t_select"])
    gain = block(ax, 3.12, y, 0.72, nh, LABELS["t_gain"])
    path(ax, [(0.27, y), enc.left])
    path(ax, [enc.right, sub.left])
    label(ax, (enc.right[0] + sub.left[0]) / 2, y + 0.11, LABELS["t_z"])
    path(ax, [sub.right, sel.left])
    label(ax, (sub.right[0] + sel.left[0]) / 2, y + 0.11, LABELS["t_d"])
    path(ax, [sel.right, gain.left])
    path(ax, [gain.right, chan.left])
    state_tx = block(ax, 1.75, 1.45, 1.4, 0.5, LABELS["t_state_tx"], fc=FILL_NET)
    path(ax, [(sub.cx, state_tx.top[1]), sub.bottom])
    path(ax, [(sel.cx, sel.bottom[1]), (sel.cx, state_tx.top[1])])
    label(ax, sel.cx + 0.06, 1.95, LABELS["t_update_tx"], ha="left")

    # receiver
    div = block(ax, 4.85, y, 0.5, nh, LABELS["t_div"])
    acc = adder(ax, 5.5, y, "+")
    dec = block(ax, 6.3, y, 0.62, nh, LABELS["t_D"], fc=FILL_NET)
    path(ax, [chan.right, div.left])
    path(ax, [div.right, acc.left])
    path(ax, [acc.right, dec.left])
    path(ax, [dec.right, (6.95, y)])
    label(ax, 7.03, y, LABELS["x_hat"])
    label(ax, 5.8, y + 0.11, LABELS["t_zhat"])
    state_rx = block(ax, 5.5, 1.45, 1.4, 0.5, LABELS["t_state_rx"], fc=FILL_NET)
    path(ax, [(acc.cx, state_rx.top[1]), acc.bottom])
    path(ax, [(5.8 + 0.02, y), (5.8 + 0.02, state_rx.top[1] - 0.0)], arrow=True)

    # side information: error-free side channel from the transmitter to the receiver
    sy = 3.45
    path(ax, [sel.top, (sel.cx, sy), (acc.cx, sy), acc.top], dashed=True, color=BLUE)
    path(ax, [gain.top, (gain.cx, sy)], dashed=True, color=BLUE, arrow=False)
    path(ax, [(div.cx, sy), div.top], dashed=True, color=BLUE)
    label(ax, 4.0, sy + 0.1, LABELS["t_side"], color=BLUE)

    label(ax, FULL_W / 2, 0.33, LABELS["t_note"], va="center")
    save(fig, out, "F0_temporal")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("article/figures"), help="output folder")
    out = parser.parse_args().out
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "pdf.fonttype": 42})
    draw_systems(out)
    draw_encoder(out)
    draw_temporal(out)


if __name__ == "__main__":
    main()
