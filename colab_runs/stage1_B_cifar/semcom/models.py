"""
DeepJSCC model (Bourtsoulatze, Kurka, Gunduz, IEEE TCCN 2019).

image (B,3,H,W) in [0,1]
  -> Encoder -> z (B,c,H/4,W/4) -> power normalize -> channel (adds noise) -> Decoder
  -> reconstruction (B,3,H,W) in [0,1]

Bandwidth ratio:
  n = 3*H*W real source values
  k = c*(H/4)*(W/4) / 2 = c*H*W/32 complex symbols
  k/n = c/96     ->  c=8 gives 1/12,  c=16 gives 1/6
H and W must be divisible by 4.
"""
import torch
import torch.nn as nn

from .channel import power_normalize, channel


def conv(cin, cout, stride):
    return nn.Conv2d(cin, cout, kernel_size=5, stride=stride, padding=2)


def deconv(cin, cout, stride):
    # output_padding=1 when stride=2 so that size exactly doubles
    return nn.ConvTranspose2d(cin, cout, kernel_size=5, stride=stride, padding=2,
                              output_padding=stride - 1)


class Encoder(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            conv(3, 16, 2), nn.PReLU(),    # H/2
            conv(16, 32, 2), nn.PReLU(),   # H/4
            conv(32, 32, 1), nn.PReLU(),
            conv(32, 32, 1), nn.PReLU(),
            conv(32, c, 1),                # no activation: the values ARE the channel symbols
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            deconv(c, 32, 1), nn.PReLU(),
            deconv(32, 32, 1), nn.PReLU(),
            deconv(32, 32, 1), nn.PReLU(),
            deconv(32, 16, 2), nn.PReLU(),   # H/2
            deconv(16, 3, 2), nn.Sigmoid(),  # H, values in [0,1]
        )

    def forward(self, y):
        return self.net(y)


class DeepJSCC(nn.Module):
    def __init__(self, c: int = 8, channel_kind: str = "awgn"):
        super().__init__()
        self.c = c
        self.channel_kind = channel_kind
        self.encoder = Encoder(c)
        self.decoder = Decoder(c)

    def forward(self, x, snr_db):
        z = self.encoder(x)
        z = power_normalize(z)
        y = channel(z, snr_db, self.channel_kind)
        return self.decoder(y)

    @staticmethod
    def bandwidth_ratio(c: int) -> float:
        return c / 96
