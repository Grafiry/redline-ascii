# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""The 12 x 24 REDLINE U-Net and its printable glyph atlas."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
COVER = 0.34
CW, CH = 12, 24
P = CW * CH


def ac(x):
    return x - x.mean(-1, keepdim=True)


def prior(x, ink):
    return -((x.mean(-1, keepdim=True) - ink.mean(-1)) / 0.039).square()


def atlas():
    raw = np.fromfile(ROOT / "glyphs.bin", dtype="uint8").reshape(128, 24, 12)
    return torch.from_numpy(raw[32:127].copy()).float() / 255


def glyphs():
    return atlas().reshape(95, P).contiguous()


class Block(nn.Sequential):
    def __init__(self, a, b):
        super().__init__(
            nn.Conv2d(a, b, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(b, b, 3, padding=1),
            nn.SiLU(),
        )


class Decoder(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.reduce = nn.Conv2d(a, b, 1)
        self.mix = Block(b * 2, b)

    def forward(self, x, skip):
        x = F.interpolate(self.reduce(x), scale_factor=2, mode="nearest")
        return self.mix(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        sizes = [48, 96, 192, 384, 704]
        self.down = nn.ModuleList(Block(i, o) for i, o in zip([36] + sizes, sizes))
        self.up = nn.ModuleList(
            Decoder(i, o) for i, o in zip(sizes[::-1], sizes[-2::-1])
        )
        self.head = nn.Sequential(
            nn.Conv2d(48 + 36, 96, 1), nn.SiLU(), nn.Conv2d(96, 95, 1)
        )

    def forward(self, x):
        h, w = x.shape[1:3]
        m = x.mean(-1, keepdim=True)
        x = torch.cat([x * 4 - 0.6, (x - m) / (0.06 + m)], dim=-1).permute(0, 3, 1, 2)
        if h % 16 or w % 16:
            x = F.pad(x, (0, (-w) % 16, 0, (-h) % 16), mode="replicate")
        inp = x
        skips = []
        for i, layer in enumerate(self.down):
            if i:
                skips.append(x)
                x = F.avg_pool2d(x, 2)
            x = layer(x)
        for layer, skip in zip(self.up, reversed(skips)):
            x = layer(x, skip)
        return self.head(torch.cat([x, inp], dim=1))[:, :, :h, :w].permute(0, 2, 3, 1)


class Normalize(nn.Module):
    def forward(self, x):
        # Keep per-pixel amplitudes bounded without depending on the crop.
        return x * torch.rsqrt(0.02 + x.square().mean(1, keepdim=True))


class DirectUNet(UNet):
    def __init__(self):
        super().__init__()
        self.register_buffer("direct_version", torch.tensor(1))
        for block in [*self.down, *(d.mix for d in self.up)]:
            block.add_module("normalize", Normalize())
        self.head = nn.Sequential(self.head[0], self.head[1], Normalize(), self.head[2])


class NativeUNet(DirectUNet):
    def __init__(self):
        super().__init__()
        self.register_buffer("native_version", torch.tensor(1))
        self.register_buffer("ink", glyphs() / COVER)
        self.down[0][0] = nn.Conv2d(2 * P, 48, 3, padding=1)
        self.head[0] = nn.Conv2d(48 + 2 * P, 96, 1)
        self.detail = nn.Linear(P, 95, bias=False)
        nn.init.zeros_(self.detail.weight)
        with torch.no_grad():
            self.head[-1].weight.mul_(0.1)
            self.head[-1].bias.zero_()

    def forward(self, x):
        assert x.shape[-1] == P
        v = ac(x)
        detail = v * torch.rsqrt(0.004 + v.square().mean(-1, keepdim=True))
        return super().forward(x) + 0.25 * self.detail(detail) + prior(x, self.ink)


# Continuous toe. Suppress sub-visible color grain without flattening
# narrow highlights inside a dark patch.
def grade(x):
    h = x.amax(-1, keepdim=True)
    gate = ((h - 0.021) / 0.155).clamp(0, 1)
    return (x * gate * (0.94 + 0.06 * h)).clamp(0, 1)


def scores(net, x):
    m = x.mean(-1, keepdim=True)
    # Prefer low-frequency strokes in smooth regions. The contrast head
    # still trains all 95 outputs, including glyphs outside the shortlist.
    pref = m + 0.046 * (1 - m) * (m / 0.14).clamp_max(1)
    raw = net(x) - prior(x, net.ink)
    contrast = x.std(dim=-1, keepdim=True, unbiased=False)
    shape = raw.clamp(-4, 4) * (0.51 + 0.68 * (contrast / 0.16).clamp(0, 1))
    score = shape - ((pref - net.ink.mean(-1)) / 0.048).square()
    return score, raw, pref


def load(weights=None):
    """Load independent array shards, or a state dict produced by redline.train."""
    path = Path(weights) if weights is not None else ROOT / "weights"
    net = NativeUNet()
    if path.is_dir():
        state = {}
        for shard in sorted(path.glob("*.npz")):
            with np.load(shard, allow_pickle=False) as arrays:
                for key in arrays.files:
                    if key in state:
                        raise ValueError(f"duplicate tensor {key}")
                    state[key] = torch.from_numpy(arrays[key])
    else:
        state = torch.load(path, weights_only=True, map_location="cpu")
    net.load_state_dict(state, strict=True)
    if not torch.equal(net.ink, glyphs() / COVER):
        raise ValueError("atlas does not match the checkpoint")
    return net.to(memory_format=torch.channels_last).eval()
