# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Rasterize parent cells and optional four-way subdivisions. No RGB underlay."""

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from .model import COVER, ROOT

FONT = np.fromfile(ROOT / "glyphs.bin", dtype=np.uint8).reshape(128, 24, 12)
SMALL = np.rint(FONT.reshape(128, 12, 2, 6, 2).mean((2, 4))).astype(np.uint8)
COVERAGE = FONT.mean((1, 2)).astype("f") / 255
BIAS = np.array(
    [0.48 if chr(i) in " .:-=+/|\\*!xozX80#%MW@" else 0 for i in range(32, 127)],
    dtype="f",
)


def smooth(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


@torch.inference_mode()
def folded_head(net):
    """Fold bilinear upsampling into the linear 95-way response matrix."""
    up = F.interpolate(
        torch.eye(72).view(72, 1, 12, 6),
        size=(24, 12),
        mode="bilinear",
        align_corners=False,
    )
    return net.detail.weight.numpy() @ up.flatten(1).numpy().T


def refine(tiles, grid, head):
    # Equivalent to the steady-state detail pass of the film, without the wipe.
    rows, cols = grid.shape[:2]
    parts = (
        tiles.reshape(rows, cols, 2, 12, 2, 6, 3)
        .transpose(0, 2, 1, 4, 3, 5, 6)
        .reshape(2 * rows, 2 * cols, 72, 3)
    )
    peak = parts.max(-1).astype("f") / 255
    tone = np.clip((peak - 0.021) / 0.155, 0, 1) * (0.94 + 0.06 * peak)
    d = peak * tone
    m = d.mean(-1)
    color = (parts * tone[..., None]).mean(-2) / 255
    std = d.std(-1)

    def quads(z):
        return (
            z.reshape(rows, 2, cols, 2, -1)
            .transpose(0, 2, 1, 3, 4)
            .reshape(rows, cols, 4, -1)
        )

    means = quads(m)[..., 0]
    hi = means.max(-1)
    rgb = quads(color)
    span = np.abs(rgb - rgb[:, :, :1]).max((2, 3))
    contrast = np.maximum(hi - means.min(-1), 0.84 * span) + 0.42 * np.sqrt(
        quads(std**2).mean((2, 3))
    )
    weight = smooth(0.030, 0.126, contrast) * smooth(0.036, 0.148, hi)
    weight *= 1 - 0.37 * (1 - smooth(0.12, 0.49, hi))
    weight[weight <= 0.025] = 0
    parent = grid[:, :, 0].repeat(2, 0).repeat(2, 1)
    valid = (weight.repeat(2, 0).repeat(2, 1) > 0) & (m >= 0.023)
    small = np.zeros((*m.shape, 4), dtype="u1")
    small[..., 0] = 32
    if not valid.any():
        return small, weight
    mean = m[valid, None]
    dev = std[valid, None]
    target = mean + 0.058 * (1 - mean) * np.minimum(1, mean / 0.14)
    density = COVERAGE[32:127] / COVER
    delta = (target - density) / 0.059
    response = ((d[valid] - mean) @ head.T) / np.sqrt(0.004 + dev**2)
    logits = (
        np.clip(response, -4, 4)
        - delta**2
        + BIAS * (0.55 + 0.95 * smooth(0.19, 0.012, dev))
    )
    logits += 0.56 * (parent[valid, None] == np.arange(32, 127))
    logits[np.abs(delta) > 3.4] = -np.inf
    logits[:, 0] = -np.inf
    best = logits.argmax(1)
    amount = np.minimum(1, mean[:, 0] / density[best].clip(0.004)) * (
        0.49 + 0.51 * smooth(0.009, 0.094, mean[:, 0])
    )
    rgb = color[valid]
    codes = np.column_stack(
        [
            32 + best,
            np.rint(
                255 * rgb * amount[:, None] / rgb.max(1, keepdims=True).clip(0.001)
            ),
        ]
    )
    codes[best == 0] = [32, 0, 0, 0]
    small[valid] = codes.astype("u1")
    return small, weight


def draw(grid, tiles=None, head=None, glow=True):
    rows, cols = grid.shape[:2]
    rgb = grid[..., 1:].astype("f")
    bg = np.zeros_like(rgb)
    if glow:
        flux = rgb * COVERAGE[grid[..., 0], None]
        bg = cv.sepFilter2D(
            flux,
            -1,
            np.array([0.08, 0.24, 0.36, 0.24, 0.08]),
            np.array([0.21, 0.58, 0.21]),
            borderType=cv.BORDER_REPLICATE,
        )
        bg = 0.84 * bg + np.array([3, 5, 9], dtype="f")

    def tile(cells, font, paper, boost):
        color = cells[..., 1:].astype("f")
        peak = color.max(-1, keepdims=True).clip(1)
        color *= np.minimum(1.4, 1 + 0.54 * (255 / peak - 1))
        a = (font[cells[..., 0]].astype("f") * (boost / 255)).clip(0, 1)
        return (
            paper[:, :, None, None, :]
            + a[..., None] * (color - paper)[:, :, None, None, :]
        )

    base = tile(grid, FONT, bg, 1)
    if head is not None:
        sub, alpha = refine(tiles, grid, head)
        fine = tile(sub, SMALL, bg.repeat(2, 0).repeat(2, 1), 1.21)
        fine = (
            fine.reshape(rows, 2, cols, 2, 12, 6, 3)
            .transpose(0, 2, 1, 4, 3, 5, 6)
            .reshape(base.shape)
        )
        base += (fine - base) * alpha[..., None, None, None]
    return (
        np.rint(base.transpose(0, 2, 1, 3, 4).reshape(rows * 24, cols * 12, 3))
        .clip(0, 255)
        .astype("u1")
    )
