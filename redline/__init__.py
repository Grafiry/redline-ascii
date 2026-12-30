# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""REDLINE ASCII rendering API. Input and output images use RGB channel order."""

import cv2 as cv
import numpy as np

from .inference import neural
from .model import load
from .raster import draw, folded_head

RAMP = np.frombuffer(b" ..:--=+!/*ivooxzXZ00$88##%WM@", np.uint8)
MODES = ("neural", "color", "gray", "mono", "wire")


def tiles_for(image, columns):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected H x W x 3 uint8 RGB")
    h, w = image.shape[:2]
    if min(h, w, columns) < 1:
        raise ValueError("empty image or invalid columns")
    rows = max(1, round(h * columns / (2 * w)))
    if rows * columns > 65536:
        raise ValueError("more than 65536 cells, use fewer columns")
    frame = cv.resize(
        image,
        (columns * 12, rows * 24),
        interpolation=cv.INTER_AREA if w > columns * 12 else cv.INTER_LINEAR,
    )
    return frame.reshape(rows, 24, columns, 12, 3).transpose(0, 2, 1, 3, 4).copy()


def classic(tiles, mode):
    rgb = tiles.mean((2, 3), dtype="f") / 255
    peak = rgb.max(-1)
    light = 0.63 * peak + 0.37 * (rgb @ np.array([0.28, 0.58, 0.14], "f"))
    ch = RAMP[
        (light**0.934 * 1.132 * (len(RAMP) - 1)).astype(int).clip(0, len(RAMP) - 1)
    ]
    fg = rgb * (np.minimum(1, 0.045 + peak * 1.37) / peak.clip(0.001))[..., None]
    if mode == "wire":
        # Fit the principal axis of the brightest pixels inside each cell.
        y, x = np.mgrid[-11.5:12, -5.5:6].astype("f")
        basis = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y]).reshape(6, 288)
        lit = np.maximum(tiles[..., 1].astype("f") - 81, 0).reshape(*peak.shape, 288)
        m = lit @ basis.T
        _, cx, cy, xx, xy, yy = np.moveaxis(m / m[..., :1].clip(1), -1, 0)
        theta = np.arctan2(2 * (xy - cx * cy), xx - cx**2 - yy + cy**2) * 0.5
        ch = np.where(
            abs(theta) < 0.30,
            61,
            np.where(abs(theta) > 1.19, 124, np.where(theta > 0, 92, 47)),
        )
        strength = m[..., 0] / (288 * 92)
        for limit, c in [(0.14, 88), (0.235, 77), (0.34, 64)]:
            ch[strength > limit] = c
        ch[strength < 0.02] = 46
        ch[strength < 0.004] = 32
        fg.fill(1)
    elif mode == "mono":
        ch[light < 0.09] = 32
        fg.fill(1)
    elif mode == "gray":
        ch[light < 0.042] = 32
        fg[:] = (np.rint(np.clip(light * 1.37, 0, 1) * 15) / 15)[..., None] ** 0.73
    fg[ch == 32] = 0
    return np.dstack([ch, np.rint(fg * 255)]).astype("u1")


class Renderer:
    """Load a checkpoint once. Each call operates on just one frame."""

    def __init__(self, columns=120, mode="neural", weights=None):
        if mode not in MODES:
            raise ValueError(mode)
        self.columns = columns
        self.mode = mode
        self.head = None
        if mode == "neural":
            self.net = load(weights)
            self.head = folded_head(self.net)

    def _encode(self, tiles):
        return (
            neural(self.net, tiles)
            if self.mode == "neural"
            else classic(tiles, self.mode)
        )

    def cells(self, image):
        return self._encode(tiles_for(image, self.columns))

    def raster(self, image, detail=True, glow=True):
        tiles = tiles_for(image, self.columns)
        return draw(
            self._encode(tiles),
            tiles,
            self.head if detail else None,
            glow and self.mode in ("neural", "color"),
        )


def text(grid, ansi=False):
    """Serialize a renderer grid as ASCII, optionally with 24-bit foreground escapes."""
    lines = []
    for row in grid:
        chars = []
        prev = None
        for code, r, g, b in row:
            if not 32 <= code <= 126:
                raise ValueError("invalid printable ASCII code")
            if ansi and code != 32 and (r, g, b) != prev:
                chars.append(f"\033[38;2;{r};{g};{b}m")
                prev = (r, g, b)
            chars.append(chr(code))
        lines.append("".join(chars) + ("\033[0m" if ansi else ""))
    return "\n".join(lines) + "\n"
