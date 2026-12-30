# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Independent, per-frame glyph selection."""

import cv2 as cv
import torch

from .model import grade, scores


def prep(pix):
    h, w = pix.shape[:2]
    img = pix.transpose(0, 2, 1, 3, 4).reshape(h * 24, w * 12, 3)
    sm = cv.GaussianBlur(img, (0, 0), 3.1)
    img = cv.addWeighted(img, 0.65, sm, 0.35, 0)
    return img.reshape(h, 24, w, 12, 3).transpose(0, 2, 1, 3, 4).reshape(h, w, 288, 3)


bias = torch.tensor(
    [0.55 if chr(j + 32) in " .:-=+/|\\*!xozX80#%MW@" else 0.0 for j in range(95)]
)


@torch.inference_mode()
def neural(net, pix):
    x = torch.tensor(prep(pix), dtype=torch.float32)[None] / 255.0
    toned = grade(x)
    d = toned.amax(-1)
    logits, _, _ = scores(net, d)
    mean = toned.mean(-2)
    m = d.mean(-1)
    flat = (1 - d.std(-1, unbiased=False) / 0.096).clamp(0, 1)
    k = (logits + (0.48 + flat[..., None] * 1.36) * bias).argmax(-1)
    mask = net.ink[k]
    ink = mask.mean(-1, keepdim=True).clamp_min(0.006)
    local = (toned * mask[..., None]).mean(-2) / ink
    rgb = (0.82 * mean + 0.18 * local) / ink
    rgb = rgb / rgb.amax(-1, keepdim=True).clamp_min(1)
    strength = ((m - 0.012) / 0.077).clamp(0, 1)
    rgb *= ((0.54 + 0.46 * strength) * (0.96 + 0.06 * m))[..., None]
    k = torch.where(m < 0.024, 0, k)
    rgb[k == 0] = 0
    return (
        torch.cat([(k + 32)[..., None], (rgb * 255).round().clamp(0, 255)], -1)[0]
        .byte()
        .numpy()
    )
