# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Train from a folder of RGB frames using the original two loss functions."""

import argparse
import math
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import tiles_for
from .loss import choose, classify, dawn_loss, gram_cache, joint_loss, rate
from .model import NativeUNet, glyphs, load


def example(path, rng, rows, cols):
    frame = cv.imread(str(path))
    if frame is None:
        raise ValueError(f"cannot decode {path.name}")
    img = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    # Sample at the native cell scale, padding small images only as necessary.
    width = max(cols, min(224, round(img.shape[1] / 12)))
    grid = tiles_for(img, width)
    h, w = grid.shape[:2]
    if h < rows:
        grid = np.pad(
            grid, ((0, rows - h), (0, 0), (0, 0), (0, 0), (0, 0)), mode="edge"
        )
    y = int(rng.integers(max(0, h - rows) + 1))
    x = int(rng.integers(w - cols + 1))
    tile = grid[y : y + rows, x : x + cols]
    if rng.random() < 0.5:
        tile = tile[:, ::-1, :, ::-1]
    if rng.random() < 0.15:
        tile = tile[::-1, :, ::-1]
    return tile.reshape(rows, cols, 288, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("native", "dawn"), default="native")
    parser.add_argument("--init", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    images = sorted(
        p
        for p in a.images.rglob("*")
        if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.is_file()
    )
    if not images:
        parser.error("no JPEG or PNG training frames")
    if a.output.exists():
        parser.error("output already exists")
    native = a.stage == "native"
    steps = a.steps if a.steps is not None else (360 if native else 480)
    if steps < 1 or a.threads < 1:
        parser.error("steps and threads must be positive")
    torch.set_num_threads(a.threads)
    cv.setNumThreads(1)
    torch.manual_seed(37 if native else 83)
    rng = np.random.default_rng(37 if native else 91)
    seed = torch.Generator().manual_seed(139 if native else 127)
    net = load(a.init) if a.init else NativeUNet().to(memory_format=torch.channels_last)
    net.train()
    grams = gram_cache(net.ink)
    g = glyphs()
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.00038,
        weight_decay=0.01 if native else 0.008,
        foreach=False,
    )
    for i in range(1, steps + 1):
        samples = rng.choice(images, 2 if native else 3)
        x = (
            torch.tensor(
                np.stack([example(p, rng, 24 if native else 16, 48) for p in samples]),
                dtype=torch.float32,
            )
            / 255
        )
        cosine = math.cos(math.pi * i / steps)
        opt.zero_grad(set_to_none=True)
        if native:
            x = (
                x
                * torch.from_numpy(
                    rng.uniform(0.8, 1.2, (len(samples), 1, 1, 1, 1)).astype("f")
                )
            ).clamp(0, 1)
            mode = ("white", "gray", "rgb")[(i - 1) % 3]
            if mode != "rgb":
                x = (x @ torch.tensor([0.28, 0.58, 0.14]) * 255).round() / 255
            z = classify(net, x, mode)
            sel, top = choose(z.detach(), rate(0.05, 0.005, i, steps), seed)
            loss, _ = joint_loss(z, x, g, top, sel, grams, mode, ((i - 1) // 3) % 3)
            lr = 0.00038 * min(1, 0.2 + i / 45) * (0.12 + 0.44 * (1 + cosine))
        else:
            loss, *_ = dawn_loss(net, x, grams, seed, i, steps)
            lr = 0.000084 * min(0.2 + i / 32, 1) * (0.13 + 0.435 * (1 + cosine))
        opt.param_groups[0]["lr"] = lr
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), 0.7 if native else 0.5, error_if_nonfinite=True
        )
        opt.step()
        if i == 1 or i % 30 == 0 or i == steps:
            print(f"{a.stage} {i}/{steps} loss={loss.item():.6f}", flush=True)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(net.state_dict(), a.output)


if __name__ == "__main__":
    main()
