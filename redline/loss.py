# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Two training objectives used for the native grid and for DAWN scene training."""

import math

import torch
import torch.nn.functional as F

from .model import CH, COVER, CW, P, ac, grade, prior, scores


def rate(start, end, step, steps):
    phase = (step - 1) / max(steps - 1, 1)
    return end + (start - end) * 0.5 * (1 + math.cos(math.pi * phase))


@torch.no_grad()
def choose(logits, epsilon, rng):
    # argmax, rather than topk(1), is the deployed rule, including ties.
    top = logits.argmax(-1)
    if epsilon <= 0:
        return top, top
    u = torch.rand(top.shape, generator=rng, device="cpu").to(top.device)
    idx = (u.flatten() < epsilon).nonzero().flatten()
    scores = logits.flatten(0, -2).index_select(0, idx)
    greedy = top.flatten().index_select(0, idx)
    scores.scatter_(1, greedy[:, None], -torch.inf)
    _, ids = scores.topk(7, dim=-1)
    # Uniform over seven runners-up, even for high-confidence grids.
    j = torch.randint(7, (idx.numel(), 1), generator=rng, device="cpu").to(top.device)
    alternatives = ids.gather(1, j).squeeze(1)
    sampled = top.flatten().scatter(0, idx, alternatives).view_as(top)
    return sampled, top


def stats_avg(x, n):
    return F.avg_pool2d(x, n, 1, n // 2, count_include_pad=False)


def structural(a, b):
    # Three scales. Box windows, population moments. Use 1 - normalized
    # squared difference for identical tensors to give exactly unit SSIM.
    cs = []
    for level in range(3):
        d = a - b
        ma, mb, aa, bb, dd = stats_avg(
            torch.cat([a, b, a * a, b * b, d * d], 1), 5
        ).chunk(5, 1)
        delta = (ma - mb).square()
        variance = (aa - ma.square()).clamp_min(0) + (bb - mb.square()).clamp_min(0)
        c = 1 - (dd - delta).clamp_min(0) / (variance + 0.03**2)
        l = 1 - delta / (ma.square() + mb.square() + 0.01**2)
        if level == 0:
            ssim = 1 - (l * c).mean()
        cs.append((c * l if level == 2 else c).mean((1, 2, 3)).clamp(1e-5, 1))
        if level < 2:
            a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
    ms = 1 - (cs[0] ** 0.25 * cs[1] ** 0.35 * cs[2] ** 0.4).mean()
    return ssim, ms


def global_structure(d):
    # Compare complete row and column profiles, DC and spatial layout.
    return 0.25 * (
        d.mean((2, 3)).abs().mean()
        + d.mean(2).abs().mean()
        + d.mean(3).abs().mean()
        + F.avg_pool2d(d, 8, 8, ceil_mode=True).abs().mean()
    )


WEIGHTS = dict(recon=1.0, percept=0.8, edge=0.35, ssim=0.045, msssim=0.09, layout=0.45)


def quality(terms):
    return sum(terms[k] * v for k, v in WEIGHTS.items())


def diversity(hist):
    # Ignore background. Penalize concentration only above 0.13, not rarity.
    p = hist[1:] / hist[1:].sum().clamp_min(0.025)
    return (p.square().sum() - 0.13).clamp_min(0)


KERNELS = ((1, 0.015), (4, 0.06), (12, 1.0), (20, 0.5))


def pack(x):
    b, _, h, w = x.shape
    return (
        x.reshape(b, h // CH, CH, w // CW, CW)
        .permute(0, 1, 3, 2, 4)
        .reshape(b, h // CH, w // CW, P)
    )


def unpack(x):
    b, h, w, c = x.shape
    assert c == P
    return (
        x.reshape(b, h, w, CH, CW).permute(0, 1, 3, 2, 4).reshape(b, 1, h * CH, w * CW)
    )


def valid(x, k):
    if k == 1:
        return x
    return F.avg_pool2d(F.avg_pool2d(x, (1, k), 1), (k, 1), 1)


def blur(x, k):
    return valid(F.pad(x, (k - 1,) * 4), k)


def avg(x, k):
    # Separable unit-DC kernel. Ignore outside samples, even at edges.
    r = k // 2
    x = F.avg_pool2d(x, (1, k), 1, (0, r), count_include_pad=False)
    return F.avg_pool2d(x, (k, 1), 1, (r, 0), count_include_pad=False)


def perceptual(a, b):
    # Every band is evaluated at the original pixel lattice.
    d = a - b
    p, q, r, s = [avg(d, k) for k in (3, 11, 27, 59)]
    return (
        0.06 * (p - q).abs().mean()
        + 0.39 * (q - r).abs().mean()
        + 0.35 * (r - s).abs().mean()
        + 0.20 * s.abs().mean()
    )


def image_terms(pred, x):
    d = pred - x
    m = d.mean(-1).unsqueeze(1)
    a, b = unpack(pred), unpack(x)
    error = a - b
    # Wide view, original size and local stroke losses. No 3x6 target.
    fine = F.avg_pool2d(error, 12, 8).abs().mean()
    stroke = F.avg_pool2d(error, 3, 2).abs().mean()
    recon = (
        m.abs().mean()
        + 0.7 * F.avg_pool2d(m, 2).abs().mean()
        + 0.55 * fine
        + 0.05 * stroke
    )
    low = avg(error, 19)
    edge = 0.5 * (
        (low[:, :, :, 8:] - low[:, :, :, :-8]).abs().mean()
        + (low[:, :, 8:] - low[:, :, :-8]).abs().mean()
    )
    # Structural terms are multiscale by design; use overlapping windows.
    s, ms = structural(F.avg_pool2d(a, 12, 6), F.avg_pool2d(b, 12, 6))
    return dict(
        recon=recon,
        percept=perceptual(a, b),
        edge=edge,
        ssim=s,
        msssim=ms,
        layout=global_structure(m),
    )


@torch.no_grad()
def gram_cache(ink):
    v = ac(ink)
    grams = []
    for k, _ in KERNELS:
        footprint = blur(v.reshape(-1, 1, CH, CW), k).flatten(1)
        grams.append(footprint @ footprint.T)
    return grams


@torch.no_grad()
def utilities(x, ink, top, grams=None, calibrate=True):
    if grams is None:
        grams = gram_cache(ink)
    v = ac(ink)
    d = unpack(F.embedding(top, v) - ac(x))
    r = 0.0
    energy = 0.0
    for (k, weight), gram in zip(KERNELS, grams):
        adj = pack(valid(blur(d, k), k))
        energy = energy + weight * gram.diag() / P
        r = r + weight * (2 * (F.embedding(top, gram) - adj @ v.T) - gram.diag()) / P
    if calibrate:
        correlation = (r + energy) / (energy.clamp_min(0.001).sqrt() * 2)
        return 0.2 * r + 0.8 * correlation * energy.mean().sqrt() * 2
    return r


# The same glyph network is used for white, 16-level gray and RGB.
# Attribute intensity is solved analytically under the chosen mask.
def drive(x, mode):
    return x.amax(-1) if mode == "rgb" else x


def density(x, mode):
    m = drive(x, mode).mean(-1, keepdim=True)
    return m if mode == "white" else m + 0.115 * (1 - m) * (m / 0.10).clamp_max(1)


def classify(net, x, mode):
    d = drive(x, mode)
    z = net(d)
    if mode != "white":
        z = (
            z
            - prior(d, net.ink)
            - ((density(x, mode) - net.ink.mean(-1)) / 0.039).square()
        )
    return z


def foreground(x, draw, mode):
    # Match the mean for each channel; a small coverage-weighted term
    # picks up the color of thin lines. Round in the actual output space.
    if mode == "white":
        return torch.ones_like(draw[..., :1])
    if mode == "gray":
        x = x[..., None]
    amount = draw.mean(-1, keepdim=True).clamp_min(0.001)
    mean = x.mean(-2)
    local = (x * draw.unsqueeze(-1)).mean(-2) / amount
    fg = ((0.84 * mean + 0.16 * local) / amount).clamp(0, 1)
    levels = 15 if mode == "gray" else 255
    return (fg * levels).round() / levels


def render_terms(x, draw, mode, channel=None):
    fg = foreground(x, draw.detach(), mode)
    if mode == "rgb":
        if channel is None:
            # All channels, used for evaluation.
            values = [
                image_terms(draw * fg[..., i : i + 1], x[..., i]) for i in range(3)
            ]
            return {k: sum(v[k] for v in values) / 3 for k in values[0]}
        # Stochastic channel loss. Cycling all three avoids a dominant hue.
        return image_terms(draw * fg[..., channel : channel + 1], x[..., channel])
    return image_terms(draw * fg, x)


def joint_loss(z, x, g, t, a, grams, mode, channel):
    ink = g / COVER
    p = (z / 0.82).softmax(-1)
    d = drive(x, mode)
    goal_density = density(x, mode)
    shape = z + ((goal_density - ink.mean(-1)) / 0.039).square()
    surrogate = p @ ink + 0.25 * (ac(shape) @ ac(ink)) / ink.size(0)
    pred = F.embedding(a, ink) + (surrogate - surrogate.detach())
    terms = render_terms(x, pred, mode, channel)
    target = utilities(d, ink, t, grams)
    goal = ac(target) / target.std(dim=-1, keepdim=True, unbiased=False).clamp_min(
        0.009
    )
    fit = F.smooth_l1_loss(ac(shape), goal, beta=0.5)
    risk = (p * (ink.mean(-1) - goal_density).abs()).sum(-1).mean()
    usage = diversity(p.mean((0, 1, 2)))
    total = quality(terms) + 0.055 * usage + 0.7 * risk + 0.35 * fit
    return total, {**terms, "usage": usage, "risk": risk, "fit": fit}


def dawn_loss(net, x, grams, seed, i, steps):
    inp = grade(x)
    d = inp.amax(-1)
    z, raw, m = scores(net, d)
    chosen, greedy = choose(z.detach(), rate(0.045, 0.004, i, steps), seed)
    p = (z / 0.83).softmax(-1)
    ink = net.ink
    surrogate = p @ ink + 0.24 * (ac(raw) @ ac(ink)) / 95
    draw = F.embedding(chosen, ink) + (surrogate - surrogate.detach())
    terms = render_terms(inp, draw, "rgb", i % 3)
    # Regress the counterfactual benefit of all symbol substitutions.
    reward = utilities(d, ink, greedy, grams)
    target = ac(reward) / reward.std(-1, keepdim=True, unbiased=False).clamp_min(0.011)
    fit = F.smooth_l1_loss(ac(raw), target, beta=0.45)
    budget = (p * (m - ink.mean(-1)).abs()).sum(-1).mean()
    # Nearby smooth paint should not become a checkerboard of lettering.
    # Compare the predicted distributions, gated by the true pixel variation.
    coherence = 0
    for dim in (1, 2):
        w = torch.exp(-18 * torch.diff(d, dim=dim).abs().mean(-1))
        coherence += ((torch.diff(p, dim=dim).square().sum(-1)) * w).mean()
    # Penalize visible isolated marks in very dark regions.
    shadow = ((p[..., 1:].sum(-1)) * (1 - d.amax(-1) / 0.08).clamp_min(0)).mean()
    image = quality(terms)
    return (
        image
        + 0.32 * fit
        + 0.82 * budget
        + 0.058 * coherence
        + 0.13 * shadow
        + 0.045 * diversity(p.mean((0, 1, 2))),
        image,
        fit,
        coherence,
    )
