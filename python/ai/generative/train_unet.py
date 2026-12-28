"""Train the class-conditional noise prediction network on MNIST.

    python -m ai.generative.train_unet <folder with the MNIST .gz files> <output.bin> [steps]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from ai.core import Params, save_weights
from ai.foundations.optimization import schedule
from ai.generative.diffusion import BETA
from ai.generative.unet import GROUPS, NO_CLASS
from ai.vision.cnn_train import load

MAPS = (24, 48, 64)                      # number of maps at 28x28, 14x14 and 7x7
FEATURES, EMBEDDING = 32, 64
DROP = 0.1                               # share of examples trained without their class

Tensors = dict[str, Tensor]


def init(seed: int, maps: tuple[int, int, int] = MAPS) -> Tensors:
    generator = torch.Generator().manual_seed(seed)

    def normal(*shape: int, scale: float) -> Tensor:
        return torch.randn(shape, generator=generator) * scale

    a, b, c = maps
    p = {"time.w": normal(EMBEDDING, FEATURES, scale=FEATURES**-0.5),
         "time.b": torch.zeros(EMBEDDING),
         "class.w": normal(NO_CLASS + 1, EMBEDDING, scale=0.5),
         "in.w": normal(a, 1, 3, 3, scale=1 / 3), "in.b": torch.zeros(a)}
    for name, i, o in (("down1", a, a), ("down2", a, b), ("down3", b, c), ("mid", c, c),
                       ("up2", c + b, b), ("up1", b + a, a)):
        p |= {f"{name}.n1.g": torch.ones(i), f"{name}.n1.b": torch.zeros(i),
              f"{name}.c1.w": normal(o, i, 3, 3, scale=(9 * i) ** -0.5),
              f"{name}.c1.b": torch.zeros(o),
              f"{name}.e.w": torch.zeros(2 * o, EMBEDDING), f"{name}.e.b": torch.zeros(2 * o),
              f"{name}.n2.g": torch.ones(o), f"{name}.n2.b": torch.zeros(o),
              # A block starts as the identity: its last convolution is zero.
              f"{name}.c2.w": torch.zeros(o, o, 3, 3), f"{name}.c2.b": torch.zeros(o)}
        if i != o:
            p |= {f"{name}.s.w": normal(o, i, 1, 1, scale=i**-0.5), f"{name}.s.b": torch.zeros(o)}
    p |= {"out.n.g": torch.ones(a), "out.n.b": torch.zeros(a),
          "out.w": torch.zeros(1, a, 3, 3), "out.b": torch.zeros(1)}
    return {k: v.requires_grad_() for k, v in p.items()}


def block(p: Tensors, name: str, x: Tensor, emb: Tensor) -> Tensor:
    h = F.silu(F.group_norm(x, GROUPS, p[f"{name}.n1.g"], p[f"{name}.n1.b"]))
    h = F.conv2d(h, p[f"{name}.c1.w"], p[f"{name}.c1.b"], padding=1)
    scale, shift = F.linear(emb, p[f"{name}.e.w"], p[f"{name}.e.b"])[:, :, None, None].chunk(2, 1)
    h = F.group_norm(h, GROUPS, p[f"{name}.n2.g"], p[f"{name}.n2.b"])
    h = F.conv2d(F.silu(h * (1 + scale) + shift), p[f"{name}.c2.w"], p[f"{name}.c2.b"], padding=1)
    return h + (F.conv2d(x, p[f"{name}.s.w"], p[f"{name}.s.b"]) if f"{name}.s.w" in p else x)


def forward(p: Tensors, x: Tensor, t: Tensor, label: Tensor) -> Tensor:
    half = FEATURES // 2
    angle = 1000 * t[:, None] * 10000 ** (-torch.arange(half) / (half - 1))
    waves = torch.cat([angle.sin(), angle.cos()], 1)
    emb = F.silu(F.linear(waves, p["time.w"], p["time.b"]) + p["class.w"][label])

    def double(h: Tensor) -> Tensor:
        return F.interpolate(h, scale_factor=2.0)

    down1 = block(p, "down1", F.conv2d(x, p["in.w"], p["in.b"], padding=1), emb)
    down2 = block(p, "down2", F.avg_pool2d(down1, 2), emb)
    h = block(p, "mid", block(p, "down3", F.avg_pool2d(down2, 2), emb), emb)
    h = block(p, "up2", torch.cat([double(h), down2], 1), emb)
    h = block(p, "up1", torch.cat([double(h), down1], 1), emb)
    h = F.silu(F.group_norm(h, GROUPS, p["out.n.g"], p["out.n.b"]))
    return F.conv2d(h, p["out.w"], p["out.b"], padding=1)


def noisy(x: Tensor, t: Tensor, eps: Tensor) -> Tensor:
    ab = torch.exp(-BETA[0] * t - (BETA[1] - BETA[0]) * t**2 / 2)[:, None, None, None]
    return ab.sqrt() * x + (1 - ab).sqrt() * eps


def train(x: np.ndarray, y: np.ndarray, steps: int, batch: int = 64, seed: int = 0,
          maps: tuple[int, int, int] = MAPS, lr: float = 2e-3) -> tuple[Params, list[float]]:
    """Returns the running average of the weights and the loss of every step."""
    generator = torch.Generator().manual_seed(seed + 1)
    images = torch.from_numpy(2 * x.astype(np.float32) - 1)
    labels = torch.from_numpy(y)
    p = init(seed, maps)
    average = {k: v.detach().clone() for k, v in p.items()}
    optimizer = torch.optim.Adam(p.values(), lr)
    plan = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda n: schedule("cosine", n, steps, min(200, steps // 10)))
    losses = []
    for n in range(steps):
        pick = torch.randint(len(images), (batch,), generator=generator)
        dropped = torch.rand(batch, generator=generator) < DROP
        label = torch.where(dropped, NO_CLASS, labels[pick])
        t = torch.rand(batch, generator=generator)
        eps = torch.randn((batch, 1, 28, 28), generator=generator)
        loss = F.mse_loss(forward(p, noisy(images[pick], t, eps), t, label), eps)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        plan.step()
        losses.append(loss.item())
        # The first weights are far from the final ones, so the average starts with a short memory.
        decay = min(0.999, (n + 1) / (n + 10))
        with torch.no_grad():
            for k, v in average.items():
                v.lerp_(p[k], 1 - decay)
        if (n + 1) % 100 == 0:
            print(f"step {n + 1}/{steps} loss {np.mean(losses[-100:]):.4f}", flush=True)
    return {k: v.double().numpy() for k, v in average.items()}, losses


def main(argv: list[str]) -> None:
    torch.set_num_threads(2)
    steps = int(argv[2]) if len(argv) > 2 else 3500
    began = time.time()
    params, losses = train(*load(Path(argv[0]), "train"), steps)
    print(f"{time.time() - began:.0f} s, {sum(v.size for v in params.values())} parameters")
    matrices = tuple(k for k, v in params.items() if v.ndim > 1)
    save_weights(Path(argv[1]), params, matrices, steps=steps,
                 loss=round(float(np.mean(losses[-500:])), 4))


if __name__ == "__main__":
    main(sys.argv[1:])
