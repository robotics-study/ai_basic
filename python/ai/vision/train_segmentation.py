"""Train a U-Net on rendered scenes.

    python -m ai.vision.train_segmentation <output.bin> <variant> [steps] [seed]

Variants: "skip" (cross-entropy), "plain" (no maps from the encoder), "dice" (Dice loss) and
"prompt" (the mask of the one object under a selected point).
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ai.core import Params, save_weights
from ai.vision.shapes import SHAPES, SIZE, classes, owners
from ai.vision.training import Unit, export, fit, scenes

Variant = Literal["skip", "plain", "dice", "prompt"]
MAPS = (8, 16, 32, 48)
CLASSES = 1 + len(SHAPES)


class UNet(nn.Module):
    """The forward pass of segmentation.py. The name of a layer is the name of its weights."""

    def __init__(self, inp: int, out: int, skip: bool) -> None:
        super().__init__()
        self.skip = skip
        for name, a, b in zip(("enc1", "enc2", "enc3", "mid"), (inp, *MAPS), MAPS, strict=False):
            self.add_module(f"{name}_1", Unit(a, b))
            self.add_module(f"{name}_2", Unit(b, b))
        for i in (3, 2, 1):
            a, b = MAPS[i], MAPS[i - 1]
            self.add_module(f"dec{i}_up", nn.ConvTranspose2d(a, b, 2, 2))
            self.add_module(f"dec{i}", Unit(2 * b if skip else b, b))
        self.add_module("out", nn.Conv2d(MAPS[0], out, 3, padding=1))

    def forward(self, x: Tensor) -> Tensor:
        part: Callable[[str], nn.Module] = self.get_submodule
        kept: list[Tensor] = []
        for name in ("enc1", "enc2", "enc3", "mid"):
            x = part(f"{name}_2")(part(f"{name}_1")(F.max_pool2d(x, 2) if kept else x))
            kept.append(x)
        for i in (3, 2, 1):
            x = part(f"dec{i}_up")(x)
            x = part(f"dec{i}")(torch.cat([x, kept[i - 1]], 1) if self.skip else x)
        out: Tensor = part("out")(x)
        return out


def soft_dice(p: Tensor, g: Tensor) -> Tensor:
    """Mean Dice loss over the classes, summed over all pixels of the batch."""
    axes = (0, 2, 3)
    return (1 - (2 * (p * g).sum(axes) + 1) / (p.sum(axes) + g.sum(axes) + 1)).mean()


def train(variant: Variant, steps: int, count: int, seed: int = 0, batch: int = 32
          ) -> tuple[Params, float]:
    chosen, images = scenes(count)
    torch.manual_seed(seed)
    prompt = variant == "prompt"
    net = UNet(4 if prompt else 3, 1 if prompt else CLASSES, variant != "plain")
    if prompt:
        owner = torch.from_numpy(np.stack([owners(s) for s in chosen]).astype(np.int8))
        generator = torch.Generator().manual_seed(seed + 1)
        y, x = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")

        def loss(noisy: Tensor, pick: Tensor) -> Tensor:
            own = owner[pick]
            # Every image contains an object. The prompt is a random visible pixel of one.
            at = torch.multinomial((own >= 0).flatten(1).float(), 1, generator=generator)[:, 0]
            row, col = (at // SIZE)[:, None, None], (at % SIZE)[:, None, None]
            disc = ((y - row) ** 2 + (x - col) ** 2 <= 4).float()
            chosen_mask = (own == own.flatten(1).gather(1, at[:, None])[:, :, None]).float()
            score = net(torch.cat([noisy, disc[:, None]], 1))[:, 0]
            return F.binary_cross_entropy_with_logits(score, chosen_mask)
    else:
        label = torch.from_numpy(np.stack([classes(s) for s in chosen]).astype(np.uint8))

        def loss(noisy: Tensor, pick: Tensor) -> Tensor:
            scores, y = net(noisy), label[pick].long()
            if variant != "dice":
                return F.cross_entropy(scores, y)
            return soft_dice(scores.softmax(1), F.one_hot(y, CLASSES).permute(0, 3, 1, 2))

    last = fit(net, images, loss, steps, seed, batch)
    return export(net), last


def main(argv: list[str], count: int = 20_000) -> None:
    torch.set_num_threads(2)
    variant = next(v for v in get_args(Variant) if v == argv[1])
    steps = int(argv[2]) if len(argv) > 2 else 2000
    params, last = train(variant, steps, count, int(argv[3]) if len(argv) > 3 else 0)
    print(f"{sum(v.size for v in params.values())} parameters, loss {last:.4f}")
    save_weights(Path(argv[0]), params, tuple(k for k in params if k.endswith("w")), steps=steps,
                 variant=variant, loss=round(last, 4))


if __name__ == "__main__":
    main(sys.argv[1:])
