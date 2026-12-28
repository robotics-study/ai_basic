"""What the training of the detector and of the U-Net shares: the images and the layers."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn

from ai.core import Params
from ai.foundations.optimization import schedule
from ai.foundations.rng import Rng
from ai.vision.shapes import NOISE, Scene, random_scene, render

FIRST_SEED = 1_000_000          # the pages show and measure scenes with small seeds


def scenes(count: int) -> tuple[list[Scene], Tensor]:
    """Training scenes and their images without noise as bytes."""
    chosen = [random_scene(Rng(FIRST_SEED + i)) for i in range(count)]
    images = np.stack([np.round(255 * render(s)).astype(np.uint8) for s in chosen])
    return chosen, torch.from_numpy(images)


class Unit(nn.Sequential):
    """Convolution, batch normalization, ReLU."""

    def __init__(self, inp: int, out: int, stride: int = 1) -> None:
        super().__init__(nn.Conv2d(inp, out, 3, stride, 1, bias=False), nn.BatchNorm2d(out),
                         nn.ReLU())


def export(net: nn.Module) -> Params:
    """Weights of all layers. The stored normalization is affine, so it is merged into them."""
    out: Params = {}
    for name, part in net.named_children():
        conv = part[0] if isinstance(part, Unit) else part
        assert isinstance(conv, nn.Conv2d | nn.ConvTranspose2d)
        w = conv.weight.detach().double().numpy()
        if isinstance(part, Unit):
            norm = part[1]
            assert isinstance(norm, nn.BatchNorm2d)
            assert norm.running_mean is not None and norm.running_var is not None
            scale = (norm.weight.detach() / (norm.running_var + norm.eps).sqrt()).double().numpy()
            b = norm.bias.detach().double().numpy() - scale * norm.running_mean.double().numpy()
            w = w * scale[:, None, None, None]
        else:
            assert conv.bias is not None
            b = conv.bias.detach().double().numpy()
        # Module names cannot contain a dot.
        out |= {f"{name.replace('_', '.')}.w": w, f"{name.replace('_', '.')}.b": b}
    return out


def fit(net: nn.Module, images: Tensor, loss: Callable[[Tensor, Tensor], Tensor], steps: int,
        seed: int, batch: int = 32, lr: float = 3e-3) -> float:
    """AdamW with a cosine schedule. `loss` receives noisy images and their indices.

    Returns the mean loss of the last tenth of the steps.
    """
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda n: schedule("cosine", n, steps, min(100, steps // 10)))
    net.train()
    losses, began = [], time.time()
    for n in range(steps):
        pick = torch.randint(len(images), (batch,), generator=generator)
        x = images[pick] / 255
        value = loss(x + NOISE * torch.randn(x.shape, generator=generator), pick)
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        plan.step()
        losses.append(value.item())
        if (n + 1) % 200 == 0:
            print(f"step {n + 1}/{steps} loss {np.mean(losses[-200:]):.4f} "
                  f"{time.time() - began:.0f} s", flush=True)
    return float(np.mean(losses[-max(steps // 10, 1):]))
