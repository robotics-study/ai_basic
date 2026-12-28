"""Train the detector on rendered scenes.

    python -m ai.vision.train_detection <output.bin> [steps] [gamma] [seed]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ai.core import Params, save_weights
from ai.vision.detection import CLASSES, STRIDE, STRIDES
from ai.vision.shapes import SIZE, Scene, box
from ai.vision.training import Unit, export, fit, scenes

MAPS = {"c1": 16, "c2": 16, "c3": 32, "c4": 32, "c5": 48, "c6": 48, "c7": 48}
RADIUS = 1.5                    # positives lie within this many strides of the center of a box
PRIOR = 0.01                    # initial probability of every class at every location


def targets(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    """Class index at every location (CLASSES where there is no object) and the box it predicts."""
    n = SIZE // STRIDE
    center = STRIDE * (np.arange(n) + 0.5)
    x, y = np.meshgrid(center, center)
    kinds, boxes = np.full((n, n), CLASSES), np.zeros((4, n, n))
    # The smallest object claims a location that several objects contain, so it is written last.
    for thing in sorted(scene.things, key=lambda t: -t.r):
        left, top, right, bottom = b = np.array(box(thing))
        near = np.maximum(abs(x - (left + right) / 2), abs(y - (top + bottom) / 2))
        here = (near <= RADIUS * STRIDE) & (x > left) & (x < right) & (y > top) & (y < bottom)
        kinds[here] = thing.kind
        boxes[:, here] = b[:, None]
    return kinds, boxes


def focal_loss(x: Tensor, y: Tensor, gamma: float, alpha: float = 0.25) -> Tensor:
    log_p = F.logsigmoid(torch.where(y > 0, x, -x))
    return (-torch.where(y > 0, alpha, 1 - alpha) * (1 - log_p.exp()) ** gamma * log_p).sum()


def iou_loss(distance: Tensor, true: Tensor) -> Tensor:
    """-log IoU of boxes that share a location, given by distances to left, top, right, bottom."""
    shared = torch.minimum(distance, true)
    area = (shared[0] + shared[2]) * (shared[1] + shared[3])
    a, b = ((d[0] + d[2]) * (d[1] + d[3]) for d in (distance, true))
    return -torch.log(area / (a + b - area)).sum()


def network(seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    net, inp = nn.Sequential(), 3
    for name, out in MAPS.items():
        net.add_module(name, Unit(inp, out, STRIDES[name]))
        inp = out
    head = nn.Conv2d(inp, CLASSES + 4, 3, padding=1)
    with torch.no_grad():
        head.weight.mul_(0.1)
        assert head.bias is not None
        head.bias[:CLASSES] = float(np.log(PRIOR / (1 - PRIOR)))
        head.bias[CLASSES:] = 1.0
    net.add_module("head", head)
    return net


def train(steps: int, count: int, gamma: float = 2, seed: int = 0, batch: int = 32
          ) -> tuple[Params, float]:
    chosen, images = scenes(count)
    pairs = [targets(s) for s in chosen]
    kinds = torch.from_numpy(np.stack([k for k, _ in pairs]))
    boxes = torch.from_numpy(np.stack([b for _, b in pairs]).astype(np.float32))
    center = STRIDE * (torch.arange(SIZE // STRIDE) + 0.5)
    y, x = torch.meshgrid(center, center, indexing="ij")
    here = torch.stack([x, y, x, y])
    sign = torch.tensor([1.0, 1, -1, -1])[:, None, None]
    net = network(seed)

    def loss(noisy: Tensor, pick: Tensor) -> Tensor:
        out = net(noisy)
        k = kinds[pick]
        found = k < CLASSES
        label = F.one_hot(k, CLASSES + 1)[..., :CLASSES].permute(0, 3, 1, 2)
        # Without focusing, all locations count equally, which is the cross-entropy.
        alpha = 0.25 if gamma > 0 else 0.5
        distance = STRIDE * torch.exp(out[:, CLASSES:].clamp(max=4))
        true = sign * (here - boxes[pick])
        total = focal_loss(out[:, :CLASSES], label, gamma, alpha) + iou_loss(
            distance.permute(1, 0, 2, 3)[:, found], true.permute(1, 0, 2, 3)[:, found])
        return total / found.sum().clamp(min=1)

    last = fit(net, images, loss, steps, seed, batch)
    return export(net), last


def main(argv: list[str], count: int = 20_000) -> None:
    torch.set_num_threads(2)
    steps = int(argv[1]) if len(argv) > 1 else 3000
    gamma = float(argv[2]) if len(argv) > 2 else 2.0
    params, last = train(steps, count, gamma, int(argv[3]) if len(argv) > 3 else 0)
    print(f"{sum(v.size for v in params.values())} parameters, loss {last:.4f}")
    save_weights(Path(argv[0]), params, tuple(k for k in params if k.endswith("w")), steps=steps,
                 gamma=gamma, loss=round(last, 4))


if __name__ == "__main__":
    main(sys.argv[1:])
