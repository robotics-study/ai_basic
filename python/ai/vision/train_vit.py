"""Train the Vision Transformer on digits, and the CNN of ai/vision/cnn.py by the same procedure.

    python -m ai.vision.train_vit <folder with the MNIST .gz files> <output.bin> [steps]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ai.attention.train_transformer import Block, export
from ai.core import Params, save_weights
from ai.foundations.optimization import schedule
from ai.vision import cnn
from ai.vision.cnn_train import load

PATCH, HEADS, CLASSES = 4, 4, 10
STEPS = 3750                    # four passes over 60,000 images, as for the CNN


class Encoder(nn.Module):
    """Patch projection, class token, position embeddings and blocks without a mask."""

    def __init__(self, inputs: int, tokens: int, width: int, heads: int, depth: int,
                 extra: int = 1) -> None:
        super().__init__()
        self.patch = nn.Linear(inputs, width)
        self.cls = nn.Parameter(torch.randn(extra, width) * 0.02)
        self.position = nn.Parameter(torch.randn(extra + tokens, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, heads, causal=False) for _ in range(depth))
        self.n = nn.LayerNorm(width)

    def stream(self, x: Tensor) -> Tensor:
        """x: (batch, patches, inputs) -> normalized rows (batch, 1 + patches, width)."""
        z = torch.cat([self.cls.expand(len(x), -1, -1), self.patch(x)], 1) + self.position
        for block in self.blocks:
            z = block(z)
        return self.n(z)


def cut(x: Tensor, size: int = PATCH) -> Tensor:
    """The patches of a batch of images, in the order of ai.vision.vit.patches."""
    return F.unfold(x, size, stride=size).transpose(1, 2)


class VisionTransformer(Encoder):
    """With `distilled`, a second learned token is trained on the labels of a teacher."""

    def __init__(self, width: int = 64, depth: int = 3, distilled: bool = False) -> None:
        super().__init__(PATCH**2, (28 // PATCH) ** 2, width, HEADS, depth, 1 + distilled)
        self.head = nn.Linear(width, CLASSES)
        self.second = nn.Linear(width, CLASSES) if distilled else None

    def both(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        z = self.stream(cut(x))
        return self.head(z[:, 0]), None if self.second is None else self.second(z[:, 1])

    def forward(self, x: Tensor) -> Tensor:
        first, second = self.both(x)
        return first if second is None else (first.softmax(1) + second.softmax(1)).log()


class Cnn(nn.Module):
    """The layers and the initial weights of ai/vision/cnn.py, with any number of outputs."""

    def __init__(self, seed: int, outputs: int = CLASSES) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        start = cnn.init_params(rng)
        if outputs != CLASSES:
            start |= {"fc.w": rng.normal(0, np.sqrt(1 / 784), (784, outputs)),
                      "fc.b": np.zeros(outputs)}
        self.p = nn.ParameterDict({k.replace(".", "_"): torch.from_numpy(v).float()
                                   for k, v in start.items()})

    def forward(self, x: Tensor) -> Tensor:
        for name in ("conv1", "conv2"):
            x = F.conv2d(x, self.p[f"{name}_w"], self.p[f"{name}_b"], padding=1)
            x = F.max_pool2d(x.relu(), 2)
        return x.flatten(1) @ self.p["fc_w"] + self.p["fc_b"]


def shuffled(x: Tensor, order: Tensor | None) -> Tensor:
    """The images whose patch i is the patch order[i] of the input."""
    if order is None:
        return x
    rows = cut(x)[:, order].transpose(1, 2)
    return F.fold(rows, x.shape[-2:], PATCH, stride=PATCH)


def fit(net: nn.Module, x: Tensor, y: Tensor, steps: int, lr: float, seed: int, batch: int = 64,
        order: Tensor | None = None, teacher: nn.Module | None = None) -> None:
    """AdamW with a cosine schedule. Every batch is moved by up to two pixels, as for the CNN.

    With a teacher, the distillation token learns its most probable class.
    """
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda n: schedule("cosine", n, steps, min(100, steps // 10)))
    for _ in range(steps):
        pick = torch.randint(len(x), (batch,), generator=generator)
        dy, dx = torch.randint(-2, 3, (2,), generator=generator).tolist()
        seen = shuffled(torch.roll(x[pick], (dy, dx), (2, 3)), order)
        if teacher is None:
            loss = F.cross_entropy(net(seen), y[pick])
        else:
            assert isinstance(net, VisionTransformer)
            with torch.no_grad():
                taught = teacher(seen).argmax(1)
            first, second = net.both(seen)
            assert second is not None
            loss = (F.cross_entropy(first, y[pick]) + F.cross_entropy(second, taught)) / 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        plan.step()


def accuracy(net: nn.Module, x: Tensor, y: Tensor, order: Tensor | None = None) -> float:
    with torch.no_grad():
        hits = [(net(shuffled(a, order)).argmax(1) == b).float()
                for a, b in zip(x.split(500), y.split(500), strict=True)]
    return float(torch.cat(hits).mean())


def digits(folder: Path, split: str) -> tuple[Tensor, Tensor]:
    x, y = load(folder, split)
    return torch.from_numpy(x).float(), torch.from_numpy(y)


def main(argv: list[str]) -> None:
    torch.set_num_threads(2)
    folder, steps = Path(argv[0]), int(argv[2]) if len(argv) > 2 else STEPS
    torch.manual_seed(0)
    net = VisionTransformer()
    fit(net, *digits(folder, "train"), steps, 1e-3, 0)
    score = accuracy(net, *digits(folder, "t10k"))
    params: Params = export(net)
    save_weights(Path(argv[1]), params, tuple(k for k, v in params.items() if v.ndim == 2),
                 patch=PATCH, heads=HEADS, steps=steps, test_accuracy=round(score, 4))
    print(f"{sum(v.size for v in params.values())} parameters, test accuracy {score:.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
