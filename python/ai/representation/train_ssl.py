"""Train the digit encoder without labels, by six objectives on two views of each image.

    python -m ai.representation.train_ssl <MNIST folder> <frames.bin> [steps]

The output holds the embeddings of two views of 200 test digits at several steps of every run, and
the final encoders.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any, Literal, get_args

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ai.core import Params, save_weights
from ai.foundations.optimization import schedule
from ai.vision.train_vit import Cnn, digits

Method = Literal["negatives", "alignment", "stop-gradient", "no stop-gradient", "centering",
                 "no centering"]
STEPS, BATCH, SHOWN = 2000, 256, 200
FRAMES = (0, 10, 20, 40, 70, 100, 150, 200, 300, 450, 700, 1000, 1400, 2000)
TEMPERATURE = 0.2
PROTOTYPES = 32


def views(x: Tensor, generator: torch.Generator) -> Tensor:
    """Every image rotated, sheared, scaled and moved at random.

    Half of the views lose one 8 x 8 square. If all did, a complete image would be unlike
    everything the encoder has seen.
    """
    n = len(x)

    def draw(low: float, high: float) -> Tensor:
        return low + (high - low) * torch.rand(n, generator=generator)

    angle, shear = draw(-25, 25) * math.pi / 180, draw(-0.3, 0.3)
    across, down = draw(0.8, 1.25), draw(0.8, 1.25)
    cos, sin = angle.cos(), angle.sin()
    theta = torch.stack([
        torch.stack([across * cos, across * (shear * cos - sin), draw(-0.2, 0.2)], 1),
        torch.stack([down * sin, down * (shear * sin + cos), draw(-0.2, 0.2)], 1)], 1)
    grid = F.affine_grid(theta, [n, 1, 28, 28], align_corners=False)
    out = F.grid_sample(x, grid, align_corners=False)
    row, col = (torch.randint(0, 21, (2, n, 1, 1), generator=generator))
    r, c = torch.arange(28)[:, None], torch.arange(28)
    hole = (r >= row) & (r < row + 8) & (c >= col) & (c < col + 8)
    hole &= torch.rand(n, 1, 1, generator=generator) < 0.5
    return out * ~hole[:, None]


class Views(nn.Module):
    """The layers of ai/vision/cnn.py up to a representation h, then a projection to a sphere.

    Without batch normalization in the two small networks, the variant with a predictor and a
    stop-gradient collapsed as well.
    """

    def __init__(self, seed: int, width: int = 32, out: int = 3, hidden: int = 64) -> None:
        super().__init__()
        self.base = Cnn(seed, width)
        self.g1, self.g2 = nn.Linear(width, hidden), nn.Linear(hidden, out)
        self.norm = nn.BatchNorm1d(hidden)
        self.predictor = nn.Sequential(nn.Linear(out, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                                       nn.Linear(hidden, out))
        self.prototypes = nn.Parameter(torch.randn(PROTOTYPES, out))

    def features(self, x: Tensor) -> Tensor:
        h: Tensor = self.base(x).relu()
        return h

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(self.g2(self.norm(self.g1(self.features(x))).relu()), dim=1)

    def export(self) -> Params:
        """At test time the normalization is an affine map, so it becomes part of the layer g1."""
        out = {k.replace("_", "."): v for k, v in self.base.p.items()}
        assert self.norm.running_mean is not None and self.norm.running_var is not None
        scale = self.norm.weight / (self.norm.running_var + self.norm.eps).sqrt()
        out |= {"g1": scale[:, None] * self.g1.weight,
                "g1.b": scale * (self.g1.bias - self.norm.running_mean) + self.norm.bias,
                "g2": self.g2.weight, "g2.b": self.g2.bias}
        return {k: v.detach().double().numpy().copy() for k, v in out.items()}


class Objective:
    """The loss of one method, with the slow copy of the network and the center when needed."""

    def __init__(self, net: Views, method: Method, steps: int) -> None:
        self.net, self.method, self.steps = net, method, steps
        self.teacher = copy.deepcopy(net).requires_grad_(False)
        self.center = torch.zeros(PROTOTYPES)

    def scores(self, net: Views, z: Tensor) -> Tensor:
        return z @ F.normalize(net.prototypes, dim=1).T

    def __call__(self, a: Tensor, b: Tensor) -> Tensor:
        u, v = self.net(a), self.net(b)
        if self.method == "negatives":
            scores, pair = u @ v.T / TEMPERATURE, torch.arange(len(u))
            return (F.cross_entropy(scores, pair) + F.cross_entropy(scores.T, pair)) / 2
        if self.method == "alignment":
            return (u - v).square().sum(1).mean()
        if self.method in ("stop-gradient", "no stop-gradient"):
            p, q = (F.normalize(self.net.predictor(z), dim=1) for z in (u, v))
            s, t = (u.detach(), v.detach()) if self.method == "stop-gradient" else (u, v)
            return 1 - ((p * t).sum(1).mean() + (q * s).sum(1).mean()) / 2
        with torch.no_grad():
            taught = [self.scores(self.teacher, self.teacher(x)) for x in (a, b)]
        center = self.center if self.method == "centering" else torch.zeros(PROTOTYPES)
        targets = [((s - center) / 0.04).softmax(1) for s in taught]
        self.center = 0.9 * self.center + 0.1 * torch.cat(taught).mean(0)
        own = [(self.scores(self.net, z) / 0.1).log_softmax(1) for z in (u, v)]
        return -((targets[0] * own[1]).sum(1) + (targets[1] * own[0]).sum(1)).mean() / 2

    def after(self, step: int) -> None:
        """Move the slow copy toward the network by an average whose rate falls to zero."""
        rate = 1 - (1 - 0.99) * (1 + math.cos(math.pi * step / self.steps)) / 2
        with torch.no_grad():
            for slow, new in zip(self.teacher.parameters(), self.net.parameters(), strict=True):
                slow.lerp_(new, 1 - rate)


def train(method: Method, x: Tensor, steps: int, seed: int, net: Views,
          shown: tuple[Tensor, Tensor] | None = None, frames: tuple[int, ...] = ()
          ) -> list[Tensor]:
    """AdamW with a cosine schedule. Returns the embeddings of `shown` at the given steps."""
    generator = torch.Generator().manual_seed(seed)
    objective = Objective(net, method, steps)
    quick = list(net.predictor.parameters())
    others = [p for name, p in net.named_parameters() if not name.startswith("predictor")]
    # The predictor has to follow the encoder closely, so it learns ten times as fast.
    groups: list[dict[str, Any]] = [{"params": others}, {"params": quick, "lr": 2e-2}]
    optimizer = torch.optim.AdamW(groups, 2e-3, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda n: schedule("cosine", n, steps, min(100, steps // 10)))
    kept = []
    for step in range(steps + 1):
        if shown is not None and step in frames:
            net.eval()
            with torch.no_grad():
                kept.append(torch.stack([net(v) for v in shown]))
            net.train()
        if step == steps:
            break
        pick = torch.randint(len(x), (BATCH,), generator=generator)
        loss = objective(views(x[pick], generator), views(x[pick], generator))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        plan.step()
        objective.after(step)
    return kept


def main(argv: list[str]) -> None:
    torch.set_num_threads(2)
    folder, steps = Path(argv[0]), int(argv[2]) if len(argv) > 2 else STEPS
    x, _ = digits(folder, "train")
    test, labels = digits(folder, "t10k")
    generator = torch.Generator().manual_seed(0)
    shown = views(test[:SHOWN], generator), views(test[:SHOWN], generator)
    frames = tuple(f * steps // STEPS for f in FRAMES)
    out: Params = {}
    for i, method in enumerate(get_args(Method)):
        torch.manual_seed(0)
        net = Views(0)
        kept = train(method, x, steps, 0, net, shown, frames)
        out[f"z{i}"] = torch.stack(kept).double().numpy()
        out |= {f"m{i}.{k}": v for k, v in net.export().items()}
        z = kept[-1][0]
        print(f"{method}: spread of the embeddings {float(z.std(0).norm()):.4f}", flush=True)
    int8 = tuple(k for k, v in out.items() if v.ndim > 1)
    save_weights(Path(argv[1]), out, int8, methods=list(get_args(Method)), steps=steps,
                 frames=list(frames), temperature=TEMPERATURE, labels=labels[:SHOWN].tolist())


if __name__ == "__main__":
    main(sys.argv[1:])
