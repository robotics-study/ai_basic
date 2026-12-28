"""Accuracy with few labels: a linear probe on frozen features against supervised training.

    python -m ai.representation.measure_ssl <MNIST folder> <seed>

All rows use the same encoder with a representation of 128 numbers and the same augmentation. The
projection used for training has 64 dimensions instead of the 3 that are drawn on the page.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ai.foundations.optimization import schedule
from ai.representation.train_ssl import BATCH, STEPS, Method, Views, train, views
from ai.vision.train_vit import digits

WIDTH, OUT = 128, 64
COUNTS = (1, 10, 100, 6000)             # labeled images per class; 6000 stands for all
METHODS: tuple[Method, ...] = ("negatives", "stop-gradient")


def labeled(y: Tensor, per_class: int, seed: int) -> Tensor:
    """Indices of the first `per_class` images of every class in a random order."""
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(300 + seed))
    return torch.cat([order[y[order] == k][:per_class] for k in range(10)])


def represent(net: Views, x: Tensor) -> Tensor:
    with torch.no_grad():
        return torch.cat([net.features(part) for part in x.split(1000)])


def probe(h: Tensor, y: Tensor, test: Tensor, truth: Tensor, decay: float = 1e-3) -> float:
    """Softmax regression on standardized features, solved by L-BFGS."""
    mean, scale = h.mean(0), h.std(0) + 1e-3
    a, b = (h - mean) / scale, (test - mean) / scale
    w = torch.zeros(10, h.shape[1] + 1, requires_grad=True)
    solver = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        solver.zero_grad()
        loss = F.cross_entropy(F.linear(a, w[:, :-1], w[:, -1]), y) + decay / 2 * w.square().sum()
        loss.backward()
        return loss

    solver.step(closure)  # type: ignore[no-untyped-call]
    return float((F.linear(b, w[:, :-1], w[:, -1]).argmax(1) == truth).float().mean())


def supervised(x: Tensor, y: Tensor, test: Tensor, truth: Tensor, steps: int, seed: int) -> float:
    """The same encoder with a linear classifier, trained on the labeled images alone."""
    torch.manual_seed(seed)
    net, head = Views(seed, WIDTH, OUT), nn.Linear(WIDTH, 10)
    parts = [*net.base.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(parts, 2e-3, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda n: schedule("cosine", n, steps, min(100, steps // 10)))
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        pick = torch.randint(len(x), (BATCH,), generator=generator)
        loss = F.cross_entropy(head(net.features(views(x[pick], generator))), y[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        plan.step()
    with torch.no_grad():
        return float((head(represent(net, test)).argmax(1) == truth).float().mean())


def main(argv: list[str], steps: int = STEPS) -> None:
    torch.set_num_threads(2)
    folder, seed = Path(argv[0]), int(argv[1])
    x, y = digits(folder, "train")
    test, truth = digits(folder, "t10k")
    subsets = {n: labeled(y, n, seed) for n in COUNTS}
    for method in (None, *METHODS):
        torch.manual_seed(seed)
        net = Views(seed, WIDTH, OUT)
        if method:
            train(method, x, steps, seed, net)
        h, g = represent(net, x), represent(net, test)
        scores = [probe(h[i], y[i], g, truth) for i in subsets.values()]
        print(f"seed {seed} probe on {method or 'random weights'}:",
              *(f"{s:.4f}" for s in scores), flush=True)
    scores = [supervised(x[i], y[i], test, truth, steps, seed) for i in subsets.values()]
    print(f"seed {seed} supervised:", *(f"{s:.4f}" for s in scores), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
