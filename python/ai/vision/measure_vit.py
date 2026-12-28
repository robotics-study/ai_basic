"""Numbers on the page about the Vision Transformer.

    python -m ai.vision.measure_vit <MNIST folder> rate
    python -m ai.vision.measure_vit <MNIST folder> size <training images>
    python -m ai.vision.measure_vit <MNIST folder> order <training images>
    python -m ai.vision.measure_vit <MNIST folder> distill <training images>
    python -m ai.vision.measure_vit <MNIST folder> position <digits_vit.bin>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from ai.core import Params, load_weights
from ai.vision.train_vit import STEPS, Cnn, VisionTransformer, accuracy, digits, fit

RATES = {"CNN": 2e-2, "ViT": 1e-3}          # chosen by `rate`
CANDIDATES = {"CNN": (2e-3, 5e-3, 1e-2, 2e-2, 5e-2), "ViT": (5e-4, 1e-3, 3e-3)}
SEEDS = 3
Data = tuple[Tensor, Tensor]


def build(name: str, seed: int, distilled: bool = False) -> nn.Module:
    torch.manual_seed(seed)
    return Cnn(seed) if name == "CNN" else VisionTransformer(distilled=distilled)


def subset(data: Data, count: int, seed: int) -> Data:
    pick = torch.randperm(len(data[0]), generator=torch.Generator().manual_seed(100 + seed))[:count]
    return data[0][pick], data[1][pick]


def rates(train: Data, steps: int, count: int = 1000, held_out: int = 5000) -> None:
    """Accuracy on training images that are not used, for each candidate learning rate."""
    x, y = train
    known = subset((x[:-held_out], y[:-held_out]), count, 0)
    for name, candidates in CANDIDATES.items():
        for lr in candidates:
            net = build(name, 0)
            fit(net, *known, steps, lr, 0)
            print(f"{name} rate {lr}: {accuracy(net, x[-held_out:], y[-held_out:]):.4f}",
                  flush=True)


def report(name: str, scores: list[float]) -> None:
    print(f"{name}: {np.mean(scores):.4f} [{min(scores):.4f}, {max(scores):.4f}]", flush=True)


def sizes(train: Data, test: Data, count: int, steps: int) -> None:
    for name, lr in RATES.items():
        scores = []
        for seed in range(SEEDS):
            net = build(name, seed)
            fit(net, *subset(train, count, seed), steps, lr, seed)
            scores.append(accuracy(net, *test))
        report(f"{name} {count}", scores)


def orders(train: Data, test: Data, count: int, steps: int) -> None:
    """The 49 patches of every image are rearranged by one fixed random permutation."""
    for name, lr in RATES.items():
        scores = []
        for seed in range(SEEDS):
            order = torch.randperm(49, generator=torch.Generator().manual_seed(200 + seed))
            net = build(name, seed)
            fit(net, *subset(train, count, seed), steps, lr, seed, order=order)
            scores.append(accuracy(net, *test, order))
        report(f"{name} {count} rearranged", scores)


def distillation(train: Data, test: Data, count: int, steps: int) -> None:
    """The teacher is a CNN trained on the same labeled images."""
    taught, teachers = [], []
    for seed in range(SEEDS):
        known = subset(train, count, seed)
        teacher = build("CNN", seed)
        fit(teacher, *known, steps, RATES["CNN"], seed)
        net = build("ViT", seed, distilled=True)
        fit(net, *known, steps, RATES["ViT"], seed, teacher=teacher)
        teachers.append(accuracy(teacher, *test))
        taught.append(accuracy(net, *test))
    report(f"teacher {count}", teachers)
    report(f"distilled ViT {count}", taught)


def position_similarity(params: Params) -> dict[int, float]:
    """Mean cosine similarity of the embeddings of patches by their squared distance."""
    e = params["position"][1:]
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    side = round(len(e) ** 0.5)
    row, col = np.divmod(np.arange(len(e)), side)
    distance = (row[:, None] - row) ** 2 + (col[:, None] - col) ** 2
    similarity = e @ e.T
    return {int(d): float(similarity[distance == d].mean()) for d in np.unique(distance)}


def main(argv: list[str], steps: int = STEPS) -> None:
    torch.set_num_threads(2)
    folder, what = Path(argv[0]), argv[1]
    if what == "position":
        for d, s in position_similarity(load_weights(Path(argv[2]))[0]).items():
            print(f"squared distance {d}: {s:.3f}")
        return
    train = digits(folder, "train")
    if what == "rate":
        rates(train, steps)
        return
    run = {"size": sizes, "order": orders, "distill": distillation}[what]
    run(train, digits(folder, "t10k"), int(argv[2]), steps)


if __name__ == "__main__":
    main(sys.argv[1:])
