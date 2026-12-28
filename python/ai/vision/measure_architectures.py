"""Tables of the page on architectures: cost, compound scaling, and transfer from digits to shapes.

    python -m ai.vision.measure_architectures ../document/src/weights/digits_cnn.bin
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray

from ai.core import Params, load_weights
from ai.foundations.linear import softmax_objective
from ai.multimodal.scenes import SHAPES, inside
from ai.vision import cnn
from ai.vision.architectures import efficientnet, networks, report

Array = NDArray[np.float64]
Labels = NDArray[np.int64]
Method = Literal["pixels", "random features", "scratch", "frozen features", "fine-tuning"]
SIZE = 28


def shapes(per_class: int, rng: np.random.Generator) -> tuple[Array, Labels]:
    """Gray 28 x 28 images of the four shapes, rotated, moved and scaled at random, with noise."""
    labels = np.repeat(np.arange(len(SHAPES)), per_class)
    y, x = np.mgrid[0:SIZE, 0:SIZE] - (SIZE - 1) / 2
    images = []
    for label in labels:
        angle, r = rng.uniform(0, 2 * math.pi), rng.uniform(5, 10)
        dx, dy = x - rng.uniform(-3, 3), y - rng.uniform(-3, 3)
        u = math.cos(angle) * dx + math.sin(angle) * dy
        v = math.cos(angle) * dy - math.sin(angle) * dx
        images.append(rng.uniform(0.5, 1) * inside(SHAPES[label], u, v, r))
    noisy = np.stack(images)[:, None] + rng.normal(0, 0.1, (len(labels), 1, SIZE, SIZE))
    return noisy, labels


def adam(params: Params, grads: Params, state: dict[str, tuple[Array, Array]], t: int,
         lr: float) -> None:
    for name, g in grads.items():
        m, v = state.get(name, (np.zeros_like(g), np.zeros_like(g)))
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        state[name] = m, v
        params[name] = params[name] - lr * m / (1 - 0.9**t) / (
            np.sqrt(v / (1 - 0.999**t)) + 1e-8)


def linear_probe(x: Array, y: Labels, steps: int = 300) -> Array:
    """Softmax regression by gradient descent with the step 1 / (largest curvature)."""
    x = np.hstack([x, np.ones((len(x), 1))])
    w = np.zeros((len(SHAPES), x.shape[1]))
    rate = 2 * len(x) / np.linalg.norm(x, 2) ** 2
    for _ in range(steps):
        w -= rate * softmax_objective(w, x, y)[1]
    return w


def features(params: Params, x: Array) -> Array:
    return np.asarray(cnn.forward(params, x)["pool2"]).reshape(len(x), -1)


def transfer_accuracy(digits: Params, method: Method, per_class: int, seed: int,
                      steps: int = 100, test: int = 250) -> float:
    """Accuracy on new images after training on `per_class` labeled images of every shape."""
    rng = np.random.default_rng(seed)
    x, y = shapes(per_class, rng)
    new, truth = shapes(test, np.random.default_rng(1_000_000 + seed))
    start = digits if method in ("frozen features", "fine-tuning") else cnn.init_params(rng)
    if method in ("pixels", "random features", "frozen features"):
        a, b = ((v.reshape(len(v), -1) if method == "pixels" else features(start, v))
                for v in (x, new))
        scores = np.hstack([b, np.ones((len(b), 1))]) @ linear_probe(a, y).T
    else:
        params = {**start, "fc.w": np.zeros((784, len(SHAPES))), "fc.b": np.zeros(len(SHAPES))}
        state: dict[str, tuple[Array, Array]] = {}
        for t in range(1, steps + 1):
            pick = rng.choice(len(x), min(len(x), 32), replace=False)
            adam(params, cnn.loss_and_grads(params, x[pick], y[pick])[1], state, t, 1e-3)
        scores = np.asarray(cnn.forward(params, new)["scores"])
    return float((scores.argmax(1) == truth).mean())


def main(argv: list[str], counts: tuple[int, ...] = (1, 2, 5, 10, 20, 50), seeds: int = 10) -> None:
    for net in networks():
        rows = report(net)
        print(f"{net.name:16} parameters {sum(r.parameters for r in rows):>11,} multiplications "
              f"{sum(r.multiplications for r in rows) / 1e9:.3f}e9 field {rows[-2].field} "
              f"deviation {math.sqrt(rows[-2].variance):.1f}")
    base = sum(r.multiplications for r in report(efficientnet()))
    for depth, width, size in ((2, 1, 224), (1, 2, 224), (1, 1, 448),
                               (1, math.sqrt(2), 224), (1, 1, 317), (1.2, 1.1, 258)):
        rows = report(efficientnet(depth, width, size))
        print(f"depth x{depth} width x{width:.2f} size {size}: multiplications "
              f"x{sum(r.multiplications for r in rows) / base:.2f}")
    digits, _ = load_weights(Path(argv[0]))
    for method in get_args(Method):
        row = [[transfer_accuracy(digits, method, n, s) for s in range(seeds)] for n in counts]
        print(f"{method:16}", *(f"{100 * np.mean(r):.1f}±{100 * np.std(r, ddof=1):.1f}"
                                for r in row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
