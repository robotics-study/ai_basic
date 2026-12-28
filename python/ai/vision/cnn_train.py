"""Train the digit network on MNIST and write the weights the site loads.

    python -m ai.vision.cnn_train <folder with the MNIST .gz files> <output.bin>
"""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ai.core import Params, save_weights
from ai.vision.cnn import Array, forward, init_params, loss_and_grads

Labels = NDArray[np.int64]


def read_idx(path: Path) -> NDArray[np.uint8]:
    raw = gzip.decompress(path.read_bytes())
    dims = [int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(raw[3])]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * len(dims)).reshape(dims)


def load(folder: Path, split: str) -> tuple[Array, Labels]:
    images = read_idx(folder / f"{split}-images-idx3-ubyte.gz")
    labels = read_idx(folder / f"{split}-labels-idx1-ubyte.gz")
    return images[:, None] / 255.0, labels.astype(np.int64)


def shift(x: Array, rng: np.random.Generator) -> Array:
    """Move the whole batch by up to two pixels. Drawn digits are never centered exactly."""
    dy, dx = rng.integers(-2, 3, 2)
    return np.roll(x, (int(dy), int(dx)), axis=(2, 3))


def accuracy(params: Params, x: Array, y: Labels) -> float:
    hits = [forward(params, x[i : i + 500])["scores"].argmax(1) == y[i : i + 500]
            for i in range(0, len(x), 500)]
    return float(np.concatenate(hits).mean())


def train(x: Array, y: Labels, epochs: int, rng: np.random.Generator,
          lr: float = 2e-3, batch: int = 64) -> Params:
    """Adam with a step size that falls linearly to zero."""
    params = init_params(rng)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(p) for k, p in params.items()}
    steps = epochs * (len(x) // batch)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for i in range(0, len(x) - batch + 1, batch):
            pick = order[i : i + batch]
            loss, grads = loss_and_grads(params, shift(x[pick], rng), y[pick])
            t += 1
            for k, g in grads.items():
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                scale = lr * (1 - t / steps) / (1 - 0.9**t)
                params[k] -= scale * m[k] / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
            if t % 500 == 0:
                print(f"step {t}/{steps} loss {loss:.3f}", flush=True)
    return params


def main(argv: list[str], epochs: int = 4) -> None:
    data, out = Path(argv[0]), Path(argv[1])
    trained = train(*load(data, "train"), epochs=epochs, rng=np.random.default_rng(0))
    score = accuracy(trained, *load(data, "t10k"))
    save_weights(out, trained, test_accuracy=round(score, 4))
    print(f"test accuracy {score:.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
