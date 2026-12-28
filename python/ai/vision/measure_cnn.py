"""Accuracy on the training and test images, and on test images moved by a few pixels.

    python -m ai.vision.measure_cnn <folder with the MNIST .gz files> <weights.bin>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ai.core import Params, load_weights
from ai.vision.cnn import Array
from ai.vision.cnn_train import Labels, accuracy, load

SHIFTS = (0, 1, 2, 3, 4, 5, 6)


def translate(x: Array, dy: int, dx: int) -> Array:
    """Move the images without wrapping around: pixels that enter the frame are zero."""
    pad = max(abs(dy), abs(dx))
    h, w = x.shape[2:]
    padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    return padded[:, :, pad - dy : pad - dy + h, pad - dx : pad - dx + w]


def shifted_accuracy(params: Params, x: Array, y: Labels, shift: int) -> float:
    """Mean over a translation by `shift` pixels up, down, left and right."""
    moves = ((-shift, 0), (shift, 0), (0, -shift), (0, shift))
    return float(np.mean([accuracy(params, translate(x, *m), y) for m in moves]))


def main(argv: list[str]) -> None:
    params, _ = load_weights(Path(argv[1]))
    print(f"train {accuracy(params, *load(Path(argv[0]), 'train')):.4f}")
    test = load(Path(argv[0]), "t10k")
    print("shift", *SHIFTS)
    print("test", *(f"{shifted_accuracy(params, *test, s):.4f}" for s in SHIFTS))


if __name__ == "__main__":
    main(sys.argv[1:])
