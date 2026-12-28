"""Fit the word vectors of the demo to the co-occurrence counts of a text.

    python -m ai.sequence.train_embeddings <text file> <output.bin> [steps]
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np

from ai.core import Params, save_weights
from ai.foundations.rng import Rng
from ai.sequence import embeddings
from ai.sequence.embeddings import Array
from ai.sequence.ngram import encode, vocabulary, words

SIZE = 2000
WIDTH = 64
WINDOW = 5
NEGATIVES = 5
POWER = 0.75


def read(path: Path, size: int = SIZE) -> tuple[list[int], list[int], list[str]]:
    """Training tokens, held-out tokens (the last tenth) and the vocabulary of the first part."""
    text = path.read_text()
    cut = len(text) * 9 // 10
    train = words(text[:cut])
    known = vocabulary(train, size)
    return encode(train, known), encode(words(text[cut:]), known), known


def start(size: int, width: int, seed: int) -> Params:
    """Small random word vectors and context vectors of zero, as in word2vec."""
    values = Rng(seed).normals(size * width).reshape(size, width)
    return {"words": 0.1 * values / np.sqrt(width), "contexts": np.zeros((size, width))}


def fit(pairs: Array, width: int, steps: int, seed: int = 0) -> tuple[Params, list[float]]:
    """Skip-gram with negative sampling."""
    objective = partial(embeddings.negative_sampling, pairs=pairs,
                        q=embeddings.noise(pairs, POWER), k=NEGATIVES)
    return embeddings.fit(objective, start(len(pairs), width, seed), steps, 0.02)


def main(argv: list[str], size: int = SIZE) -> None:
    train, _, known = read(Path(argv[0]), size)
    pairs = embeddings.cooccurrence(train, size, WINDOW)
    tables, losses = fit(pairs, WIDTH, int(argv[2]) if len(argv) > 2 else 1000)
    # Similarities compare directions only, so the vectors are stored with length 1.
    vectors = embeddings.unit(tables["words"])
    mean, axes = vectors.mean(0), embeddings.principal_axes(vectors, 3)
    centered = vectors - mean
    shown = ((centered @ axes.T) ** 2).sum() / (centered**2).sum()
    counts = np.bincount(train, minlength=size)
    save_weights(Path(argv[1]), {"words": vectors, "mean": mean, "axes": axes}, int8=("words",),
                 vocabulary=known, counts=counts.tolist(), window=WINDOW)
    print(f"{len(train)} words, loss {losses[0]:.4f} -> {losses[-1]:.4f} per pair, "
          f"{shown:.3f} of the variance along three axes")


if __name__ == "__main__":
    main(sys.argv[1:])
