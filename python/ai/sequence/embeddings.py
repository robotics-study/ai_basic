"""Word vectors: skip-gram with negative sampling and GloVe, both fitted to co-occurrence counts.

The sampled objective of word2vec depends on the corpus only through the expected number of
(word, context) pairs. The functions here use these counts and the expectation over the
negative samples, so the optimization contains no sampling noise.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from ai.core import Params
from ai.foundations.optimization import Optimizer, State, schedule, step

Array = NDArray[np.float64]


def cooccurrence(tokens: list[int], size: int, window: int) -> Array:
    """Expected number of pairs (word, context) if each word draws its window size from 1..window.

    Two words at distance d are paired with probability (window + 1 - d) / window.
    """
    at = np.asarray(tokens)
    pairs = np.zeros(size * size)
    for d in range(1, window + 1):
        found = np.bincount(at[:-d] * size + at[d:], minlength=size * size)
        pairs += (window + 1 - d) / window * found
    one_side = pairs.reshape(size, size)
    return one_side + one_side.T


def noise(pairs: Array, power: float) -> Array:
    """Distribution of the negative samples: context frequencies raised to a power."""
    p = pairs.sum(0) ** power
    return p / p.sum()


def shifted_pmi(pairs: Array, q: Array, k: float) -> Array:
    """Scores at which the objective is smallest: log(p(c | w) / q(c)) - log k."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(pairs / pairs.sum(1, keepdims=True) / (k * q))


def negative_sampling(words: Array, contexts: Array, pairs: Array, q: Array,
                      k: float) -> tuple[float, Array, Array]:
    """Mean loss per pair and its derivatives with respect to both tables."""
    negatives = k * pairs.sum(1, keepdims=True) * q
    scores = words @ contexts.T
    n = pairs.sum()
    loss = (pairs * np.logaddexp(0, -scores) + negatives * np.logaddexp(0, scores)).sum() / n
    slope = ((pairs + negatives) / (1 + np.exp(-scores)) - pairs) / n
    return float(loss), slope @ contexts, slope.T @ words


def glove(words: Array, contexts: Array, pairs: Array, peak: float = 100,
          power: float = 0.75) -> tuple[float, Array, Array]:
    """Weighted squared error of log counts. The last two columns hold the two biases.

    A row of `words` is (w, b, 1) and a row of `contexts` is (c, 1, b), so that the inner
    product is w c + b + b.
    """
    weight = np.minimum(pairs / peak, 1) ** power
    gap = words @ contexts.T - np.log(np.where(pairs > 0, pairs, 1))
    n = np.count_nonzero(pairs)
    slope = 2 * weight * gap / n
    grads = slope @ contexts, slope.T @ words
    grads[0][:, -1] = 0
    grads[1][:, -2] = 0
    return float((weight * gap**2).sum() / n), *grads


def fit(objective: Callable[[Array, Array], tuple[float, Array, Array]], start: Params,
        steps: int, lr: float) -> tuple[Params, list[float]]:
    """Adam with a cosine schedule on the tables `words` and `contexts`."""
    opt, state, losses = Optimizer("adam", lr), State(), []
    params = start
    for t in range(steps):
        loss, dw, dc = objective(params["words"], params["contexts"])
        losses.append(loss)
        params = step(opt, params, {"words": dw, "contexts": dc}, state,
                      schedule("cosine", t, steps))
    return params, losses


def unit(vectors: Array) -> Array:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def nearest(vectors: Array, query: Array, count: int, skip: tuple[int, ...] = ()
            ) -> list[tuple[int, float]]:
    """Rows with the largest cosine similarity to the query."""
    similarity = unit(vectors) @ unit(query)
    order = np.argsort(-similarity, kind="stable")
    return [(int(i), float(similarity[i])) for i in order if i not in skip][:count]


def analogy(vectors: Array, a: int, b: int, c: int) -> Array:
    """The vector b - a + c, computed from unit vectors, for "a is to b as c is to ?"."""
    x = unit(vectors[[a, b, c]])
    return x[1] - x[0] + x[2]


def principal_axes(vectors: Array, count: int) -> Array:
    """Orthonormal directions of largest variance, one per row."""
    centered = vectors - vectors.mean(0)
    axes = np.linalg.eigh(centered.T @ centered)[1][:, ::-1][:, :count].T
    # An eigenvector is defined up to its sign, so make the largest component positive.
    largest = axes[np.arange(count), np.abs(axes).argmax(1)]
    return axes * np.sign(largest)[:, None]
