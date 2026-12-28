"""Seeded sets of labeled points in the plane, the same in Python and in the browser."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ai.foundations.rng import Rng

Array = NDArray[np.float64]
Kind = Literal["overlapping", "separable", "xor", "rings"]


def sample(kind: Kind, n: int, seed: int) -> tuple[Array, Array]:
    """n points as rows and their labels 0 or 1 as a column. The two classes alternate."""
    rng = Rng(seed)
    x = np.zeros((n, 2))
    for i in range(n):
        a, b = rng.normal(), rng.normal()
        label = i % 2
        side = 2 * label - 1
        if kind == "xor":
            # The clusters (1, 1) and (-1, -1) have label 0, the other two label 1.
            sign = 1 if i % 4 < 2 else -1
            x[i] = sign + 0.3 * a, -side * sign + 0.3 * b
        elif kind == "rings":
            radius, angle = 1.7 + 0.2 * a, 2 * math.pi * rng.uniform()
            ring = radius * math.cos(angle), radius * math.sin(angle)
            x[i] = ring if label else (0.4 * a, 0.4 * b)
        else:
            noise = 1.0 if kind == "overlapping" else 0.35
            x[i] = side + noise * a, 0.6 * side + noise * b
    return x, (np.arange(n) % 2).astype(float)[:, None]
