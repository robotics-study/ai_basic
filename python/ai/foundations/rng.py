"""A seeded generator that yields the same numbers in Python and in the browser."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

MASK = 0xFFFFFFFF


class Rng:
    """The 32-bit generator mulberry32, with normal samples by the Box-Muller transform."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK

    def uniform(self) -> float:
        """A number in [0, 1)."""
        self.state = (self.state + 0x6D2B79F5) & MASK
        t = self.state
        t = ((t ^ (t >> 15)) * (t | 1)) & MASK
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & MASK)) & MASK
        return ((t ^ (t >> 14)) & MASK) / 2**32

    def normal(self) -> float:
        # 1 - u lies in (0, 1], so the logarithm is finite.
        radius = math.sqrt(-2 * math.log(1 - self.uniform()))
        return radius * math.cos(2 * math.pi * self.uniform())

    def normals(self, n: int) -> NDArray[np.float64]:
        return np.array([self.normal() for _ in range(n)])

    def permutation(self, n: int) -> list[int]:
        """Fisher-Yates shuffle of 0, ..., n - 1."""
        order = list(range(n))
        for i in range(n - 1, 0, -1):
            j = int(self.uniform() * (i + 1))
            order[i], order[j] = order[j], order[i]
        return order
