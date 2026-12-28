"""Numbers in the tables of the pages on linear models, multilayer perceptrons and backpropagation.

    python -m ai.foundations.measure_linear_mlp_autodiff
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from ai.foundations import approximation, linear, mlp
from ai.foundations import autodiff as ad
from ai.foundations.points import Kind, sample

KINDS: tuple[Kind, ...] = ("overlapping", "separable", "xor")


def logistic_runs(steps: int = 1000, points: int = 60) -> list[dict[str, float]]:
    """Gradient descent from w = 0 with rate 1 / smoothness, with and without weight decay."""
    rows = []
    for kind in KINDS:
        x, y = sample(kind, points, 1)
        for decay in (0.0, 0.1):
            bound = linear.smoothness(x, decay)
            path = linear.descend(x, y, np.zeros((2, 1)), 1 / bound, steps, decay)
            w = path[-1, :2, None]
            rows.append({"bound": bound, "loss": linear.logistic_objective(w, x, y)[0],
                         "norm": float(np.linalg.norm(w)),
                         "accuracy": linear.accuracy(w, x, y)})
    return rows


def interpolation_errors(units: tuple[int, ...] = (2, 4, 8, 16, 32)) -> list[tuple[float, float]]:
    """Largest error for sin(2 pi x) on [0, 1], and the bound max|f''| / (8 n^2)."""
    x = np.linspace(0, 1, 20001)

    def f(v: approximation.Array) -> approximation.Array:
        return np.sin(2 * np.pi * v)

    return [(float(np.abs(approximation.interpolate(f, n)(x) - f(x)).max()),
             (2 * np.pi) ** 2 / (8 * n * n)) for n in units]


def xor_successes(widths: tuple[int, ...] = (2, 3, 4, 8), seeds: int = 100, steps: int = 1000
                  ) -> list[int]:
    """Runs out of `seeds` that classify all points of the XOR set."""
    return [sum(approximation.train(mlp.Spec((2, n, 1)), "xor", s, 1.0, steps).accuracy == 1
                for s in range(seeds)) for n in widths]


def xor_end_values(seeds: int = 100, steps: int = 1000) -> dict[tuple[float, int], int]:
    """For two hidden units: how many runs end at a loss (two decimals) with that many errors."""
    ends: Counter[tuple[float, int]] = Counter()
    for seed in range(seeds):
        run = approximation.train(mlp.Spec((2, 2, 1)), "xor", seed, 1.0, steps)
        ends[round(run.losses[-1], 2), round(120 * (1 - run.accuracy))] += 1
    return dict(ends)


def difference_errors(exponents: range = range(1, 13)) -> list[tuple[float, float]]:
    """Relative error of forward and central differences of tanh at 0.5 for h = 10^-k."""
    x, exact = 0.5, 1 - np.tanh(0.5) ** 2
    out = []
    for k in exponents:
        h = 10.0**-k
        one = (np.tanh(x + h) - np.tanh(x)) / h
        two = (np.tanh(x + h) - np.tanh(x - h)) / (2 * h)
        out.append((abs(one / exact - 1), abs(two / exact - 1)))
    return out


def checkpoint_costs(length: int = 64, segments: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
                     ) -> list[ad.ChainCost]:
    return [ad.chain_gradient([ad.tanh] * length, np.ones((1, 1)), k)[1] for k in segments]


def main() -> None:
    for row in logistic_runs():
        print("logistic", {k: round(v, 4) for k, v in row.items()})
    print("interpolation", [(f"{a:.3g}", f"{b:.3g}") for a, b in interpolation_errors()])
    print("xor successes", xor_successes())
    print("xor end values", sorted(xor_end_values().items()))
    print("differences", [(f"{a:.1e}", f"{b:.1e}") for a, b in difference_errors()])
    print("checkpoints", [(c.stored, c.evaluations) for c in checkpoint_costs()])


if __name__ == "__main__":
    main()
