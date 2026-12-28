"""Numbers on the page about flow matching.

    python -m ai.generative.measure_flow
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ai.core import load_weights
from ai.foundations.rng import Rng
from ai.generative import flow
from ai.generative.planar import MIXTURES, Kind, draw, energy_distance
from ai.generative.vae import part

Array = NDArray[np.float64]
WEIGHTS = Path(__file__).resolve().parents[3] / "document/src/weights"
STEPS = (1, 2, 4, 8, 16, 32, 64)


def fields(kind: Kind) -> dict[str, flow.Velocity]:
    params, _ = load_weights(WEIGHTS / "flow_rectified.bin")
    return {"diffusion": flow.curved(kind), "straight": flow.linear(kind),
            "rectified": flow.learned(part(params, f"{kind}."))}


def start(n: int) -> Array:
    return Rng(5).normals(2 * n).reshape(-1, 2)


def error(end: Array, reference: Array) -> float:
    """Root mean square distance."""
    return float(np.sqrt(((end - reference) ** 2).sum(1).mean()))


def independent(kind: Kind, n: int = 1000) -> tuple[float, float]:
    """Mean squared distance of independent pairs of noise and data, and the energy distance of
    two independent samples of the data, which is the level of the sampling error."""
    data = draw(kind, n, Rng(9))
    x = start(n)
    return float((x**2).sum(1).mean() + (data**2).sum(1).mean()
                 - 2 * x.mean(0) @ data.mean(0)), energy_distance(draw(kind, n, Rng(10)), data)


def by_steps(kind: Kind, n: int = 1000, fine: int = 4000) -> dict[str, list[tuple[float, float]]]:
    """Distance to the end of the exact trajectories and energy distance to fresh data."""
    x, data = start(n), draw(kind, n, Rng(9))
    reference = flow.integrate(flow.linear(kind), x, fine)[-1]
    out = {}
    for name, field in fields(kind).items():
        ends = [flow.integrate(field, x, steps)[-1] for steps in STEPS]
        out[name] = [(error(end, reference), energy_distance(end, data)) for end in ends]
    return out


def geometry(kind: Kind, n: int = 1000, steps: int = 500) -> dict[str, tuple[float, float]]:
    """Straightness, and mean squared distance between the two ends of the trajectories."""
    x = start(n)
    paths = {name: flow.integrate(field, x, steps) for name, field in fields(kind).items()}
    return {name: (flow.straightness(p), float(((p[-1] - x) ** 2).sum(1).mean()))
            for name, p in paths.items()}


def far_ends(kind: Kind, steps: int, n: int = 1000, fine: int = 4000, far: float = 0.5
             ) -> tuple[int, float]:
    """Number of end points of the rectified flow that are farther than `far` from the exact ones,
    and the root mean square distance of the others."""
    x = start(n)
    end = flow.integrate(fields(kind)["rectified"], x, steps)[-1]
    gap = np.sqrt(((end - flow.integrate(flow.linear(kind), x, fine)[-1]) ** 2).sum(1))
    return int((gap > far).sum()), float(np.sqrt((gap[gap <= far] ** 2).mean()))


def two_modes(x: float, steps: int) -> list[float]:
    """Euler steps of the velocity for the data -1 and 1 with equal probability."""
    path = [x]
    for n in range(steps):
        t = n / steps
        path.append(path[-1] + (np.tanh(t * path[-1] / (1 - t) ** 2) - path[-1]) / (1 - t) / steps)
    return path


def main(n: int = 1000, fine: int = 4000) -> None:
    for x in (0.3, -1.2):
        print("two modes", [round(float(v), 3) for v in two_modes(x, 4)])
    for kind in MIXTURES:
        cost, level = independent(kind, n)
        print(f"{kind}: cost of independent pairs {cost:.2f}, "
              f"energy distance of two data samples {level:.4f}")
        for name, (bend, cost) in geometry(kind, n).items():
            print(f"  {name}: straightness {bend:.4f}, transport cost {cost:.3f}")
        for steps in (1, 16):
            print(f"  rectified, {steps} steps: %d far ends, error of the others %.4f"
                  % far_ends(kind, steps, n, fine))
        for name, row in by_steps(kind, n, fine).items():
            print(f"  {name}:", ", ".join(f"{s}: {e:.3f} ({d:.4f})"
                                          for s, (e, d) in zip(STEPS, row, strict=True)))


if __name__ == "__main__":
    main()
