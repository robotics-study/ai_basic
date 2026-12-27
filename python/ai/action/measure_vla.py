"""Closed-loop success of vision-language-action models on new episodes.

    python -m ai.action.measure_vla <model.bin> [<model.bin> ...] [--episodes N]

Each model is measured on instructions that name its held-out shape and on all others.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ai.core import Params, load_weights

from . import tabletop
from .vla import act


def run(p: Params, episodes: int, keep: Callable[[tabletop.Goal], bool] = lambda g: True,
        seed: int = 200) -> tuple[float, float]:
    """Fraction of episodes in which the object ends in the named cell within the step limit,
    and the mean number of steps of the successful ones."""
    rng = np.random.default_rng(seed)
    lengths = []
    for _ in range(episodes):
        world, goal = tabletop.reset_where(rng, keep)
        for n in range(1, tabletop.LIMIT + 1):
            world = tabletop.step(world, *act(p, tabletop.render(world, rng), goal.words))
            if tabletop.done(world, goal):
                lengths.append(n)
                break
    return len(lengths) / episodes, float(np.mean(lengths)) if lengths else float("nan")


def groups(shape: str) -> dict[str, Callable[[tabletop.Goal], bool]]:
    """Instructions that name the held-out shape and all others, or every instruction."""
    if not shape:
        return {"all": lambda g: True}
    return {f"without_{shape}": lambda g: shape not in g.words,
            f"with_{shape}": lambda g: shape in g.words}


def main(argv: list[str]) -> None:
    episodes = 200
    if "--episodes" in argv:
        at = argv.index("--episodes")
        episodes = int(argv[at + 1])
        argv = argv[:at] + argv[at + 2:]
    print("model pretrained co_train episodes instructions success steps")
    for path in argv:
        p, about = load_weights(Path(path))
        for name, keep in groups(str(about["held_out"])).items():
            success, steps = run(p, episodes, keep)
            print(f"{Path(path).stem} {about['pretrained']} {about.get('co_train', False)}"
                  f" {about['episodes']} {name}"
                  f" {success:.3f} {steps:.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])
