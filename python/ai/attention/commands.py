"""Robot commands and the action sequences they stand for.

    walk twice then left      ->  F F L
    walk twice after left     ->  L F F      "after" puts its clause in front of everything so far
"""

from __future__ import annotations

import numpy as np

ACTIONS = {"walk": "F", "back": "B", "left": "L", "right": "R"}
COUNTS = {"twice": 2, "thrice": 3}
WORDS = [*ACTIONS, *COUNTS, "then", "after", "."]  # "." ends the command
SYMBOLS = [*ACTIONS.values(), "."]  # "." ends the actions and also starts the decoder


def execute(command: list[str]) -> list[str]:
    """The correct answer, computed by rule."""
    out: list[str] = []
    clause: list[str] = []
    in_front = False
    for word in [*command, "then"]:
        if word in ACTIONS:
            clause = [ACTIONS[word]]
        elif word in COUNTS:
            clause = clause * COUNTS[word]
        else:
            out = clause + out if in_front else out + clause
            in_front = word == "after"
    return out


def sample(rng: np.random.Generator, clauses: int) -> list[str]:
    out: list[str] = []
    for i in range(clauses):
        if i:
            out.append(str(rng.choice(["then", "after"])))
        out.append(str(rng.choice(list(ACTIONS))))
        count = int(rng.integers(3))
        if count:
            out.append(list(COUNTS)[count - 1])
    return out
