"""Train the second rectified flow for every mixture. No data set is needed.

    python -m ai.generative.train_flow <output.bin> [steps]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import get_args

from ai.core import Params, save_weights
from ai.generative.flow import reflow
from ai.generative.planar import Kind

PAIRS = 8192


def train_all(pairs: int, steps: int) -> Params:
    kinds: tuple[Kind, ...] = get_args(Kind)
    return {f"{kind}.{k}": v for kind in kinds for k, v in reflow(kind, pairs, steps, 1).items()}


def main(argv: list[str], pairs: int = PAIRS) -> None:
    steps = int(argv[1]) if len(argv) > 1 else 8000
    params = train_all(pairs, steps)
    # Straight paths need accurate velocities, and float32 costs only 55 kB here.
    save_weights(Path(argv[0]), params, steps=steps, pairs=pairs)


if __name__ == "__main__":
    main(sys.argv[1:])
