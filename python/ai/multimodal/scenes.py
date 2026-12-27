"""Synthetic scenes: up to four coloured shapes on a 2x2 grid, with captions and questions.

A scene is a tuple of (cell, color, shape). Rendering uses only comparisons of exact half-integer
coordinates, so the browser draws the same pixels.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

SIZE = 32
CELL = 16
COLORS = {"red": (1.0, 0.15, 0.15), "green": (0.2, 0.85, 0.2), "blue": (0.25, 0.4, 1.0),
          "yellow": (1.0, 0.9, 0.1)}
SHAPES = ("circle", "square", "triangle", "cross")
CELLS = ("top left", "top right", "bottom left", "bottom right")
COUNTS = ("one", "two", "three", "four")

Object = tuple[int, str, str]
Scene = tuple[Object, ...]


Mask = NDArray[np.bool_]
Y, X = np.mgrid[0:16, 0:16].astype(float)


def inside(shape: str, dx: NDArray[np.float64], dy: NDArray[np.float64], r: float) -> Mask:
    big, small = np.maximum(abs(dx), abs(dy)), np.minimum(abs(dx), abs(dy))
    if shape == "circle":
        return dx * dx + dy * dy <= r * r
    if shape == "square":
        return big <= r - 1
    if shape == "triangle":
        return (-r <= dy) & (dy <= r - 1) & (2 * abs(dx) <= dy + r)
    return (big <= r) & (small <= 1.5)


def render(scene: Scene, rng: np.random.Generator | None = None) -> NDArray[np.float64]:
    """Return an image shaped (3, 32, 32). With rng the shapes move, resize and get noise."""
    image = np.zeros((3, SIZE, SIZE))
    for cell, color, shape in scene:
        top, left = CELL * (cell // 2), CELL * (cell % 2)
        cy = cx = CELL / 2 - 0.5
        r = 5.5
        if rng is not None:
            cy, cx = cy + rng.integers(-2, 3), cx + rng.integers(-2, 3)
            r += rng.integers(-1, 2)
        mask = inside(shape, X - cx, Y - cy, r)
        image[:, top:top + CELL, left:left + CELL][:, mask] = np.array(COLORS[color])[:, None]
    if rng is not None:
        image = np.clip(image + rng.normal(0, 0.05, image.shape), 0, 1)
    return image


def caption(scene: Scene) -> list[str]:
    parts = [f"a {color} {shape} at the {CELLS[cell]}" for cell, color, shape in sorted(scene)]
    return " and ".join(parts).split()


def random_scene(rng: np.random.Generator, most: int = 3) -> Scene:
    count = int(rng.integers(1, most + 1))
    cells = sorted(rng.choice(4, count, replace=False).tolist())
    return tuple((int(c), str(rng.choice(list(COLORS))), str(rng.choice(SHAPES))) for c in cells)


def questions(scene: Scene) -> list[tuple[list[str], list[str]]]:
    """Every question that has one answer for this scene, with that answer."""
    out = [("describe the image".split(), caption(scene)),
           ("how many objects are there".split(), [COUNTS[len(scene) - 1]])]
    by_cell = {cell: (color, shape) for cell, color, shape in scene}
    for cell, name in enumerate(CELLS):
        color, shape = by_cell.get(cell, ("", "nothing"))
        said = f"a {color} {shape}".split() if color else [shape]
        out.append((f"what is at the {name}".split(), said))
    for shape in SHAPES:
        found = [(cell, color) for cell, color, s in scene if s == shape]
        if len(found) == 1:
            out.append((f"what color is the {shape}".split(), [found[0][1]]))
    for cell, color, shape in scene:
        if sum(1 for _, c, s in scene if (c, s) == (color, shape)) == 1:
            out.append((f"where is the {color} {shape}".split(), CELLS[cell].split()))
    return out


SPECIAL = ("<pad>", "<end>", "?")
WORDS = sorted({w for q in ("describe the image", "how many objects are there", "what is at the",
                            "what color is the", "where is the", "a at and nothing")
                for w in q.split()} | set(COLORS) | set(SHAPES) | set(COUNTS)
               | {w for c in CELLS for w in c.split()})
VOCABULARY = [*SPECIAL, *WORDS]
INDEX = {w: i for i, w in enumerate(VOCABULARY)}


def ids(words: list[str]) -> list[int]:
    return [INDEX[w] for w in words]
