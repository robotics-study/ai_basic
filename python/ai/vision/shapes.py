"""Images of up to five shapes on a table, seen from above, with their boxes and masks.

A scene comes from the generator of ai/foundations/rng.py, and rendering compares half-integers
exactly, so the browser draws the same pixels from the same seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ai.foundations.rng import Rng
from ai.multimodal.scenes import COLORS, SHAPES, inside

Array = NDArray[np.float64]
Labels = NDArray[np.int64]

SIZE = 64
MOST = 5
NOISE = 0.08
Y, X = np.mgrid[0:SIZE, 0:SIZE].astype(float)
PAINT = tuple(COLORS)


@dataclass(frozen=True)
class Thing:
    kind: int           # index into SHAPES
    color: int
    light: float        # factor on the color
    x: int              # center in pixels
    y: int
    r: float            # half of the size, an integer plus 1/2


@dataclass(frozen=True)
class Scene:
    things: tuple[Thing, ...]       # later ones cover earlier ones
    table: float                    # gray level of the background


def integer(rng: Rng, low: int, high: int) -> int:
    """Uniform on low, ..., high."""
    return low + int(rng.uniform() * (high - low + 1))


def mask(thing: Thing) -> NDArray[np.bool_]:
    return inside(SHAPES[thing.kind], X - thing.x, Y - thing.y, thing.r)


def box(thing: Thing) -> list[float]:
    """Left, top, right, bottom of the whole shape, including parts that are covered."""
    m = mask(thing)
    rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return [float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1)]


def owners(scene: Scene) -> Labels:
    """Index of the visible thing at every pixel, -1 on the table."""
    out = np.full((SIZE, SIZE), -1)
    for i, thing in enumerate(scene.things):
        out[mask(thing)] = i
    return out


def random_scene(rng: Rng) -> Scene:
    """Things are added one after another as long as at least half of each stays visible."""
    count, table = integer(rng, 1, MOST), 0.1 + 0.2 * rng.uniform()
    things: tuple[Thing, ...] = ()
    for _ in range(4 * MOST):
        if len(things) == count:
            break
        n = integer(rng, 5, 13)
        thing = Thing(integer(rng, 0, 3), integer(rng, 0, 3), 0.6 + 0.4 * rng.uniform(),
                      integer(rng, n + 1, SIZE - 2 - n), integer(rng, n + 1, SIZE - 2 - n), n + 0.5)
        seen = owners(Scene((*things, thing), table))
        if all(2 * np.sum(seen == i) >= np.sum(mask(t)) for i, t in enumerate((*things, thing))):
            things = (*things, thing)
    return Scene(things, table)


def render(scene: Scene) -> Array:
    """The image without noise, shaped (3, SIZE, SIZE)."""
    image = np.full((3, SIZE, SIZE), scene.table)
    for thing in scene.things:
        color = thing.light * np.array(COLORS[PAINT[thing.color]])
        image[:, mask(thing)] = color[:, None]
    return image


def photograph(seed: int) -> tuple[Scene, Array]:
    """Scene number `seed` and its image with noise."""
    rng = Rng(seed)
    scene = random_scene(rng)
    noise = rng.normals(3 * SIZE * SIZE).reshape(3, SIZE, SIZE)
    return scene, render(scene) + NOISE * noise


def classes(scene: Scene) -> Labels:
    """Class of every pixel: 0 for the table, 1 + index into SHAPES for a shape."""
    kinds = np.array([0, *(1 + t.kind for t in scene.things)])
    return kinds[owners(scene) + 1]
