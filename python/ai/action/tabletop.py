"""A top-down tabletop: shapes in a 2x2 grid of cells and a gripper that moves in the image plane.

Positions are integers p, drawn centered at p - 0.5, so the center of a cell is 8 or 24. An action
moves the gripper by at most 3 pixels along each axis and sets the gripper open or closed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from ai.multimodal.scenes import CELLS, COLORS, SIZE, inside, random_scene

REACH = 3
STEPS = range(-REACH, REACH + 1)
ACTIONS = [*(f"x{d:+d}" for d in STEPS), *(f"y{d:+d}" for d in STEPS), "open", "close"]
LIMIT = 40
RADIUS = 5.5
GRID = np.mgrid[0:SIZE, 0:SIZE].astype(float)


@dataclass(frozen=True)
class Thing:
    x: int
    y: int
    color: str
    shape: str


@dataclass(frozen=True)
class World:
    things: tuple[Thing, ...]
    x: int
    y: int
    closed: bool = False
    held: int | None = None


@dataclass(frozen=True)
class Goal:
    thing: int
    cell: int
    words: list[str] = field(compare=False)


def centre(cell: int) -> tuple[int, int]:
    return 8 + 16 * (cell % 2), 8 + 16 * (cell // 2)


def reset(rng: np.random.Generator) -> tuple[World, Goal]:
    """A scene of one to three objects, a gripper somewhere, and an instruction to move one object
    to an empty cell."""
    scene = random_scene(rng)
    things = []
    for cell, color, shape in scene:
        x, y = centre(cell)
        dx, dy = (int(d) for d in rng.integers(-2, 3, 2))
        things.append(Thing(x + dx, y + dy, color, shape))
    world = World(tuple(things), int(rng.integers(4, 29)), int(rng.integers(4, 29)))
    pick = int(rng.integers(len(scene)))
    empty = [c for c in range(4) if c not in {cell for cell, _, _ in scene}]
    cell = int(rng.choice(empty))
    thing = things[pick]
    words = f"put the {thing.color} {thing.shape} at the {CELLS[cell]}".split()
    return world, Goal(pick, cell, words)


def reset_where(rng: np.random.Generator, keep: Callable[[Goal], bool]) -> tuple[World, Goal]:
    """Draw episodes until the instruction is one that keep accepts."""
    while True:
        world, goal = reset(rng)
        if keep(goal):
            return world, goal


def shape_mask(thing: Thing, x: int, y: int) -> NDArray[np.bool_]:
    rows, cols = GRID
    return inside(thing.shape, cols - (x - 0.5), rows - (y - 0.5), RADIUS)


def render(world: World, rng: np.random.Generator | None = None) -> NDArray[np.float64]:
    image = np.zeros((3, SIZE, SIZE))
    order = [i for i in range(len(world.things)) if i != world.held]
    if world.held is not None:
        order.append(world.held)  # the held object is lifted above the others
    for i in order:
        thing = world.things[i]
        x, y = (world.x, world.y) if i == world.held else (thing.x, thing.y)
        image[:, shape_mask(thing, x, y)] = np.array(COLORS[thing.color])[:, None]
    rows, cols = GRID
    big = np.maximum(abs(cols - (world.x - 0.5)), abs(rows - (world.y - 0.5)))
    image[:, (big <= 1.5) if world.closed else (big == 3.5)] = 1.0
    if rng is not None:
        image = np.clip(image + rng.normal(0, 0.05, image.shape), 0, 1)
    return image


def step(world: World, dx: int, dy: int, close: bool) -> World:
    x = min(max(world.x + dx, 0), SIZE)
    y = min(max(world.y + dy, 0), SIZE)
    things, held = world.things, world.held
    if close and not world.closed and held is None:
        near = [i for i, t in enumerate(things) if max(abs(t.x - x), abs(t.y - y)) <= 1]
        held = near[0] if near else None
    if not close and held is not None:
        things = tuple(replace(t, x=x, y=y) if i == held else t for i, t in enumerate(things))
        held = None
    return World(things, x, y, close, held)


def expert(world: World, goal: Goal) -> tuple[int, int, bool]:
    """Go to the object, close, carry it to the center of the cell, open."""
    holding = world.held == goal.thing
    thing = world.things[goal.thing]
    tx, ty = centre(goal.cell) if holding else (thing.x, thing.y)
    dx, dy = tx - world.x, ty - world.y
    if dx == dy == 0:
        return 0, 0, not holding
    clip = lambda d: min(max(d, -REACH), REACH)  # noqa: E731
    return clip(dx), clip(dy), holding


def done(world: World, goal: Goal) -> bool:
    thing = world.things[goal.thing]
    cx, cy = centre(goal.cell)
    return world.held is None and max(abs(thing.x - cx), abs(thing.y - cy)) <= 3


def tokens(dx: int, dy: int, close: bool) -> list[str]:
    return [f"x{dx:+d}", f"y{dy:+d}", "close" if close else "open"]
