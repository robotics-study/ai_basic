"""Measure CLIP and the vision-language model on scenes that were not used in training.

    python -m ai.multimodal.measure_vlm <clip.bin> <vlm.bin> [scenes]
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ai.core import Params, load_weights
from ai.multimodal import clip, vlm
from ai.multimodal.scenes import Scene, caption, questions, random_scene, render


def swaps(scene: Scene) -> dict[str, Scene]:
    """Scenes that use the same words as a two-object scene but bind them differently."""
    (a, ca, sa), (b, cb, sb) = scene
    return {"colors swapped": ((a, cb, sa), (b, ca, sb)),
            "shapes swapped": ((a, ca, sb), (b, cb, sa)),
            "cells swapped": ((a, cb, sb), (b, ca, sa))}


def two_objects(rng: np.random.Generator) -> Scene:
    while True:
        scene = random_scene(rng, 2)
        if len(scene) == 2 and scene[0][1] != scene[1][1] and scene[0][2] != scene[1][2]:
            return scene


def measure_clip(p: Params, count: int, rng: np.random.Generator) -> dict[str, float]:
    """How often the true caption scores above a caption with the same words bound differently,
    and top-1 retrieval of the caption among 100 random scenes."""
    wins: dict[str, list[bool]] = defaultdict(list)
    for _ in range(count):
        scene = two_objects(rng)
        others = swaps(scene)
        written = [caption(scene)] + [caption(s) for s in others.values()]
        scores = clip.similarity(p, render(scene, rng), written)
        for i, name in enumerate(others, 1):
            wins[name].append(bool(scores[0] > scores[i]))
    pool = [random_scene(rng) for _ in range(100)]
    texts = np.array([clip.embed_text(p, caption(s)) for s in pool])
    best = [int(np.argmax(texts @ clip.embed_image(p, render(s, rng)))) for s in pool]
    found = [caption(pool[b]) == caption(s) for b, s in zip(best, pool, strict=True)]
    return {**{k: float(np.mean(v)) for k, v in wins.items()},
            "retrieval top-1 of 100": float(np.mean(found))}


def measure_vlm(vision: Params, p: Params, count: int, rng: np.random.Generator, most: int,
                least: int = 1) -> dict[str, float]:
    right: dict[str, list[bool]] = defaultdict(list)
    for _ in range(count):
        scene = random_scene(rng, most)
        while len(scene) < least:
            scene = random_scene(rng, most)
        image = render(scene, rng)
        for question, want in questions(scene):
            kind = " ".join(question[:3]) if question[0] != "describe" else "describe the image"
            right[kind].append(vlm.answer(vision, p, image, question) == want)
    return {k: float(np.mean(v)) for k, v in sorted(right.items())}


def main(argv: list[str]) -> None:
    count = int(argv[2]) if len(argv) > 2 else 300
    vision, _ = load_weights(Path(argv[0]))
    p, _ = load_weights(Path(argv[1]))
    rng = np.random.default_rng(100)
    print("CLIP, two objects, true caption above the swapped one")
    for k, v in measure_clip(vision, count, rng).items():
        print(f"  {k:28s} {v:.3f}")
    print("VLM, exact answers, scenes of one to three objects")
    for k, v in measure_vlm(vision, p, count, rng, 3).items():
        print(f"  {k:28s} {v:.3f}")
    print("VLM, exact answers, scenes of four objects (never seen in training)")
    for k, v in measure_vlm(vision, p, count // 3, rng, 4, 4).items():
        print(f"  {k:28s} {v:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
