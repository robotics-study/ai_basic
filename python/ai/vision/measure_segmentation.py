"""Tables of the segmentation page, on scenes the training never saw (seeds 1, 2, ...).

    python -m ai.vision.measure_segmentation <weights.bin> ...
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ai.core import Params, load_weights
from ai.foundations.rng import Rng
from ai.vision.segmentation import class_iou, components, confusion, forward, prompted
from ai.vision.shapes import SHAPES, SIZE, Labels, classes, owners, photograph

CLASSES = 1 + len(SHAPES)


def near_edges(labels: Labels, reach: int = 2) -> np.ndarray:
    """Pixels with another class at most `reach` rows and columns away."""
    padded = np.pad(labels, reach, mode="edge")
    out = np.zeros(labels.shape, bool)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            moved = padded[reach + dy:reach + dy + SIZE, reach + dx:reach + dx + SIZE]
            out |= moved != labels
    return out


def semantic(params: Params, count: int) -> dict[str, np.ndarray]:
    """Pixel accuracy, IoU of every class, and the error rates near and away from the edges."""
    total = np.zeros((CLASSES, CLASSES), int)
    wrong, seen = np.zeros(2), np.zeros(2)
    for seed in range(1, count + 1):
        scene, image = photograph(seed)
        truth, predicted = classes(scene), forward(params, image)["out"].argmax(0)
        total += confusion(truth, predicted, CLASSES)
        edge = near_edges(truth)
        for i, part in enumerate((edge, ~edge)):
            wrong[i] += np.sum((truth != predicted) & part)
            seen[i] += np.sum(part)
    return {"accuracy": np.array([np.trace(total) / total.sum()]), "iou": class_iou(total),
            "errors": wrong / seen, "share": total.sum(1) / total.sum()}


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a & b) / max(np.sum(a | b), 1))


def touching(own: Labels, kinds: Labels) -> set[int]:
    """Things whose visible pixels share a side with another thing of the same class."""
    out: set[int] = set()
    for a, b in ((own[1:], own[:-1]), (own[:, 1:], own[:, :-1])):
        for i, j in np.unique(np.stack([a, b], -1).reshape(-1, 2), axis=0):
            if i != j and min(i, j) >= 0 and kinds[i] == kinds[j]:
                out |= {int(i), int(j)}
    return out


def instances(semantic_net: Params, prompt_net: Params, count: int) -> dict[str, list[float]]:
    """IoU of the mask of every thing, for a random visible pixel of it as the prompt.

    The first method takes the connected region of the predicted class at the pixel, the second
    asks the prompted network.
    """
    out: dict[str, list[float]] = {f"{m} {k}": [] for m in ("region", "prompt")
                                   for k in ("alone", "touching")}
    for seed in range(1, count + 1):
        scene, image = photograph(seed)
        own, rng = owners(scene), Rng(seed)
        labels = forward(semantic_net, image)["out"].argmax(0)
        joined = touching(own, np.array([t.kind for t in scene.things]))
        for i in range(len(scene.things)):
            truth = own == i
            pixels = np.argwhere(truth)
            row, col = (int(v) for v in pixels[int(rng.uniform() * len(pixels))])
            region = components(labels == labels[row, col])
            mask = forward(prompt_net, prompted(image, row, col))["out"][0] > 0
            kind = "touching" if i in joined else "alone"
            out[f"region {kind}"].append(mask_iou(region == region[row, col], truth))
            out[f"prompt {kind}"].append(mask_iou(mask, truth))
    return out


def main(argv: list[str], count: int = 1000) -> None:
    nets = [load_weights(Path(name)) for name in argv]
    for name, (params, about) in zip(argv, nets, strict=True):
        if about["variant"] == "prompt":
            continue
        m = semantic(params, count)
        print(f"{name}: accuracy {100 * m['accuracy'][0]:.2f} mIoU {100 * m['iou'].mean():.2f} "
              f"IoU {np.round(100 * m['iou'], 1)} errors near edges {100 * m['errors'][0]:.2f}, "
              f"elsewhere {100 * m['errors'][1]:.2f}, pixels {np.round(100 * m['share'], 2)}",
              flush=True)
    first = {str(about["variant"]): params for params, about in reversed(nets)}
    if {"skip", "prompt"} <= first.keys():
        for key, values in instances(first["skip"], first["prompt"], count).items():
            print(f"{key}: {len(values)} things, mean IoU {100 * np.mean(values or [0]):.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])
