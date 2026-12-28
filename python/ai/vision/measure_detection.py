"""Tables of the detection page, on scenes the training never saw (seeds 1, 2, ...).

    python -m ai.vision.measure_detection <weights.bin> ...

Several files are trainings of the same model with different seeds. The first one is used for the
tables that need a single model.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ai.core import Params, load_weights
from ai.vision.detection import Detection, curve, decode, focal, forward, iou, mean_ap, nms
from ai.vision.shapes import Scene, box, photograph

THRESHOLDS = tuple(0.5 + 0.05 * i for i in range(10))
SCORE, OVERLAP = 0.05, 0.6

Found = list[list[Detection]]


def objects(scene: Scene) -> list[Detection]:
    return [Detection(t.kind, 1, (*box(t),)) for t in scene.things]  # type: ignore[arg-type]


def candidates(params: Params, count: int) -> tuple[Found, Found]:
    """Boxes before non-maximum suppression, and the true objects."""
    found, truth = [], []
    for seed in range(1, count + 1):
        scene, image = photograph(seed)
        a = forward(params, image)
        found.append(decode(a["p"], a["d"], SCORE))
        truth.append(objects(scene))
    return found, truth


def suppress(found: Found, overlap: float) -> Found:
    return [nms(ds, overlap) for ds in found]


def ap_row(found: Found, truth: Found) -> list[float]:
    """AP averaged over the thresholds 0.5, 0.55, ..., 0.95, then AP at 0.5 and 0.75."""
    return [float(np.mean([mean_ap(found, truth, t) for t in THRESHOLDS])),
            mean_ap(found, truth, 0.5), mean_ap(found, truth, 0.75)]


def crowded(truth: Found, limit: float = 0.3) -> list[bool]:
    """Images in which two objects of one class overlap by more than the limit."""
    out = []
    for ts in truth:
        boxes, kinds = np.array([t.box for t in ts]), np.array([t.kind for t in ts])
        close = np.triu((iou(boxes, boxes) > limit) & (kinds[:, None] == kinds), 1)
        out.append(bool(close.any()))
    return out


def easy_share(params: Params, count: int, gamma: float) -> tuple[float, float]:
    """Share of the total loss that comes from negatives with p < 0.1, and their number per
    positive, for a trained detector. A location is positive if a box center is within 6 pixels."""
    easy = total = 0.0
    negatives = positives = 0
    for seed in range(1, count + 1):
        scene, image = photograph(seed)
        p = np.clip(forward(params, image)["p"], 1e-12, 1 - 1e-12)
        center = 4 * (np.arange(p.shape[1]) + 0.5)
        y = np.zeros(p.shape)
        for t in objects(scene):
            left, top, right, bottom = t.box
            near = np.maximum(abs(center - (left + right) / 2)[None],
                              abs(center - (top + bottom) / 2)[:, None]) <= 6
            y[t.kind][near] = 1
        loss = focal(np.log(p / (1 - p)), y, gamma)[0]
        simple = (y == 0) & (p < 0.1)
        easy, total = easy + loss[simple].sum(), total + loss.sum()
        negatives, positives = negatives + int(simple.sum()), positives + int(y.sum())
    return easy / total, negatives / positives


def show(values: Sequence[float] | np.ndarray) -> str:
    return " ".join(f"{100 * v:.1f}" for v in values)


def main(argv: list[str], count: int = 1000) -> None:
    rows = []
    for i, name in enumerate(argv):
        params, about = load_weights(Path(name))
        found, truth = candidates(params, count)
        rows.append(ap_row(suppress(found, OVERLAP), truth))
        print(f"{name} gamma {about.get('gamma')}: AP, AP50, AP75 {show(rows[-1])}", flush=True)
        if i:
            continue
        print(f"{sum(map(len, truth))} objects, {sum(map(len, found)) / count:.1f} boxes per image")
        for overlap in (0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            kept = suppress(found, overlap)
            print(f"nms {overlap}: {sum(map(len, kept)) / count:.2f} boxes, "
                  f"AP {show(ap_row(kept, truth))}")
        hard = [i for i, c in enumerate(crowded(truth)) if c]
        for overlap in (0.3, 0.6):
            kept = suppress(found, overlap)
            if hard:
                row = ap_row([kept[i] for i in hard], [truth[i] for i in hard])
                print(f"{len(hard)} crowded images, nms {overlap}: AP {show(row)}")
        kept = suppress(found, OVERLAP)
        for kind in range(4):
            recall, precision = curve(kept, truth, kind, 0.5)
            print(f"class {kind}: final recall {recall[-1]:.3f} precision {precision[-1]:.3f}")
        for gamma in (0, 2):
            share, ratio = easy_share(params, min(count, 200), gamma)
            print(f"gamma {gamma}: easy negatives {100 * share:.1f}% of the loss, {ratio:.0f} each")
    if len(rows) > 1:
        print("mean", show(np.mean(rows, 0)), "deviation", show(np.std(rows, 0, ddof=1)))


if __name__ == "__main__":
    main(sys.argv[1:])
