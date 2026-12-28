"""A one-stage, anchor-free detector, and the algorithms every detector needs: IoU,
non-maximum suppression, one-to-one matching and average precision.

    image 3x64x64 -> 7 convolutions, stride 4 -> 16x16 locations -> 4 class scores, 4 distances
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ai.core import Params
from ai.vision.conv import conv2d

Array = NDArray[np.float64]

STRIDES = {"c1": 2, "c2": 1, "c3": 2, "c4": 1, "c5": 1, "c6": 1, "c7": 1}
STRIDE = 4
CLASSES = 4


@dataclass(frozen=True)
class Detection:
    kind: int
    score: float
    box: tuple[float, float, float, float]      # left, top, right, bottom


def iou(a: Array, b: Array) -> Array:
    """Intersection over union of every box in a (n, 4) with every box in b (m, 4)."""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.prod(np.maximum(high - low, 0), -1)
    area_a, area_b = (np.prod(c[:, 2:] - c[:, :2], -1) for c in (a, b))
    return shared / (area_a[:, None] + area_b[None] - shared)


def nms(found: Sequence[Detection], threshold: float) -> list[Detection]:
    """Keep a box unless a better one of the same class overlaps it by more than the threshold."""
    kept: list[Detection] = []
    for d in sorted(found, key=lambda d: -d.score):
        same = [k.box for k in kept if k.kind == d.kind]
        if not same or np.max(iou(np.array([d.box]), np.array(same))) <= threshold:
            kept.append(d)
    return kept


def sigmoid(x: Array) -> Array:
    return 1 / (1 + np.exp(-x))


def focal(x: Array, y: Array, gamma: float, alpha: float = 0.5) -> tuple[Array, Array]:
    """Focal loss of the scores x for labels y in {0, 1}, and its derivative by x."""
    sign = 2 * y - 1
    p = np.clip(sigmoid(sign * x), 1e-12, 1 - 1e-12)        # probability of the correct answer
    weight = np.where(y > 0, alpha, 1 - alpha)
    loss = -weight * (1 - p) ** gamma * np.log(p)
    return loss, sign * weight * (1 - p) ** gamma * (gamma * p * np.log(p) + p - 1)


def forward(params: Params, image: Array) -> dict[str, Array]:
    """Activations of every layer. "p" holds probabilities, "d" distances to the four sides."""
    x = image[None]
    out = {}
    for name, stride in STRIDES.items():
        x = np.maximum(conv2d(x, params[f"{name}.w"], params[f"{name}.b"], stride), 0)
        out[name] = x[0]
    head = conv2d(x, params["head.w"], params["head.b"])[0]
    out["p"] = sigmoid(head[:CLASSES])
    out["d"] = STRIDE * np.exp(np.minimum(head[CLASSES:], 4))
    return out


def decode(p: Array, d: Array, threshold: float) -> list[Detection]:
    """One box per location and class whose probability reaches the threshold."""
    out = []
    for kind, row, col in zip(*np.nonzero(p >= threshold), strict=True):
        x, y = STRIDE * (col + 0.5), STRIDE * (row + 0.5)
        left, top, right, bottom = d[:, row, col]
        out.append(Detection(int(kind), float(p[kind, row, col]), (
            float(x - left), float(y - top), float(x + right), float(y + bottom))))
    return out


def detect(params: Params, image: Array, score: float, overlap: float) -> list[Detection]:
    a = forward(params, image)
    return nms(decode(a["p"], a["d"], score), overlap)


def hungarian(cost: Array) -> list[int]:
    """Column of every row in the assignment of least total cost (rows <= columns), O(n^2 m).

    Rows enter one at a time along a shortest augmenting path. The potentials u, v keep every
    reduced cost c - u - v nonnegative, and 0 on assigned pairs, which proves optimality.
    """
    n, m = cost.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    row_of = np.zeros(m + 1, int)                   # 0 means free; rows and columns count from 1
    for i in range(1, n + 1):
        row_of[0], j = i, 0
        distance, previous = np.full(m + 1, np.inf), np.zeros(m + 1, int)
        done = np.zeros(m + 1, bool)
        while row_of[j]:
            done[j] = True
            reduced = cost[row_of[j] - 1] - u[row_of[j]] - v[1:]
            closer = ~done[1:] & (reduced < distance[1:])
            distance[1:][closer], previous[1:][closer] = reduced[closer], j
            nearest = np.where(done, np.inf, distance)
            nearest[0] = np.inf
            k = int(np.argmin(nearest))
            u[row_of[done]] += nearest[k]
            v[done] -= nearest[k]
            distance[~done] -= nearest[k]
            j = k
        while j:                                    # shift the assignments along the path
            row_of[j] = row_of[previous[j]]
            j = previous[j]
    columns = np.zeros(n, int)
    for j in range(1, m + 1):
        if row_of[j]:
            columns[row_of[j] - 1] = j - 1
    return columns.tolist()


def match(found: Sequence[Detection], truth: Sequence[Detection]) -> list[int]:
    """Prediction assigned to every true object: cost - probability - IoU."""
    overlap = iou(np.array([t.box for t in truth]), np.array([d.box for d in found]))
    score = np.array([[d.score if d.kind == t.kind else 0 for d in found] for t in truth])
    return hungarian(-score - overlap)


def curve(found: Sequence[Sequence[Detection]], truth: Sequence[Sequence[Detection]], kind: int,
          threshold: float) -> tuple[Array, Array]:
    """Recall and precision after each detection of one class, over all images, best first."""
    ranked = sorted(((d, i) for i, ds in enumerate(found) for d in ds if d.kind == kind),
                    key=lambda pair: -pair[0].score)
    objects = [[t.box for t in ts if t.kind == kind] for ts in truth]
    free = [np.ones(len(boxes), bool) for boxes in objects]
    hits = np.zeros(len(ranked))
    for n, (d, i) in enumerate(ranked):
        if free[i].any():
            overlap = np.where(free[i], iou(np.array([d.box]), np.array(objects[i]))[0], -1)
            best = int(np.argmax(overlap))
            if overlap[best] >= threshold:
                hits[n], free[i][best] = 1, False
    total = max(sum(map(len, objects)), 1)
    correct = np.cumsum(hits)
    return correct / total, correct / np.arange(1, len(hits) + 1)


def average_precision(recall: Array, precision: Array) -> float:
    """Area under the interpolated curve p(r) = largest precision at a recall of at least r."""
    best = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall, prepend=0) * best))


def mean_ap(found: Sequence[Sequence[Detection]], truth: Sequence[Sequence[Detection]],
            threshold: float) -> float:
    """Mean over the classes that occur."""
    present = sorted({t.kind for ts in truth for t in ts})
    return float(np.mean([average_precision(*curve(found, truth, k, threshold)) for k in present]))
