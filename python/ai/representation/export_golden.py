"""Reference results of the pages on the Vision Transformer and self-supervised learning.

    python -m ai.representation.export_golden

document/scripts/check-parity.mjs compares them with the browser. No data set is needed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import numpy as np

from ai.core import load_weights
from ai.foundations.rng import Rng
from ai.representation import contrastive
from ai.representation.train_ssl import Method
from ai.vision import vit
from ai.vision.train_vit import HEADS, PATCH

DOCS = Path(__file__).resolve().parents[3] / "document"
TARGET = DOCS / "scripts/golden_representation.json"
SIZES = [2, 16, 256, 1024]


def digit(index: int) -> contrastive.Array:
    stored = json.loads((DOCS / "src/data/digits.json").read_text())
    return np.array(stored[index], float).reshape(28, 28) / 255


def vit_golden() -> dict[str, object]:
    params, _ = load_weights(DOCS / "src/weights/digits_vit.bin")
    image = digit(2)[None]
    order = Rng(1).permutation(len(params["position"]) - 1)
    moved = vit.assemble(vit.patches(image, PATCH)[order], image.shape, PATCH)
    scores, stream, weights = vit.forward(params, image, PATCH, HEADS)
    return {
        "scores": scores.tolist(), "stream": stream[-1][:, ::7].ravel().tolist(),
        "weights": weights[1][2, ::5].ravel().tolist(),
        "moved": vit.forward(params, moved, PATCH, HEADS)[0].tolist(),
        "both": vit.forward(vit.permute_positions(params, order), moved, PATCH, HEADS)[0].tolist(),
        "cost": [*vit.attention_cost(3136, 96), *vit.attention_cost(3136, 96, 7)],
    }


def contrastive_golden() -> dict[str, object]:
    raw = np.array(Rng(2).normals(48)).reshape(2, 8, 3)
    u, v = raw / np.linalg.norm(raw, axis=2, keepdims=True)
    loss, grad = contrastive.info_nce(u, v, 0.3)
    params, _ = load_weights(DOCS / "src/weights/digits_ssl.bin")
    embedded = []
    for i in range(len(get_args(Method))):
        own = {k.removeprefix(f"m{i}."): x for k, x in params.items() if k.startswith(f"m{i}.")}
        embedded += [x for part in contrastive.embed(own, digit(4)) for x in part.tolist()]
    return {
        "raw": raw.ravel().tolist(), "loss": [loss, *grad.ravel().tolist()],
        "terms": [contrastive.alignment(u, v), contrastive.uniformity(u),
                  *contrastive.many_negatives(u, v, 0.3)],
        "bounds": [b for i in (0, 4, 10) for b in contrastive.gaussian_bound(i, SIZES)],
        "flows": [x for mode in get_args(contrastive.Mode) for pair in
                  contrastive.predictor_flow(0.8, 0.4, 0.5, 0.08, mode, 400)[::50] for x in pair],
        "fixed": list(contrastive.fixed_points(0.5, 0.08) or ()),
        "embed": embedded,
    }


def golden() -> dict[str, object]:
    return {"vit": vit_golden(), "contrastive": contrastive_golden()}


if __name__ == "__main__":
    TARGET.write_text(json.dumps(golden()) + "\n")
