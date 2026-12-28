"""Reference results of the pages on architectures, detection and segmentation.

    python -m ai.vision.export_golden

document/scripts/check-parity.mjs compares them with the browser. No data set is needed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import numpy as np

from ai.core import load_weights
from ai.vision import architectures, detection, segmentation, shapes

DOCS = Path(__file__).resolve().parents[3] / "document"
TARGET = DOCS / "scripts/golden_vision.json"
SEEDS = range(1, 9)
SCORE, OVERLAP = 0.05, 0.6


def architectures_golden() -> dict[str, object]:
    chosen = architectures.networks()
    for style in get_args(architectures.Style):
        chosen += [architectures.stack(style, 1, 3, 1, False),
                   architectures.stack(style, 4, 5, 2, True)]
    out = []
    for net in chosen:
        rows = [[r.maps, r.size, r.parameters, r.multiplications, r.field, r.step, r.variance]
                for r in architectures.report(net)]
        upto = len(net.blocks) // 2
        spread = architectures.influence(net, upto)
        out.append({"name": net.name, "rows": np.ravel(rows).tolist(), "upto": upto,
                    "influence": spread[len(spread) // 2].tolist()})
    return {"networks": out}


def detection_golden() -> dict[str, object]:
    params, _ = load_weights(DOCS / "src/weights/shapes_detector.bin")
    found, truth, scenes = [], [], []
    for seed in SEEDS:
        scene, image = shapes.photograph(seed)
        scenes += [[t.kind, t.color, t.light, t.x, t.y, t.r, *shapes.box(t)] for t in scene.things]
        truth.append([detection.Detection(t.kind, 1, (*shapes.box(t),))  # type: ignore[arg-type]
                      for t in scene.things])
        found.append(detection.detect(params, image, SCORE, OVERLAP))
    raw = detection.forward(params, shapes.photograph(1)[1])
    x = np.array([-3.0, -0.5, 0, 2, 40])
    cost = np.array(shapes.Rng(5).normals(35)).reshape(5, 7)
    return {
        "scenes": np.concatenate(scenes).tolist(),
        "pixels": shapes.photograph(1)[1][:, ::7, ::5].ravel().tolist(),
        "probabilities": raw["p"].ravel().tolist(), "distances": raw["d"].ravel().tolist(),
        "boxes": [v for ds in found for d in ds for v in (d.kind, d.score, *d.box)],
        "matches": [i for ds, ts in zip(found, truth, strict=True) for i in
                    (detection.match(ds, ts) if len(ds) >= len(ts) else [])],
        "ap": [detection.mean_ap(found, truth, t) for t in (0.5, 0.75, 0.9)],
        "focal": np.ravel([np.stack(detection.focal(x, np.full(5, y), g, 0.25))
                           for y in (0, 1) for g in (0, 0.5, 2)]).tolist(),
        "cost": cost.ravel().tolist(), "assignment": detection.hungarian(cost),
    }


def segmentation_golden() -> dict[str, object]:
    out: dict[str, object] = {}
    scene, image = shapes.photograph(1)
    truth = shapes.classes(scene)
    out["classes"] = truth.ravel().tolist()
    for name in ("skip", "plain"):
        params, _ = load_weights(DOCS / f"src/weights/shapes_unet_{name}.bin")
        scores = segmentation.forward(params, image)["out"]
        counts = segmentation.confusion(truth, scores.argmax(0), 1 + len(shapes.SHAPES))
        out[name] = [*scores[:, ::5, ::3].ravel().tolist(), *counts.ravel().tolist()]
    params, _ = load_weights(DOCS / "src/weights/shapes_unet_prompt.bin")
    thing = scene.things[0]
    out["prompt"] = segmentation.forward(params, segmentation.prompted(image, thing.y, thing.x))[
        "out"][0, ::2, ::2].ravel().tolist()
    return out


def golden() -> dict[str, object]:
    return {"architectures": architectures_golden(), "detection": detection_golden(),
            "segmentation": segmentation_golden()}


if __name__ == "__main__":
    TARGET.write_text(json.dumps(golden()) + "\n")
