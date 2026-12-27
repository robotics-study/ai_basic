"""Write reference results that document/scripts/check-parity.mjs compares with the browser.

    python -m ai.export_golden <folder with the MNIST .gz files>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ai.core import load_weights
from ai.sequence import lstm, rnn
from ai.vision import cnn
from ai.vision.cnn_train import load

DOCS = Path(__file__).resolve().parents[2] / "document"
TEXT = "once upon a time, there was a little girl"


def golden(mnist: Path) -> dict[str, object]:
    images, labels = load(mnist, "t10k")
    # The first test image of each digit doubles as a sample button on the CNN page.
    picks = [int(np.flatnonzero(labels == d)[0]) for d in range(10)]
    pixels = (images[picks, 0] * 255).round().astype(int).reshape(10, -1).tolist()
    (DOCS / "src/data/digits.json").write_text(json.dumps(pixels) + "\n")

    net, _ = load_weights(DOCS / "src/weights/digits_cnn.bin")
    a = cnn.forward(net, images[picks[3]][None])
    out: dict[str, object] = {
        "cnn": {"digit": 3, **{k: v.ravel().tolist() for k, v in a.items() if k != "input"}},
    }
    for kind, module in (("rnn", rnn), ("lstm", lstm)):
        params, about = load_weights(DOCS / f"src/weights/story_{kind}.bin")
        tokens = [str(about["alphabet"]).index(c) for c in TEXT]
        state: object = module.start(params)
        for token in tokens:
            scores, state = module.step(params, token, state)[:2]
        out[kind] = {
            "text": TEXT, "scores": scores.tolist(),
            "influence": module.influence(params, tokens, 1),
        }
    return out


if __name__ == "__main__":
    (DOCS / "src/data").mkdir(parents=True, exist_ok=True)
    (DOCS / "scripts/golden.json").write_text(json.dumps(golden(Path(sys.argv[1]))) + "\n")
