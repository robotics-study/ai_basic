"""Weight files shared by Python and the browser: a JSON header, then float32 values."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Params = dict[str, NDArray[np.float64]]


def softmax(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    exp = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)


def save_weights(path: Path, params: Params, **about: object) -> None:
    header = json.dumps({"tensors": {k: v.shape for k, v in params.items()}, **about}).encode()
    header += b" " * (-len(header) % 4)  # the browser maps the values in place, so align them
    body = b"".join(v.astype("<f4").tobytes() for v in params.values())
    path.write_bytes(len(header).to_bytes(4, "little") + header + body)


def load_weights(path: Path) -> tuple[Params, dict[str, object]]:
    raw = path.read_bytes()
    size = int.from_bytes(raw[:4], "little")
    about = json.loads(raw[4 : 4 + size])
    values = np.frombuffer(raw[4 + size :], "<f4").astype(np.float64)
    params, at = {}, 0
    for name, shape in about.pop("tensors").items():
        n = int(np.prod(shape))
        params[name] = values[at : at + n].reshape(shape)
        at += n
    return params, about
