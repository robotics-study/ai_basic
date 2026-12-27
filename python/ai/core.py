"""Weight files shared by Python and the browser: a JSON header, then the values.

A tensor is stored as float32, or, if it is named in the header's "int8" list, as one float32
scale per row followed by int8 values, padded to a multiple of four bytes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Params = dict[str, NDArray[np.float64]]


def softmax(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    exp = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)


def quantize(v: NDArray[np.float64]) -> tuple[NDArray[np.float32], NDArray[np.int8]]:
    """Symmetric int8 per row: the largest magnitude of a row maps to 127."""
    rows = v.reshape(len(v), -1)
    scale = (np.abs(rows).max(1) / 127).astype("<f4")
    safe = np.where(scale > 0, scale, 1).astype(np.float64)
    return scale, np.clip(np.round(rows / safe[:, None]), -127, 127).astype(np.int8)


def dequantize(scale: NDArray[np.float32], q: NDArray[np.int8], shape: tuple[int, ...]
               ) -> NDArray[np.float64]:
    # The browser keeps float32, so round the product the same way.
    return (q * scale.astype(np.float64)[:, None]).astype("<f4").astype(np.float64).reshape(shape)


def save_weights(path: Path, params: Params, int8: tuple[str, ...] = (), **about: object) -> None:
    header = json.dumps({"tensors": {k: v.shape for k, v in params.items()},
                         **({"int8": list(int8)} if int8 else {}), **about}).encode()
    header += b" " * (-len(header) % 4)  # the browser maps the values in place, so align them
    body = b""
    for name, v in params.items():
        if name in int8:
            scale, q = quantize(v)
            body += scale.tobytes() + q.tobytes()
            body += b"\0" * (-len(body) % 4)
        else:
            body += v.astype("<f4").tobytes()
    path.write_bytes(len(header).to_bytes(4, "little") + header + body)


def load_weights(path: Path) -> tuple[Params, dict[str, object]]:
    raw = path.read_bytes()
    size = int.from_bytes(raw[:4], "little")
    about = json.loads(raw[4 : 4 + size])
    body = raw[4 + size :]
    int8 = set(about.pop("int8", []))
    params, at = {}, 0
    for name, shape in about.pop("tensors").items():
        n = int(np.prod(shape))
        if name in int8:
            scale = np.frombuffer(body, "<f4", shape[0], at)
            q = np.frombuffer(body, np.int8, n, at + 4 * shape[0]).reshape(shape[0], -1)
            params[name] = dequantize(scale, q, tuple(shape))
            at += 4 * shape[0] + n + (-n % 4)
        else:
            params[name] = np.frombuffer(body, "<f4", n, at).astype(np.float64).reshape(shape)
            at += 4 * n
    return params, about
