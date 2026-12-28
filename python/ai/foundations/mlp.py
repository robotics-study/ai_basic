"""Multilayer perceptron with explicit gradients: optional normalization and residual connections.

Layer l = 1, ..., L reads a[l-1] and computes z[l]. Every layer but the last then applies the
normalization and the activation function to z[l], which gives a[l]. Examples are rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ai.core import Params
from ai.foundations.rng import Rng

Array = NDArray[np.float64]
Activation = Literal["relu", "tanh", "identity"]
Norm = Literal["none", "batch", "layer"]

EPSILON = 1e-5


@dataclass(frozen=True)
class Spec:
    sizes: tuple[int, ...]           # units of the input, of every hidden layer, of the output
    activation: Activation = "relu"
    gain: float = 2                  # Var(w) = gain / number of inputs of the unit
    norm: Norm = "none"
    residual: bool = False           # z[l] = z[l-1] + W[l] a[l-1] + b[l] between equal widths

    @property
    def depth(self) -> int:
        return len(self.sizes) - 1

    def skips(self, layer: int) -> bool:
        return self.residual and layer > 1 and self.sizes[layer] == self.sizes[layer - 1]


@dataclass
class Trace:
    z: list[Array]                   # z[0] = a[0] = the input
    a: list[Array]
    standard: list[Array]            # z after standardization, before scale and shift
    center: list[Array]              # statistics used by the normalization of each layer
    width: list[Array]


def init(spec: Spec, rng: Rng) -> Params:
    params: Params = {}
    for layer in range(1, spec.depth + 1):
        n, m = spec.sizes[layer - 1], spec.sizes[layer]
        params[f"W{layer}"] = rng.normals(m * n).reshape(m, n) * np.sqrt(spec.gain / n)
        params[f"b{layer}"] = np.zeros((1, m))
        if spec.norm != "none" and layer < spec.depth:
            params[f"gamma{layer}"] = np.ones((1, m))
            params[f"beta{layer}"] = np.zeros((1, m))
    return params


def activate(kind: Activation, z: Array) -> Array:
    return np.maximum(z, 0) if kind == "relu" else np.tanh(z) if kind == "tanh" else z


def slope(kind: Activation, z: Array) -> Array:
    if kind == "relu":
        return (z > 0).astype(float)
    return 1 - np.tanh(z) ** 2 if kind == "tanh" else np.ones_like(z)


def forward(spec: Spec, params: Params, x: Array, fixed: Trace | None = None) -> Trace:
    """`fixed` supplies stored batch statistics, as batch normalization needs at test time."""
    none = np.zeros((1, 1))
    t = Trace([x], [x], [x], [none], [none])
    axis = 0 if spec.norm == "batch" else 1
    for layer in range(1, spec.depth + 1):
        z = t.a[layer - 1] @ params[f"W{layer}"].T + params[f"b{layer}"]
        if spec.skips(layer):
            z = z + t.z[layer - 1]
        t.z.append(z)
        if layer == spec.depth:
            break
        center, width, standard, shown = none, none, z, z
        if spec.norm != "none":
            center = z.mean(axis, keepdims=True)
            width = np.sqrt(((z - center) ** 2).mean(axis, keepdims=True) + EPSILON)
            if fixed is not None and spec.norm == "batch":
                center, width = fixed.center[layer], fixed.width[layer]
            standard = (z - center) / width
            shown = standard * params[f"gamma{layer}"] + params[f"beta{layer}"]
        t.center.append(center)
        t.width.append(width)
        t.standard.append(standard)
        t.a.append(activate(spec.activation, shown))
    return t


def backward(spec: Spec, params: Params, t: Trace, d_out: Array) -> tuple[Params, list[Array]]:
    """Gradients of all parameters, and delta[l] = dL/dz[l]. delta[0] is dL/dx."""
    grads: Params = {}
    delta = [d_out]
    axis = 0 if spec.norm == "batch" else 1
    for layer in range(spec.depth, 0, -1):
        d = delta[0]
        grads[f"W{layer}"] = d.T @ t.a[layer - 1]
        grads[f"b{layer}"] = d.sum(0, keepdims=True)
        down = d @ params[f"W{layer}"]
        if layer > 1:
            s = t.standard[layer - 1]
            if spec.norm == "none":
                down = down * slope(spec.activation, s)
            else:
                gamma = params[f"gamma{layer - 1}"]
                down = down * slope(spec.activation, s * gamma + params[f"beta{layer - 1}"])
                grads[f"gamma{layer - 1}"] = (down * s).sum(0, keepdims=True)
                grads[f"beta{layer - 1}"] = down.sum(0, keepdims=True)
                down = down * gamma
                # The statistics depend on z, so two directions are projected out.
                down = (down - down.mean(axis, keepdims=True)
                        - s * (down * s).mean(axis, keepdims=True)) / t.width[layer - 1]
        delta.insert(0, down + d if spec.skips(layer) else down)
    return grads, delta


def squared_loss(out: Array, y: Array) -> tuple[float, Array]:
    """Half the squared error, averaged over the batch, and its derivative by the output."""
    gap = out - y
    return float(0.5 * (gap**2).sum() / len(out)), gap / len(out)


def logistic_loss(out: Array, y: Array) -> tuple[float, Array]:
    """Cross-entropy of labels 0 and 1 for one logit per example, finite for every logit."""
    tail = np.exp(-np.abs(out))
    loss = np.maximum(out, 0) - out * y + np.log1p(tail)
    p = np.where(out >= 0, 1 / (1 + tail), 1 - 1 / (1 + tail))
    return float(loss.sum() / len(out)), (p - y) / len(out)
