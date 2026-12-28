"""Reference results of the foundations modules for document/scripts/check-parity.mjs.

    python -m ai.foundations.export_golden

No data set is needed. Every key of the file belongs to one module.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ai.foundations import approximation, arm, generalization, linear, mlp, optimization
from ai.foundations import autodiff as ad
from ai.foundations.points import Kind, sample
from ai.foundations.rng import Rng
from ai.foundations.training import Run

TARGET = Path(__file__).resolve().parents[3] / "document/scripts/golden_foundations.json"


def linear_golden() -> dict[str, object]:
    line = np.array([[1.0, 0], [1, 1], [1, 2.5], [1, 4]])
    w, variance = linear.least_squares(line, np.array([[1.0], [2], [2], [5]]))
    x, y = sample("overlapping", 60, 1)
    scores = np.array([[0.2, -1.0], [1.5, 0.3], [-0.4, 0.8]])
    loss, grad = linear.softmax_objective(scores, x, np.arange(60) % 3)
    paths = {}
    kinds: tuple[Kind, ...] = ("overlapping", "separable", "xor", "rings")
    for kind in kinds:
        points = sample(kind, 60, 1)
        rate = 1 / linear.smoothness(points[0], 0.01)
        paths[kind] = linear.descend(*points, np.array([[2.0], [-1]]), rate, 300, 0.01)[-1].tolist()
    return {"leastSquares": [*w[:, 0].tolist(), variance],
            "softmax": [loss, *grad.ravel().tolist()],
            "points": x.ravel().tolist(), "paths": paths}


def approximation_golden() -> dict[str, object]:
    net = approximation.interpolate(np.exp, 7)
    x = np.linspace(0, 1, 33)
    saw = mlp.forward(*approximation.sawtooth(4), x[:, None]).z[-1]
    fits = []
    runs: tuple[tuple[tuple[int, ...], mlp.Activation, Kind], ...] = (
        ((2, 3, 1), "relu", "xor"), ((2, 8, 1), "tanh", "xor"), ((2, 4, 4, 1), "relu", "rings"))
    for sizes, activation, kind in runs:
        spec = mlp.Spec(sizes, activation)
        run = approximation.train(spec, kind, 1, 1.0, 1000)
        axis = np.linspace(-2.5, 2.5, 41)
        grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
        fits.append({"sizes": list(sizes), "activation": activation, "kind": kind,
                     "result": [run.losses[-1], run.accuracy,
                                approximation.patterns(spec, run.params, grid)]})
    return {"interpolation": [net.bias, *net.weights.tolist(), *net(x).tolist()],
            "sawtooth": saw[:, 0].tolist(), "fits": fits}


def autodiff_golden() -> dict[str, object]:
    x1, x2 = ad.leaf([[1.0, -0.5]]), ad.leaf([[0.5], [2.0]])
    v = ad.add(ad.mul(x1, x2), ad.sigmoid(x2))
    w = ad.div(ad.sin(v), ad.exp(ad.cos(x1)))
    f = ad.add(ad.cross_entropy(ad.sub(ad.tanh(w), ad.relu(v)), [0, 1]),
               ad.total(ad.matmul(ad.transpose(ad.log(ad.mul(v, v))), w)))
    grad = ad.adjoints(f)
    pushed = ad.tangents(f, {x1: np.array([[0.3, -1]]), x2: np.array([[1.0], [0.2]])})
    chain, cost = ad.chain_gradient([ad.tanh] * 10, np.array([[0.4, -1]]), 3)
    return {"value": f.value.ravel().tolist(), "gradX1": grad[x1].ravel().tolist(),
            "gradX2": grad[x2].ravel().tolist(), "gradV": grad[v].ravel().tolist(),
            "tangent": pushed[f].ravel().tolist(),
            "chain": [*chain.ravel().tolist(), cost.evaluations, cost.stored]}


def rng_golden() -> dict[str, object]:
    rng = Rng(7)
    return {"uniform": [rng.uniform() for _ in range(20)], "normal": rng.normals(20).tolist(),
            "order": rng.permutation(30)}


def optimization_golden() -> dict[str, object]:
    surfaces = {"quadratic": optimization.quadratic(20), "valley": optimization.VALLEY,
                "saddle": optimization.SADDLE}
    kinds: tuple[optimization.Kind, ...] = ("sgd", "momentum", "adam", "amsgrad", "adamw", "muon")
    paths = {}
    for name, surface in surfaces.items():
        for kind in kinds:
            opt = optimization.Optimizer(kind, 0.05, decay=0.1)
            paths[f"{name} {kind}"] = np.ravel(
                optimization.descend(opt, surface, (-1.5, 1), 60, 0.1, 3)).tolist()
    m = Rng(2).normals(24)
    schedules: tuple[optimization.Schedule, ...] = ("constant", "linear", "cosine")
    return {"paths": paths,
            "orthogonal": [optimization.orthogonalize(m.reshape(shape)).ravel().tolist()
                           for shape in ((4, 6), (8, 3))],
            "radius": [optimization.radius(eta, beta, 0.3) for eta, beta in
                       ((1, 0), (1, 0.9), (9, 0.5), (0.1, 0.2))],
            "schedule": [optimization.schedule(k, t, 40, 5) for k in schedules for t in range(40)]}


def training_golden() -> dict[str, object]:
    """Statistics of a deep network before training, and losses during training."""
    x, y = arm.examples(64, Rng(0), 0.1)
    out: dict[str, object] = {"examples": np.hstack([x, y]).ravel().tolist()}
    norms: tuple[mlp.Norm, ...] = ("none", "batch", "layer")
    kinds: dict[str, optimization.Kind] = {"none": "muon", "batch": "adam", "layer": "momentum"}
    activations: tuple[mlp.Activation, ...] = ("relu", "tanh")
    for norm in norms:
        for activation in activations:
            spec = mlp.Spec((2, 8, 8, 8, 1), activation, 1.5, norm, activation == "relu")
            opt = optimization.Optimizer(kinds[norm], 0.01, hidden=("W2", "W3"))
            run = Run(spec, opt, x, y, 16, 4)
            t = mlp.forward(spec, run.params, x)
            loss, d = mlp.squared_loss(t.z[-1], y)
            _, delta = mlp.backward(spec, run.params, t, d)
            stored = mlp.forward(spec, run.params, x[:5], t).z[-1]
            out[f"{norm} {activation}"] = [
                loss, *mlp.logistic_loss(t.z[-1], (y > 0).astype(float))[1].ravel().tolist(),
                *delta[1].ravel().tolist(), *stored.ravel().tolist(),
                *(run.advance() for _ in range(30)), run.loss()]
    return out


def generalization_golden() -> dict[str, object]:
    x, truth = arm.examples(50, Rng(99))
    out: dict[str, object] = {}
    for p in (8, 60):
        predictions = []
        for seed in range(3):
            q = generalization.problem(seed, 20, p, 0.1)
            for kept in (generalization.ridge(q.d.s, 0), generalization.ridge(q.d.s, 0.01),
                         generalization.stopped(q.d.s, 500)):
                predictions.append(generalization.features(x, q.units)
                                   @ generalization.solve(q.d, q.y, kept))
        out[f"predictions {p}"] = np.ravel(predictions).tolist()
        out[f"bias and variance {p}"] = list(
            generalization.bias_variance(np.array(predictions), truth[:, 0]))
    return out


def golden() -> dict[str, object]:
    return {"linear": linear_golden(), "approximation": approximation_golden(),
            "autodiff": autodiff_golden(), "rng": rng_golden(),
            "optimization": optimization_golden(), "training": training_golden(),
            "generalization": generalization_golden()}


if __name__ == "__main__":
    TARGET.write_text(json.dumps(golden()) + "\n")
