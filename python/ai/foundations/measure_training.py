"""Numbers on the pages about optimization, deep networks and generalization.

    python -m ai.foundations.measure_training [optimization] [normalization] [generalization]
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterable

import numpy as np
from numpy.typing import NDArray

from ai.foundations.arm import examples
from ai.foundations.generalization import (
    bias_variance,
    errors,
    features,
    problem,
    ridge,
    solve,
    stopped,
)
from ai.foundations.mlp import Activation, Norm, Spec, backward, forward, init, squared_loss
from ai.foundations.optimization import (
    Kind,
    Optimizer,
    Schedule,
    descend,
    noise_floor,
    online,
    quadratic,
    schedule,
)
from ai.foundations.rng import Rng
from ai.foundations.training import Run

Array = NDArray[np.float64]

NETWORK = Spec((2, 32, 32, 32, 1), "tanh", 1)
RATES: dict[Kind, tuple[float, ...]] = {
    "sgd": (0.03, 0.1, 0.3), "momentum": (0.01, 0.03, 0.1), "adam": (0.003, 0.01, 0.03),
    "muon": (0.003, 0.01, 0.03)}

# activation, gain, normalization, residual
REMEDIES: tuple[tuple[Activation, float, Norm, bool], ...] = (
    ("relu", 1, "none", False), ("relu", 2, "none", False), ("relu", 3, "none", False),
    ("tanh", 1, "none", False), ("relu", 2, "batch", False), ("relu", 2, "layer", False),
    ("relu", 2, "none", True), ("relu", 2, "batch", True), ("relu", 2, "layer", True))


def tuned(kappa: float) -> tuple[Optimizer, Optimizer]:
    """Gradient descent and heavy ball with the best constants for eigenvalues 1/kappa and 1."""
    root = math.sqrt(1 / kappa)
    return (Optimizer("sgd", 2 / (1 / kappa + 1)),
            Optimizer("momentum", 4 / (1 + root) ** 2, ((1 - root) / (1 + root)) ** 2))


def iterations(opt: Optimizer, kappa: float, tol: float = 1e-6) -> int:
    """Steps from (1, 1) after which both coordinates stay below `tol`."""
    path = np.abs(descend(opt, quadratic(kappa), (1, 1), int(20 * kappa) + 200)).max(1)
    return int(np.flatnonzero(path >= tol)[-1]) + 1


def stationary(eta: float, beta: float, steps: int = 200_000) -> float:
    """Mean of theta^2 for the gradient theta + noise of variance 1, after 1,000 steps."""
    rng, x, m, total = Rng(1), 0.0, 0.0, 0.0
    for t in range(steps):
        m = beta * m + x + rng.normal()
        x -= eta * m
        total += x * x if t >= 1000 else 0
    return total / (steps - 1000)


def last_mean(kind: Kind, beta2: float, large: float = 3, steps: int = 30_000) -> float:
    """Mean of the last 300 iterates on the sequence of Reddi et al. with period 3."""
    opt = Optimizer(kind, 0.01, 0, beta2, 0, correct=False)
    return float(np.mean(online(opt, lambda t: large if t % 3 == 1 else -1, 0, steps)[-300:]))


def output_after_one_step(width: int, maximal: bool, seed: int) -> float:
    """f(1) of f(x) = V.U x after one SGD step on (f(1) - 1)^2 / 2 with base learning rate 1."""
    rng = Rng(seed)
    u, v = rng.normals(width), rng.normals(width) / (width if maximal else math.sqrt(width))
    error = 1 - float(u @ v)
    rate_u, rate_v = (width, 1 / width) if maximal else (1, 1)
    return float((u + rate_u * error * v) @ (v + rate_v * error * u))


def final_losses(spec: Spec, opt: Optimizer, steps: int, batch: int, seeds: Iterable[int],
                 kind: Schedule = "constant") -> list[float]:
    x, y = examples(256, Rng(0))
    out = []
    for seed in seeds:
        run = Run(spec, opt, x, y, batch, seed)
        for t in range(steps):
            run.advance(schedule(kind, t, steps))
        out.append(run.loss())
    return out


def deep(activation: Activation, gain: float, norm: Norm, residual: bool,
         depth: int = 40, width: int = 32) -> Spec:
    return Spec((2, *[width] * (depth - 1), 1), activation, gain, norm, residual)


def rms_per_layer(spec: Spec, seed: int, batch: int = 32) -> tuple[list[float], list[float]]:
    """Root mean square of z[l] and of the derivative of each example's loss by z[l]."""
    x, y = examples(256, Rng(0))
    params = init(spec, Rng(seed))
    t = forward(spec, params, x[:batch])
    _, delta = backward(spec, params, t, squared_loss(t.z[-1], y[:batch])[1])

    def size(a: Array) -> float:
        return float(np.sqrt((a**2).mean()))

    return [size(z) for z in t.z[1:]], [batch * size(d) for d in delta[1:]]


def mean_cosine(spec: Spec, seed: int, layer: int, batch: int = 32) -> float:
    """Mean cosine between the vectors z[layer] of two different examples."""
    z = forward(spec, init(spec, Rng(seed)), examples(256, Rng(0))[0][:batch]).z[layer]
    unit = z / np.linalg.norm(z, axis=1, keepdims=True)
    return float(((unit @ unit.T).sum() - batch) / (batch * (batch - 1)))


def gradient_growth(seed: int) -> float:
    """Factor of the gradient per layer under batch normalization, between layers 30 and 10."""
    gradient = rms_per_layer(deep("relu", 2, "batch", False), seed)[1]
    return (gradient[9] / gradient[29]) ** (1 / 20)


def isotropic_risk(p: int, draws: int = 40_000, n: int = 20) -> float:
    """Mean excess error of the minimum-norm solution for Gaussian features, |w| = sigma = 1."""
    rng = np.random.default_rng(0)
    w = np.full(p, p**-0.5)
    total = 0.0
    for _ in range(draws):
        x = rng.normal(size=(n, p))
        total += float(((np.linalg.pinv(x) @ (x @ w + rng.normal(size=n)) - w) ** 2).sum())
    return total / draws


def sweep(p: int, penalty: float, draws: int = 20, n: int = 30, noise: float = 0.1) -> Array:
    """Training and test error for every draw of the data and the features."""
    x, truth = examples(400, Rng(99))
    out = []
    for seed in range(draws):
        q = problem(seed, n, p, noise)
        out.append(errors(q, solve(q.d, q.y, ridge(q.d.s, penalty)), x, truth[:, 0]))
    return np.array(out)


def decomposition(p: int, keep: Callable[[Array], Array], draws: int = 20, n: int = 30,
                  noise: float = 0.1) -> tuple[float, float]:
    """Squared bias and variance of the regularized solution."""
    x, truth = examples(400, Rng(99))
    predictions = []
    for seed in range(draws):
        q = problem(seed, n, p, noise)
        predictions.append(features(x, q.units) @ solve(q.d, q.y, keep(q.d.s)))
    return bias_variance(np.array(predictions), truth[:, 0])


def show(name: str, values: Iterable[float]) -> None:
    print(f"  {name:28}", *(f"{v:10.3g}" for v in values))


def optimization() -> None:
    print("steps to 1e-6, gradient descent and heavy ball")
    for kappa in (10, 100, 1000):
        show(str(kappa), [iterations(o, kappa) for o in tuned(kappa)])
    print("stationary variance: simulated, formula")
    for eta, beta in ((0.1, 0), (0.01, 0.9), (0.1, 0.9)):
        show(f"{eta} {beta}", [stationary(eta, beta), noise_floor(eta, beta, 1, 1)])
    print("last iterates on the sequence 3, -1, -1: Adam, AMSGrad")
    for beta2 in (0.1, 0.5, 0.9, 0.99, 0.999):
        show(str(beta2), [last_mean("adam", beta2), last_mean("amsgrad", beta2)])
    print("|f(1)| after one step: standard, maximal update; median of 101 seeds")
    for width in (16, 64, 256, 1024):
        show(str(width), [float(np.median([abs(output_after_one_step(width, m, s))
                                           for s in range(101)])) for m in (False, True)])
    print("arm torque, 600 steps, batch 32: median loss of 5 seeds")
    for kind, rates in RATES.items():
        for lr in rates:
            opt = Optimizer(kind, lr, hidden=("W2", "W3"))
            show(f"{kind} {lr}", [float(np.median(final_losses(NETWORK, opt, 600, 32, range(5), s)))
                                  for s in ("constant", "linear", "cosine")])


def normalization() -> None:
    layers = (1, 10, 20, 30, 39)
    print("median rms over 11 initializations at layers", layers, "of z, then of the gradient")
    for remedy in REMEDIES:
        runs = np.array([rms_per_layer(deep(*remedy), seed) for seed in range(11)])
        z, g = np.median(runs, 0)
        show(str(remedy), [*(z[i - 1] for i in layers), *(g[i - 1] for i in layers)])
    print("mean cosine between examples at the same layers, He initialization, then with BN and LN")
    norms: tuple[Norm, ...] = ("none", "batch", "layer")
    for norm in norms:
        plain = deep("relu", 2, norm, False)
        show(norm, [float(np.median([mean_cosine(plain, seed, layer) for seed in range(11)]))
                    for layer in layers])
    print("growth of the gradient per layer with batch normalization, mean of 11 seeds")
    show("batch", [float(np.mean([gradient_growth(seed) for seed in range(11)]))])
    print("Adam 0.001, 300 steps, batch 32: median, smallest and largest loss of 5 seeds")
    for remedy in REMEDIES:
        with np.errstate(over="ignore", invalid="ignore"):
            out = final_losses(deep(*remedy), Optimizer("adam", 0.001), 300, 32, range(5))
        show(str(remedy), [float(np.median(out)), min(out), max(out)])


def generalization() -> None:
    print("excess error with 20 examples and p isotropic features")
    for p in (10, 15, 40, 100):
        show(str(p), [isotropic_risk(p)])
    print("median rank of the features of 30 examples, 20 draws")
    for p in (30, 34, 40):
        show(str(p), [float(np.median([len(problem(s, 30, p, 0.1).d.s) for s in range(20)]))])
    for penalty in (0, 0.01):
        print(f"median training and test error, 30 examples, noise 0.1, penalty {penalty}")
        for p in (6, 10, 14, 20, 26, 30, 34, 40, 60, 120, 400):
            show(str(p), np.median(sweep(p, penalty), 0))
    print("squared bias, variance, sum at 30 features")
    for value in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1):
        bias, variance = decomposition(30, lambda s, v=value: ridge(s, v))  # type: ignore[misc]
        show(f"penalty {value}", [bias, variance, bias + variance])
    for value in (10, 100, 1000, 1e4, 1e5):
        bias, variance = decomposition(30, lambda s, v=value: stopped(s, v))  # type: ignore[misc]
        show(f"steps {value:g}", [bias, variance, bias + variance])


SECTIONS = {"optimization": optimization, "normalization": normalization,
            "generalization": generalization}

if __name__ == "__main__":
    for name in sys.argv[1:] or SECTIONS:
        SECTIONS[name]()
