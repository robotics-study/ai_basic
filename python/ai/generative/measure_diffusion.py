"""Numbers on the page about diffusion models.

    python -m ai.generative.measure_diffusion [folder with the MNIST .gz files] [images]

Without the folder only the examples with exact scores are measured.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from ai.core import Params, load_weights
from ai.foundations.rng import Rng
from ai.generative import diffusion, train_unet
from ai.generative.planar import MIXTURES, Kind, draw, energy_distance, noise
from ai.generative.unet import NO_CLASS
from ai.vision import cnn
from ai.vision.cnn_train import load

Array = NDArray[np.float64]
WEIGHTS = Path(__file__).resolve().parents[3] / "document/src/weights"
SPREAD = 0.5                  # standard deviation of the Gaussian data of the worked example


def gaussian_variance(t: float) -> float:
    kept = float(diffusion.keep(t))
    return kept * SPREAD**2 + 1 - kept


def gaussian_example(steps: int, x: float = 1) -> tuple[list[float], float]:
    """DDIM states for data from N(0, SPREAD^2) and the exact end of the trajectory."""
    def predict(at: Array, t: float) -> Array:
        return math.sqrt(1 - float(diffusion.keep(t))) * at / gaussian_variance(t)

    path = diffusion.sample(predict, np.array([x]), steps, 0, Rng(0))
    return [float(p[0]) for p in path], x * math.sqrt(gaussian_variance(0) / gaussian_variance(1))


def guided_variances(v1: float, v0: float, w: float, noise_variance: float) -> tuple[float, float]:
    """Zero-mean Gaussians with the variances v1 (conditional) and v0. Variance of the noisy tilted
    density, and the variance that belongs to the guided combination of the noisy scores."""
    tilted = 1 / ((1 + w) / v1 - w / v0)
    guided = 1 / ((1 + w) / (v1 + noise_variance) - w / (v0 + noise_variance))
    return tilted + noise_variance, guided


def particles(kind: Kind, steps: int, eta: float, n: int = 1000) -> float:
    """Energy distance between samples drawn with the exact score and fresh data."""
    def predict(at: Array, t: float) -> Array:
        kept = float(diffusion.keep(t))
        return noise(kind, at, math.sqrt(kept), math.sqrt(1 - kept))

    rng = Rng(5)
    x = diffusion.sample(predict, rng.normals(2 * n).reshape(-1, 2), steps, eta, rng)[-1]
    return energy_distance(x, draw(kind, n, Rng(9)))


def digits(params: Params, n: int, steps: int, eta: float, w: float, seed: int = 0) -> Array:
    """n images with the labels 0, ..., 9, 0, ... in the range 0 to 1."""
    tensors = {k: torch.tensor(v, dtype=torch.float32) for k, v in params.items()}
    label = torch.arange(n) % 10
    rng = np.random.default_rng(seed)

    def predict(x: Array, t: float) -> Array:
        level = torch.full((n,), float(t))
        with torch.no_grad():
            image = torch.tensor(x, dtype=torch.float32)
            eps = train_unet.forward(tensors, image, level, label)
            if w:
                free = train_unet.forward(tensors, image, level, torch.full((n,), NO_CLASS))
                eps = (1 + w) * eps - w * free
        return eps.double().numpy()

    x = rng.normal(size=(n, 1, 28, 28))
    ts = diffusion.times(steps, 0)
    for t, s in zip(ts[:-1], ts[1:], strict=True):
        x = diffusion.step(x, predict(x, t), t, s, eta, rng.normal(size=x.shape))
    return (np.clip(x, -1, 1) + 1) / 2


def scores(net: Params, x: Array) -> Array:
    return np.concatenate([cnn.forward(net, part)["scores"]
                           for part in np.array_split(x, max(len(x) // 100, 1))])


def frechet(a: Array, b: Array) -> float:
    """Squared Frechet distance between Gaussians with the moments of the two samples."""
    ca, cb = np.cov(a.T), np.cov(b.T)
    # The eigenvalues of a product of two covariance matrices are real and not negative.
    root = np.sqrt(np.clip(np.linalg.eigvals(ca @ cb).real, 0, None)).sum()
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * root)


def quality(params: Params, net: Params, reference: Array, n: int, steps: int, eta: float,
            w: float) -> tuple[float, float]:
    """Share of the images that the classifier assigns to the requested class, and the Frechet
    distance of its scores from those of real images."""
    s = scores(net, digits(params, n, steps, eta, w))
    return float((s.argmax(1) == np.arange(n) % 10).mean()), frechet(s, reference)


CONFIGURATIONS = (*((steps, eta, 0.0) for steps in (5, 10, 20, 50) for eta in (0.0, 1.0)),
                  (20, 0.0, 1.0), (20, 0.0, 3.0), (20, 0.0, 6.0))


def main(argv: list[str], configurations: tuple[tuple[int, float, float], ...] = CONFIGURATIONS
         ) -> None:
    for t in (0.05, 0.2, 0.5, 0.8, 1.0):
        print(f"t {t}: kept {float(diffusion.keep(t)):.5f}, "
              f"bound weight for 100 levels {diffusion.bound_weight(t, t - 0.01):.5f}")
    print("Gaussian, 4 steps:", [round(v, 4) for v in gaussian_example(4)[0]])
    for steps in (4, 16, 64, 256):
        path, end = gaussian_example(steps)
        print(f"Gaussian, {steps} steps: {path[-1]:.4f}, exact {end:.4f}")
    print("guidance, variances:", guided_variances(1, 2, 1, 1))
    for kind in MIXTURES:
        for noisy in (0, 1):
            print(f"{kind}, eta {noisy}:", ", ".join(
                f"{n}: {particles(kind, n, noisy):.4f}" for n in (5, 10, 20, 50, 100, 200)))
    if not argv:
        return
    torch.set_num_threads(2)
    n = int(argv[1]) if len(argv) > 1 else 1000
    images, labels = load(Path(argv[0]), "t10k")
    net, _ = load_weights(WEIGHTS / "digits_cnn.bin")
    params, _ = load_weights(WEIGHTS / "digits_unet.bin")
    # The first images serve as a reference for the distance between two sets of real images.
    reference = scores(net, images[n:])
    real = scores(net, images[:n])
    print(f"test images: accuracy {(real.argmax(1) == labels[:n]).mean():.3f}, "
          f"distance {frechet(real, reference):.2f}")
    for steps, eta, w in configurations:
        accuracy, distance = quality(params, net, reference, n, steps, eta, w)
        print(f"{steps} steps, eta {eta}, w {w}: accuracy {accuracy:.3f}, distance {distance:.2f}",
              flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
