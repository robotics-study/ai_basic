"""Numbers on the page about variational autoencoders.

    python -m ai.generative.measure_vae <folder with the MNIST .gz files> [collapse]

"collapse" also trains networks with 2 and 16 latent dimensions, which takes some minutes.
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ai.core import load_weights
from ai.foundations.rng import Rng
from ai.generative.train_vae import BETAS, SHOWN, binary, train
from ai.generative.vae import (
    decode,
    encode,
    evidence,
    gaussian_kl,
    gradient_samples,
    linear_optimum,
    log_likelihood,
    tabulate,
)
from ai.vision.cnn_train import load

Array = NDArray[np.float64]
WEIGHTS = Path(__file__).resolve().parents[3] / "document/src/weights"
ACTIVE = 0.01                 # nats of average KL below which a dimension counts as collapsed


def bound(beta: int, x: Array) -> dict[str, float]:
    """Averages over the images of the terms of the bound, and of the KL of both dimensions."""
    params, _ = load_weights(WEIGHTS / f"digits_vae_{beta}.bin")
    table = tabulate(params)
    rows = [evidence(params, table, v) for v in x]
    gap = np.array([r.gap for r in rows])
    each = gaussian_kl(*encode(params, x)).mean(0)
    return {"reconstruction": float(np.mean([r.reconstruction for r in rows])),
            "kl": float(np.mean([r.kl for r in rows])),
            "elbo": float(np.mean([r.elbo for r in rows])),
            "log p(x)": float(np.mean([r.log_px for r in rows])),
            "gap": float(gap.mean()), "median gap": float(np.median(gap)),
            "images with a gap above 10": float((gap > 10).mean()),
            "their part of the gap": float(gap[gap > 10].sum() / gap.sum()),
            "kl 1": float(each[0]), "kl 2": float(each[1])}


def neighbors(beta: int) -> float:
    """Share of the stored images whose nearest other image in the latent space has their label."""
    params, about = load_weights(WEIGHTS / f"digits_vae_{beta}.bin")
    z, labels = params["test.mean"], np.array(about["labels"])
    gap = ((z[:, None] - z[None]) ** 2).sum(-1)
    np.fill_diagonal(gap, np.inf)
    return float((labels[gap.argmin(1)] == labels).mean())


def active(images: Array, x: Array, latent: int, beta: float, epochs: int
           ) -> tuple[list[float], float]:
    """Average KL of every latent dimension after training, largest first, and the average of
    the objective, reconstruction - beta * KL, with one sample per image."""
    params = train(images, latent, beta, epochs)
    mean, logvar = encode(params, x)
    kl = gaussian_kl(mean, logvar)
    z = mean + np.exp(logvar / 2) * np.random.default_rng(0).normal(size=mean.shape)
    fit = log_likelihood(decode(params, z), x)
    return sorted(kl.mean(0).tolist(), reverse=True), float((fit - beta * kl.sum(1)).mean())


def main(argv: list[str], latents: tuple[int, ...] = (2, 16), epochs: int = 10) -> None:
    test, _ = load(Path(argv[0]), "t10k")
    x = binary(test[:SHOWN], 0)
    for mu in (np.array([1.0]), np.zeros(10)):
        pathwise, score = gradient_samples(mu, 100000, Rng(0))
        print(f"mu {mu[0]} in {len(mu)} dimensions: variance of the pathwise estimate "
              f"{pathwise.var(0).mean():.2f}, of the score-function estimate "
              f"{score.var(0).mean():.1f}")
    for beta in (1.0, 2.0, 5.0):
        w, v, s2, kl = linear_optimum(2, 0.5, beta)
        print(f"linear, beta {beta}: w {w:.3f} v {v:.3f} s^2 {s2:.3f} KL {kl:.3f}")
    for b in BETAS:
        print(f"beta {b}:", ", ".join(f"{k} {v:.2f}" for k, v in bound(b, x).items()),
              f"neighbors {neighbors(b):.3f}")
    if "collapse" in argv:
        images, _ = load(Path(argv[0]), "train")
        for beta, latent in product((1.0, 4.0, 16.0), latents):
            kls, objective = active(images, x, latent, beta, epochs)
            print(f"{latent} dimensions, beta {beta}: objective {objective:.1f}, "
                  f"{sum(k > ACTIVE for k in kls)} active,",
                  " ".join(f"{k:.2f}" for k in kls), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
