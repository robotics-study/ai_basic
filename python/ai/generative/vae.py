"""Variational autoencoder for 28x28 binary images with a Gaussian encoder.

    x -> encoder -> mean, log-variance -> z = mean + std * eps -> decoder -> logit of every pixel
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ai.core import Params
from ai.foundations.mlp import Spec, forward
from ai.foundations.rng import Rng

Array = NDArray[np.float64]

HIDDEN = 64


def encoder(latent: int, hidden: int = HIDDEN) -> Spec:
    return Spec((784, hidden, hidden, 2 * latent), "tanh", 1)


def decoder(latent: int, hidden: int = HIDDEN) -> Spec:
    return Spec((latent, hidden, hidden, 784), "tanh", 1)


def part(params: Params, name: str) -> Params:
    """The weights of one of the two networks, without the prefix of the file."""
    return {k[len(name):]: v for k, v in params.items() if k.startswith(name)}


def encode(params: Params, x: Array) -> tuple[Array, Array]:
    """Mean and log-variance of q(z | x), one row per image."""
    p = part(params, "enc.")
    out = forward(encoder(len(p["W3"]) // 2, len(p["W1"])), p, x).z[-1]
    mean, logvar = np.split(out, 2, 1)
    return mean, logvar


def decode(params: Params, z: Array) -> Array:
    p = part(params, "dec.")
    return forward(decoder(z.shape[1], len(p["W1"])), p, z).z[-1]


def log_likelihood(logits: Array, x: Array) -> Array:
    """log p(x | z) of independent binary pixels, summed over the image."""
    # log(1 + exp(l)) without overflow
    return (x * logits - np.maximum(logits, 0) - np.log1p(np.exp(-np.abs(logits)))).sum(-1)


def gaussian_kl(mean: Array, logvar: Array) -> Array:
    """KL(N(mean, var) || N(0, 1)) of every latent dimension."""
    return (mean**2 + np.exp(logvar) - 1 - logvar) / 2


@dataclass
class Evidence:
    reconstruction: float            # E_q[log p(x | z)]
    kl: float                        # KL(q(z | x) || p(z))
    log_px: float                    # log of the integral of p(z) p(x | z)

    @property
    def elbo(self) -> float:
        return self.reconstruction - self.kl

    @property
    def gap(self) -> float:
        """KL(q(z | x) || p(z | x))."""
        return self.log_px - self.elbo


EDGE, CELL = 4.0, 0.04                # grid over the prior for a latent space of two dimensions


@dataclass
class Table:
    """The decoder on the grid, reduced to what the likelihood of any image needs."""
    hidden: Array                    # last hidden units, one row per grid point
    base: Array                      # log prior + log cell area - sum over log(1 + exp(logit))


def square(reach: float, cell: float) -> Array:
    axis = np.linspace(-reach, reach, round(2 * reach / cell) + 1)
    return np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)


def tabulate(params: Params, cell: float = CELL) -> Table:
    p, z = part(params, "dec."), square(EDGE, cell)
    trace = forward(decoder(2, len(p["W1"])), p, z)
    log_prior = -(z**2).sum(1) / 2 - np.log(2 * np.pi)
    return Table(trace.a[2], log_prior + 2 * np.log(cell) - np.logaddexp(0, trace.z[-1]).sum(1))


def log_evidence(params: Params, table: Table, x: Array) -> float:
    """log p(x) by summation of p(z) p(x | z) over the grid.

    The logits are linear in the last hidden units, so one image costs one product per unit.
    """
    joint = table.hidden @ (x @ params["dec.W3"]) + params["dec.b3"][0] @ x + table.base
    return float(joint.max() + np.log(np.exp(joint - joint.max()).sum()))


def evidence(params: Params, table: Table, x: Array) -> Evidence:
    mean, logvar = encode(params, x[None])
    # Equally spaced points integrate a smooth function times a Gaussian almost exactly.
    u = square(4.2, 0.6)
    weight = np.exp(-(u**2).sum(1) / 2)
    fit = log_likelihood(decode(params, mean + np.exp(logvar / 2) * u), x)
    return Evidence(float(weight @ fit / weight.sum()), float(gaussian_kl(mean, logvar).sum()),
                    log_evidence(params, table, x))


def aggregate(mean: Array, logvar: Array, z: Array) -> Array:
    """Density at the points z of the mixture of q(z | x) over the given images."""
    out = np.zeros(len(z))
    for m, v in zip(mean, np.exp(logvar), strict=True):
        out += np.exp(-((z - m) ** 2 / v).sum(1) / 2) / (2 * np.pi * np.sqrt(v.prod()))
    return out / len(mean)


def gradient_samples(mu: Array, count: int, rng: Rng) -> tuple[Array, Array]:
    """Two unbiased estimates of the gradient of E|z|^2 by mu for z from N(mu, I), one per row:
    the derivative through z = mu + eps, and |z|^2 times the score function of the density."""
    eps = rng.normals(count * len(mu)).reshape(count, -1)
    z = mu + eps
    return 2 * z, (z**2).sum(1, keepdims=True) * eps


def linear_optimum(variance: float, noise: float, beta: float) -> tuple[float, float, float, float]:
    """Decoder weight, encoder weight, variance of q and KL of the linear autoencoder on the page,
    which describes data of the given variance along one direction by one latent variable."""
    floor = beta * noise
    total = max(variance, floor)
    w = np.sqrt(total - floor)
    return float(w), float(w / total), floor / total, float(np.log(total / floor) / 2)
