"""Train variational autoencoders with a two-dimensional latent space on MNIST.

    python -m ai.generative.train_vae <folder with the MNIST .gz files> <output folder> [epochs]

Writes one file per value of beta. Each file also holds q(z | x) for 1,000 test images.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from ai.core import Params, save_weights
from ai.foundations.mlp import init
from ai.foundations.optimization import schedule
from ai.foundations.rng import Rng
from ai.generative.vae import HIDDEN, decoder, encode, encoder
from ai.vision.cnn_train import load

Array = np.ndarray
Tensors = dict[str, Tensor]

BETAS = (1, 4, 16)
SHOWN = 1000


def network(p: Tensors, name: str, x: Tensor) -> Tensor:
    for layer in (1, 2):
        x = torch.tanh(F.linear(x, p[f"{name}.W{layer}"], p[f"{name}.b{layer}"][0]))
    return F.linear(x, p[f"{name}.W3"], p[f"{name}.b3"][0])


def train(x: Array, latent: int, beta: float, epochs: int, seed: int = 0, batch: int = 128,
          lr: float = 2e-3, hidden: int = HIDDEN) -> Params:
    """Adam on the negative beta-weighted bound. Pixels are sampled again in every epoch."""
    start = {f"{name}.{k}": torch.tensor(v, dtype=torch.float32, requires_grad=True)
             for name, spec in (("enc", encoder(latent, hidden)), ("dec", decoder(latent, hidden)))
             for k, v in init(spec, Rng(seed)).items()}
    generator = torch.Generator().manual_seed(seed)
    images = torch.from_numpy(x.reshape(len(x), -1).astype(np.float32))
    steps = epochs * (len(images) // batch)
    optimizer = torch.optim.Adam(start.values(), lr)
    plan = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: schedule("cosine", n, steps))
    for epoch in range(epochs):
        total = 0.0
        for rows in torch.randperm(len(images), generator=generator).split(batch):
            if len(rows) < batch:
                continue
            pixels = torch.bernoulli(images[rows], generator=generator)
            mean, logvar = network(start, "enc", pixels).chunk(2, 1)
            z = mean + (logvar / 2).exp() * torch.randn(mean.shape, generator=generator)
            fit = F.binary_cross_entropy_with_logits(network(start, "dec", z), pixels,
                                                     reduction="sum")
            kl = ((mean**2 + logvar.exp() - 1 - logvar) / 2).sum()
            optimizer.zero_grad()
            ((fit + beta * kl) / batch).backward()
            optimizer.step()
            plan.step()
            total += (fit + kl).item() / batch
        print(f"d {latent} beta {beta} epoch {epoch + 1} -ELBO {total * batch / len(images):.2f}",
              flush=True)
    return {k: v.detach().double().numpy() for k, v in start.items()}


def binary(x: Array, seed: int) -> Array:
    """One fixed binary version of the images, used by every measurement."""
    flat = x.reshape(len(x), -1)
    return (np.random.default_rng(seed).random(flat.shape) < flat).astype(np.float64)


def main(argv: list[str]) -> None:
    torch.set_num_threads(2)
    images, _ = load(Path(argv[0]), "train")
    test, labels = load(Path(argv[0]), "t10k")
    epochs = int(argv[2]) if len(argv) > 2 else 30
    for beta in BETAS:
        began = time.time()
        params = train(images, 2, beta, epochs)
        mean, logvar = encode(params, binary(test[:SHOWN], 0))
        matrices = tuple(k for k in params if ".W" in k)
        save_weights(Path(argv[1]) / f"digits_vae_{beta}.bin",
                     {**params, "test.mean": mean, "test.logvar": logvar}, matrices,
                     beta=beta, epochs=epochs, labels=labels[:SHOWN].tolist())
        print(f"beta {beta}: {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
