"""Pretrain one transformer per objective on the same text, with the same number of steps.

    python -m ai.attention.train_pretraining masked|causal|span <text file> <output.bin> [steps]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn

from ai.attention.pretraining import (
    HEADS,
    IGNORE,
    SPECIAL,
    Example,
    Kind,
    corrupt_spans,
    draw_spans,
    mask_words,
    next_words,
)
from ai.attention.train_transformer import Block, export, load
from ai.core import Params, save_weights
from ai.foundations.rng import Rng
from ai.sequence.train_embeddings import read

SIZE = 1200                      # ordinary words
WIDTH = 64
DEPTH = 2
LONGEST = 64                     # words of the text in one example
CONTEXT = LONGEST + 2 * (len(SPECIAL) - 2)


class Model(nn.Module):
    def __init__(self, size: int = SIZE) -> None:
        super().__init__()
        self.token = nn.Embedding(size + len(SPECIAL), WIDTH)
        self.position = nn.Embedding(CONTEXT, WIDTH)
        for table in (self.token, self.position):
            nn.init.normal_(table.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(WIDTH, HEADS) for _ in range(DEPTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.bias = nn.Parameter(torch.zeros(size + len(SPECIAL)))

    def states(self, x: Tensor, mask: Tensor) -> Tensor:
        z = self.token(x) + self.position(torch.arange(x.shape[1]))
        for block in self.blocks:
            z = block(z, mask)
        return self.norm(z)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        return self.states(x, mask) @ self.token.weight.T + self.bias

    def export(self) -> Params:
        p = export(self)
        return {"c" if k == ".b" else k: v for k, v in p.items()}


def restore(params: Params, size: int) -> Model:
    """The network with the weights of `Model.export`."""
    model = Model(size)
    load(model, {".b" if k == "c" else k: v for k, v in params.items()})
    return model


def example(kind: Kind, words: list[int], size: int, rng: Rng) -> Example:
    if kind == "masked":
        return mask_words(words, size, rng)
    if kind == "causal":
        return next_words(words)
    most = min(len(SPECIAL) - 2, len(words) // 8)
    count = 1 + int(rng.uniform() * most)
    return corrupt_spans(words, size, draw_spans(len(words), count, 5, rng))


def collate(examples: list[Example]) -> tuple[Tensor, Tensor, Tensor]:
    """Pad to a common length. Return tokens, targets and which position may read which."""
    n = max(len(e.tokens) for e in examples)
    x = torch.zeros(len(examples), n, dtype=torch.long)
    y = torch.full((len(examples), n), IGNORE)
    for i, e in enumerate(examples):
        x[i, : len(e.tokens)] = torch.tensor(e.tokens)
        y[i, : len(e.targets)] = torch.tensor(e.targets)
    shared = torch.tensor([e.shared for e in examples])
    # Padding stands at the end. No position before it can read it.
    mask = torch.ones(n, n, dtype=torch.bool).tril() | (torch.arange(n) < shared[:, None, None])
    return x, y, mask[:, None]


def batch(kind: Kind, tokens: list[int], size: int, count: int, rng: Rng, length: int = 0
          ) -> tuple[Tensor, Tensor, Tensor]:
    """Windows of one random length, so that the models also learn to read short texts."""
    length = length or 8 + int(rng.uniform() * (LONGEST - 7))
    at = [int(rng.uniform() * (len(tokens) - length)) for _ in range(count)]
    return collate([example(kind, tokens[i : i + length], size, rng) for i in at])


def loss_of(model: Model, x: Tensor, y: Tensor, mask: Tensor) -> Tensor:
    return nn.functional.cross_entropy(model(x, mask).flatten(0, 1), y.flatten(),
                                       ignore_index=IGNORE)


def fit(model: Model, kind: Kind, tokens: list[int], size: int, steps: int, count: int = 64,
        lr: float = 3e-3) -> None:
    rng = Rng(1)
    opt = torch.optim.Adam(model.parameters(), lr)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    losses = []
    for t in range(1, steps + 1):
        loss = loss_of(model, *batch(kind, tokens, size, count, rng))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
        losses.append(loss.item())
        if t % 500 == 0:
            print(f"{kind} {t}/{steps} loss {np.mean(losses[-500:]):.3f}", flush=True)


def held_out_loss(model: Model, kind: Kind, tokens: list[int], size: int, count: int = 40
                  ) -> float:
    rng = Rng(2)
    with torch.no_grad():
        return float(np.mean([loss_of(model, *batch(kind, tokens, size, 64, rng, LONGEST)).item()
                              for _ in range(count)]))


def main(argv: list[str], size: int = SIZE) -> None:
    torch.set_num_threads(2)
    kind = cast(Kind, argv[0])
    train, held_out, known = read(Path(argv[1]), size)
    torch.manual_seed(0)
    model = Model(size)
    fit(model, kind, train, size, int(argv[3]) if len(argv) > 3 else 8000)
    loss = held_out_loss(model, kind, held_out, size)
    params = model.export()
    save_weights(Path(argv[2]), params, int8=tuple(k for k, v in params.items() if v.ndim == 2),
                 vocabulary=[*known, *SPECIAL], held_out_loss=round(loss, 4))
    print(f"{kind} held-out loss {loss:.4f} nats per target")


if __name__ == "__main__":
    main(sys.argv[1:])
