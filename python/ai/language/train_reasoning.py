"""Train the same transformer on additions with and without a scratchpad.

    python -m ai.language.train_reasoning direct|scratchpad <output.bin> [steps] [blocks]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn

from ai.attention.train_transformer import Transformer, load
from ai.core import load_weights, save_weights
from ai.language.reasoning import ALPHABET, DIGITS, HEADS, Format, encode, length, prompt, solution

WIDTH = 64
DEPTH = 1                        # one block, so that depth limits what a single token can use
START = len(prompt(0, 0))        # the prompt does not enter the loss


def model_for(kind: Format, depth: int = DEPTH) -> Transformer:
    return Transformer(WIDTH, HEADS, depth, len(ALPHABET), length(kind))


def problems(count: int, seed: int) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    return [(int(a), int(b)) for a, b in rng.integers(0, 10**DIGITS, (count, 2))]


def rows(pairs: list[tuple[int, int]], kind: Format) -> Tensor:
    return torch.tensor([encode(prompt(a, b) + solution(a, b, kind)) for a, b in pairs])


def train(kind: Format, steps: int, depth: int = DEPTH, batch: int = 256, lr: float = 2e-3
          ) -> Transformer:
    torch.manual_seed(0)
    model = model_for(kind, depth)
    opt = torch.optim.Adam(model.parameters(), lr)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    losses = []
    for t in range(1, steps + 1):
        # Seeds below 10^6 are kept for measurements. A repeated problem has probability 1e-10.
        x = rows(problems(batch, 10**6 + t), kind)
        scores = model(x[:, :-1])[:, START - 1:]
        loss = nn.functional.cross_entropy(scores.flatten(0, 1), x[:, START:].flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
        losses.append(loss.item())
        if t % 500 == 0:
            print(f"{kind} {t}/{steps} loss {np.mean(losses[-500:]):.4f}", flush=True)
    return model


def read(path: Path, kind: Format) -> Transformer:
    params, _ = load_weights(path)
    model = model_for(kind, sum(k.endswith(".q") for k in params))
    load(model, params)
    return model


def extend(model: Transformer, texts: list[str], size: int, temperature: float,
           generator: torch.Generator | None = None) -> list[str]:
    """Write until every text has `size` characters. All texts must have the same length."""
    x = torch.tensor([encode(text) for text in texts])
    with torch.no_grad():
        while x.shape[1] < size:
            scores = model(x)[:, -1]
            if temperature:
                chosen = torch.multinomial((scores / temperature).softmax(-1), 1,
                                           generator=generator)
            else:
                chosen = scores.argmax(-1, keepdim=True)
            x = torch.cat([x, chosen], 1)
    return ["".join(ALPHABET[c] for c in row) for row in x.tolist()]


def sample(model: Transformer, pairs: list[tuple[int, int]], kind: Format, temperature: float,
           generator: torch.Generator | None = None, batch: int = 4096) -> list[str]:
    """Complete every problem once. The same rule as reasoning.complete, for whole batches."""
    texts = [prompt(a, b) for a, b in pairs]
    return [row for i in range(0, len(texts), batch)
            for row in extend(model, texts[i : i + batch], length(kind), temperature, generator)]


def main(argv: list[str]) -> None:
    torch.set_num_threads(2)
    kind = cast(Format, argv[0])
    steps = int(argv[2]) if len(argv) > 2 else 5000
    params = train(kind, steps, int(argv[3]) if len(argv) > 3 else DEPTH).export()
    save_weights(Path(argv[1]), params, int8=tuple(k for k, v in params.items() if v.ndim == 2),
                 alphabet=ALPHABET, heads=HEADS, format=kind)


if __name__ == "__main__":
    main(sys.argv[1:])
