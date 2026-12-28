"""The feed-forward language model of Bengio et al. (2003), trained with PyTorch.

    y = b + U tanh(d + H x),   x = the concatenated vectors of the last words

The direct connections from x to y, which the authors call optional, are left out.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn


class NeuralModel(nn.Module):
    def __init__(self, size: int, context: int, width: int = 64, hidden: int = 256) -> None:
        super().__init__()
        self.context = context
        self.table = nn.Embedding(size, width)
        self.hidden = nn.Linear(context * width, hidden)
        self.out = nn.Linear(hidden, size)

    def forward(self, x: Tensor) -> Tensor:
        return self.out(self.hidden(self.table(x).flatten(1)).tanh())


def windows(tokens: list[int], context: int) -> Tensor:
    """Every run of context + 1 words. The last column is the word to be predicted."""
    return torch.tensor(tokens).unfold(0, context + 1, 1)


def train(tokens: list[int], size: int, context: int, steps: int, batch: int = 1024,
          lr: float = 3e-3) -> NeuralModel:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = NeuralModel(size, context)
    rows = windows(tokens, context)
    opt = torch.optim.Adam(model.parameters(), lr)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        pick = rows[torch.from_numpy(rng.integers(0, len(rows), batch))]
        loss = nn.functional.cross_entropy(model(pick[:, :-1]), pick[:, -1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    return model


def perplexity(model: NeuralModel, tokens: list[int]) -> float:
    with torch.no_grad():
        parts = [nn.functional.cross_entropy(model(rows[:, :-1]), rows[:, -1], reduction="sum")
                 for rows in windows(tokens, model.context).split(8192)]
    return float((torch.stack(parts).sum() / (len(tokens) - model.context)).exp())
