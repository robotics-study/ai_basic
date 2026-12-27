"""Train the command model with and without attention, and compare them by command length.

    python -m ai.attention.train_commands <output.bin> [steps]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from ai.attention.commands import SYMBOLS, WORDS, execute, sample
from ai.core import Params, save_weights

LONGEST = 6  # clauses in a training command
TESTED = range(1, 9)
IGNORE = -100


class Seq2Seq(nn.Module):
    def __init__(self, hidden: int, attention: bool) -> None:
        super().__init__()
        self.attention = attention
        self.enc = nn.LSTM(len(WORDS), hidden, batch_first=True)
        self.dec = nn.LSTMCell(len(SYMBOLS) + hidden, hidden)
        self.q, self.k, self.v = (nn.Linear(hidden, hidden, bias=False) for _ in range(3))
        self.head = nn.Linear(hidden, len(SYMBOLS))

    def forward(self, words: Tensor, lengths: Tensor, actions: Tensor | None, limit: int) -> Tensor:
        """Scores for every step. Without the true actions, feed back the model's own choice."""
        states, _ = self.enc(one_hot(words, len(WORDS)))
        rows = torch.arange(len(words), device=words.device)
        # Padding follows the last word, so stop each encoder at its own length.
        packed = nn.utils.rnn.pack_padded_sequence(
            one_hot(words, len(WORDS)), lengths.cpu(), batch_first=True, enforce_sorted=False)
        c = self.enc(packed)[1][1][0]
        s = states[rows, lengths - 1]
        hidden = torch.arange(words.shape[1], device=words.device)[None] >= lengths[:, None]
        keys, values = self.k(states), self.v(states)
        last = torch.full((len(words),), len(SYMBOLS) - 1, device=words.device)
        out = []
        for t in range(limit):
            score = (keys @ self.q(s)[:, :, None])[:, :, 0] / keys.shape[2] ** 0.5
            weights = score.masked_fill(hidden, -torch.inf).softmax(1)
            context = (weights[:, None] @ values)[:, 0]
            if not self.attention:
                context = torch.zeros_like(context)
            s, c = self.dec(torch.cat([one_hot(last, len(SYMBOLS)), context], 1), (s, c))
            out.append(self.head(s))
            last = out[-1].argmax(1) if actions is None else actions[:, t].clamp(min=0)
        return torch.stack(out, 1)

    def export(self) -> Params:
        p = {k: v.detach().cpu().double().numpy() for k, v in self.named_parameters()}
        mixed = p["dec.weight_ih"]
        return {
            "enc.W": p["enc.weight_ih_l0"], "enc.U": p["enc.weight_hh_l0"],
            "enc.b": p["enc.bias_ih_l0"] + p["enc.bias_hh_l0"],
            "Wq": p["q.weight"], "Wk": p["k.weight"], "Wv": p["v.weight"],
            "dec.W": mixed[:, : len(SYMBOLS)], "dec.C": mixed[:, len(SYMBOLS) :],
            "dec.U": p["dec.weight_hh"], "dec.b": p["dec.bias_ih"] + p["dec.bias_hh"],
            "V": p["head.weight"], "c": p["head.bias"],
        }


def one_hot(x: Tensor, size: int) -> Tensor:
    return nn.functional.one_hot(x, size).float()


def batch(rng: np.random.Generator, size: int, clauses: int | None) -> tuple[Tensor, ...]:
    commands = [sample(rng, clauses or int(rng.integers(1, LONGEST + 1))) for _ in range(size)]
    x = [torch.tensor([WORDS.index(w) for w in [*c, "."]]) for c in commands]
    y = [torch.tensor([SYMBOLS.index(a) for a in [*execute(c), "."]]) for c in commands]
    pad = nn.utils.rnn.pad_sequence
    return (pad(x, batch_first=True, padding_value=len(WORDS) - 1),
            torch.tensor([len(row) for row in x]),
            pad(y, batch_first=True, padding_value=IGNORE))


def train(attention: bool, steps: int, hidden: int = 64, size: int = 128) -> Seq2Seq:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = Seq2Seq(hidden, attention)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for t in range(1, steps + 1):
        x, n, y = batch(rng, size, None)
        loss = nn.functional.cross_entropy(
            model(x, n, y, y.shape[1]).flatten(0, 1), y.flatten(), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
        if t % 500 == 0:
            print(f"attention={attention} {t}/{steps} loss {loss.item():.4f}", flush=True)
    return model


def exact_match(model: Seq2Seq, clauses: int, trials: int = 1000) -> float:
    """The share of new commands whose whole action sequence is right."""
    x, n, y = batch(np.random.default_rng(1000 + clauses), trials, clauses)
    with torch.no_grad():
        got = model(x, n, None, y.shape[1]).argmax(2)
    return float(((got == y) | (y == IGNORE)).all(1).float().mean())


def main(argv: list[str]) -> None:
    steps = int(argv[1]) if len(argv) > 1 else 4000
    table = {}
    for attention in (False, True):
        model = train(attention, steps)
        table[attention] = [round(exact_match(model, n), 3) for n in TESTED]
        print(f"attention={attention} exact match by clauses {table[attention]}", flush=True)
    save_weights(Path(argv[0]), model.export(), words=WORDS, symbols=SYMBOLS,
                 exact_match=table[True], without_attention=table[False])


if __name__ == "__main__":
    main(sys.argv[1:])
