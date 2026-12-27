"""Train the character RNN and LSTM with PyTorch and export them for numpy and the browser.

    python -m ai.sequence.train_chars rnn|lstm <text file> <output.bin> [steps]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from ai.core import Params, save_weights

ALPHABET = "\n abcdefghijklmnopqrstuvwxyz.,!?'\""


def encode(text: str) -> Tensor:
    """Lower-case the text and drop every character outside the alphabet."""
    # The story separator is a marker, not words the model should learn to spell.
    text = text.replace("<|endoftext|>", "\n").lower()
    table = {c: i for i, c in enumerate(ALPHABET)}
    return torch.tensor([table[c] for c in text if c in table])


class CharModel(nn.Module):
    def __init__(self, kind: str, hidden: int) -> None:
        super().__init__()
        cell = {"rnn": nn.RNN, "lstm": nn.LSTM}[kind]
        self.cell = cell(len(ALPHABET), hidden, batch_first=True)
        self.head = nn.Linear(hidden, len(ALPHABET))

    def forward(self, x: Tensor) -> Tensor:
        out, _ = self.cell(nn.functional.one_hot(x, len(ALPHABET)).float())
        return self.head(out)

    def export(self) -> Params:
        p = {k: v.detach().cpu().double().numpy() for k, v in self.named_parameters()}
        # PyTorch keeps two bias vectors per cell and only ever adds them.
        return {
            "W": p["cell.weight_ih_l0"], "U": p["cell.weight_hh_l0"],
            "b": p["cell.bias_ih_l0"] + p["cell.bias_hh_l0"],
            "V": p["head.weight"], "c": p["head.bias"],
        }


def batch(data: Tensor, size: int, length: int, rng: np.random.Generator) -> tuple[Tensor, Tensor]:
    at = rng.integers(0, len(data) - length - 1, size)
    rows = torch.stack([data[i : i + length + 1] for i in at])
    return rows[:, :-1], rows[:, 1:]


def loss_of(model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
    return nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())


def fit(model: nn.Module, data: Tensor, steps: int, size: int = 128, length: int = 160,
        lr: float = 3e-3, device: str = "cpu", name: str = "model") -> float:
    """Train in place. Return the loss on the last tenth of the text, which it never trains on."""
    rng = np.random.default_rng(0)
    cut = len(data) * 9 // 10
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for t in range(1, steps + 1):
        x, y = (b.to(device) for b in batch(data[:cut], size, length, rng))
        loss = loss_of(model, x, y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
        if t % 500 == 0:
            print(f"{name} {t}/{steps} loss {loss.item():.3f}", flush=True)
    with torch.no_grad():
        held = [loss_of(model, *(b.to(device) for b in batch(data[cut:], size, length, rng)))
                for _ in range(20)]
    return float(torch.stack(held).mean())


def train(kind: str, data: Tensor, steps: int, hidden: int = 256, size: int = 128,
          length: int = 160, lr: float = 3e-3, device: str = "cpu") -> tuple[CharModel, float]:
    torch.manual_seed(0)
    model = CharModel(kind, hidden).to(device)
    return model, fit(model, data, steps, size, length, lr, device, kind)


def main(argv: list[str]) -> None:
    kind, source, out = argv[0], Path(argv[1]), Path(argv[2])
    steps = int(argv[3]) if len(argv) > 3 else 6000
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, held_out = train(kind, encode(source.read_text()), steps, device=device)
    save_weights(out, model.export(), alphabet=ALPHABET, held_out_loss=round(held_out, 4))
    print(f"{kind} held-out loss {held_out:.4f} nats per character")


if __name__ == "__main__":
    main(sys.argv[1:])
