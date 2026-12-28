"""Numbers on the page about pretrained transformers.

    python -m ai.attention.measure_pretraining <text file> <folder with pretrained_*.bin> [seeds]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from ai.attention.pretraining import (
    Kind,
    fill_masked,
    fill_next,
    fill_span,
    rescore,
)
from ai.attention.train_pretraining import Model, held_out_loss, restore
from ai.core import Params, load_weights
from ai.foundations.rng import Rng
from ai.sequence.ngram import encode, words
from ai.sequence.train_embeddings import read

KINDS: tuple[Kind, ...] = ("masked", "causal", "span")
LABELS = (200, 1000, 5000)       # labeled pairs used for fine-tuning


def sentences(text: str, known: list[str], shortest: int = 6, longest: int = 20
              ) -> list[list[list[int]]]:
    """Sentences of each story that end with a full stop and contain no unknown word."""
    out = []
    for story in text.split("<|endoftext|>"):
        parts = [encode(words(s + "."), known) for s in story.replace("\n", " ").split(".")]
        out.append([p if shortest <= len(p) <= longest and 0 not in p else [] for p in parts])
    return out


def blanks(stories: list[list[list[int]]], count: int, seed: int) -> list[tuple[list[int], int]]:
    """One blank at a random position of a random sentence, neither first nor last."""
    rng = Rng(seed)
    flat = [s for story in stories for s in story if s]
    chosen = [flat[int(rng.uniform() * len(flat))] for _ in range(count)]
    return [(s, 1 + int(rng.uniform() * (len(s) - 2))) for s in chosen]


def fill_accuracy(models: dict[Kind, Params], asked: list[tuple[list[int], int]], size: int
                  ) -> dict[str, tuple[float, float]]:
    """Share of blanks whose most probable word is the original, and its mean -log p."""
    rows: dict[str, list[tuple[bool, float]]] = {}
    for text, blank in asked:
        word = text[blank]
        for name, p in (("masked", fill_masked(models["masked"], text, blank, size)),
                        ("causal, left context", fill_next(models["causal"], text, blank, size)),
                        ("span", fill_span(models["span"], text, blank, size))):
            rows.setdefault(name, []).append((int(np.argmax(p)) == word, -float(np.log(p[word]))))
        # All words are compared, so this is the exact conditional of the causal model.
        scored = dict(rescore(models["causal"], text, blank, size, size))
        rows.setdefault("causal, whole sentence", []).append(
            (max(scored, key=scored.__getitem__) == word, -float(np.log(scored[word]))))
    return {k: (float(np.mean([r[0] for r in v])), float(np.mean([r[1] for r in v])))
            for k, v in rows.items()}


def pairs(stories: list[list[list[int]]], count: int, seed: int
          ) -> list[tuple[list[int], list[int], int]]:
    """Two sentences and the label 1 if the second follows the first in the same story.

    Otherwise the second one comes from a random other place.
    """
    rng = Rng(seed)
    follow = [(a, b) for story in stories for a, b in zip(story, story[1:], strict=False)
              if a and b]
    out = []
    for _ in range(count):
        first, second = follow[int(rng.uniform() * len(follow))]
        label = int(rng.uniform() < 0.5)
        if not label:
            second = follow[int(rng.uniform() * len(follow))][1]
        out.append((first, second, label))
    return out


class Classifier(nn.Module):
    """A linear layer on the mean of the final states of all positions."""

    def __init__(self, model: Model, causal: bool) -> None:
        super().__init__()
        self.model, self.causal = model, causal
        self.head = nn.Linear(model.token.embedding_dim, 1)

    def forward(self, x: Tensor, length: Tensor) -> Tensor:
        n = x.shape[1]
        real = torch.arange(n) < length[:, None]
        mask = (torch.ones(n, n, dtype=torch.bool).tril() if self.causal else
                real[:, None, None].expand(-1, 1, n, -1))
        states = self.model.states(x, mask) * real[:, :, None]
        return self.head(states.sum(1) / length[:, None])[:, 0]


def collate(rows: list[tuple[list[int], list[int], int]]) -> tuple[Tensor, Tensor, Tensor]:
    length = torch.tensor([len(a) + len(b) for a, b, _ in rows])
    x = torch.zeros(len(rows), int(length.max()), dtype=torch.long)
    for i, (a, b, _) in enumerate(rows):
        x[i, : len(a) + len(b)] = torch.tensor(a + b)
    return x, length, torch.tensor([float(y) for *_, y in rows])


def fine_tune(start: Params | None, causal: bool, train: list[tuple[list[int], list[int], int]],
              test: list[tuple[list[int], list[int], int]], size: int, seed: int,
              steps: int = 600) -> float:
    """Accuracy on `test`. Without `start` the network begins from random weights."""
    torch.manual_seed(seed)
    net = Classifier(Model(size) if start is None else restore(start, size), causal)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = Rng(seed)
    for _ in range(steps):
        x, length, y = collate([train[int(rng.uniform() * len(train))] for _ in range(32)])
        loss = nn.functional.binary_cross_entropy_with_logits(net(x, length), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    with torch.no_grad():
        right = [((net(x, length) > 0) == (y > 0.5)).float().mean()
                 for x, length, y in (collate(test[i : i + 250]) for i in range(0, len(test), 250))]
    return float(torch.stack(right).mean())


def main(argv: list[str], asked: int = 1000, tests: int = 4000,
         labels: tuple[int, ...] = LABELS) -> None:
    torch.set_num_threads(2)
    folder, seeds = Path(argv[1]), int(argv[2]) if len(argv) > 2 else 3
    loaded = {k: load_weights(folder / f"pretrained_{k}.bin") for k in KINDS}
    models: dict[Kind, Params] = {k: loaded[k][0] for k in KINDS}
    names = loaded["masked"][1]["vocabulary"]
    assert isinstance(names, list)
    size = len(names) - 6
    _, held_out, known = read(Path(argv[0]), size)
    print("held-out loss in nats per target, windows of 64 words")
    for kind in KINDS:
        loss = held_out_loss(restore(models[kind], size), kind, held_out, size)
        print(kind, f"{loss:.4f}")
    text = Path(argv[0]).read_text()
    cut = len(text) * 9 // 10
    test_stories = sentences(text[cut:], known)
    print(f"{asked} blanks: accuracy, mean negative log-likelihood")
    for name, (right, loss) in fill_accuracy(models, blanks(test_stories, asked, 0), size).items():
        print(name, f"{right:.3f} {loss:.3f}")
    train_stories, test = sentences(text[:cut], known), pairs(test_stories, tests, 1)
    print("consecutive or random sentence: labels, then mean and range of the accuracy")
    for count in labels:
        train = pairs(train_stories, count, 2)
        for name, start, causal in (("random", None, False), ("masked", models["masked"], False),
                                    ("causal", models["causal"], True)):
            got = [fine_tune(start, causal, train, test, size, s) for s in range(seeds)]
            print(count, name, f"{np.mean(got):.3f} [{min(got):.3f}, {max(got):.3f}]", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
