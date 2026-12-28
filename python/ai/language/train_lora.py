"""Fine-tune the pretrained language model to write one sentence with requested words.

    python -m ai.language.train_lora <text file> <story_llm.bin> <output.bin> [steps]

The output holds one adapter for each rank. The other variants are only measured, see
measure_lora.
"""

from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from ai.core import Params, load_weights, save_weights
from ai.foundations.rng import Rng
from ai.language.bpe import END, Tokenizer
from ai.language.lora import IGNORE, example, instruction
from ai.language.train_llm import Block, LanguageModel
from ai.sequence import ngram

RANKS = (1, 2, 4, 8)
TARGETS = ("q", "v")             # the matrices adapted in the paper
ALPHA = 8.0                      # the update is multiplied by ALPHA / rank
LENGTHS = (8, 20)                # words of an answer, shortest and longest
COMMON, RARE = 60, 1500          # frequency ranks between which the requested words lie


@dataclass
class Task:
    words: list[str]
    answer: str


class Low(nn.Module):
    """A frozen linear layer plus a trained update of rank r."""

    def __init__(self, base: nn.Linear, rank: int) -> None:
        super().__init__()
        self.base, self.scale = base, ALPHA / rank
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / base.in_features**0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T


class PrefixBlock(Block):
    """A block whose attention also reads trained keys and values that belong to no token."""

    def add_prefix(self, count: int) -> None:
        groups = self.k.out_features // self.size
        self.prefix = nn.ParameterList(
            nn.Parameter(0.1 * torch.randn(1, groups, count, self.size)) for _ in range(2))

    def attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        k, v = (torch.cat([p.expand(len(x), -1, -1, -1), x], 2).repeat_interleave(self.share, 1)
                for p, x in zip(self.prefix, (k, v), strict=True))
        n = q.shape[2]
        mask = torch.ones(n, k.shape[2], dtype=torch.bool).tril(k.shape[2] - n)
        return nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def pretrained(params: Params) -> LanguageModel:
    model = LanguageModel(len(params["token"]))
    with torch.no_grad():
        for name, value in zip(model.export(), model.parameters(), strict=True):
            value.copy_(torch.from_numpy(params[name]))
    return model


def add_lora(model: LanguageModel, rank: int) -> None:
    for p in model.parameters():
        p.requires_grad_(False)
    for block in model.blocks:
        for name in TARGETS:
            setattr(block, name, Low(getattr(block, name), rank))


def add_prefix(model: LanguageModel, count: int) -> None:
    for p in model.parameters():
        p.requires_grad_(False)
    for block in model.blocks:
        assert isinstance(block, Block)
        block.__class__ = PrefixBlock
        assert isinstance(block, PrefixBlock)
        block.add_prefix(count)


def adapter(model: LanguageModel) -> Params:
    """The matrices A and B as b0.q.A, b0.q.B, ..."""
    return {k.replace("blocks.", "b"): v.detach().double().numpy()
            for k, v in model.named_parameters() if k.endswith((".A", ".B"))}


def tasks(text: str, limit: int, seed: int) -> list[Task]:
    """One sentence per story, with three of its less frequent words as the request."""
    rng = Rng(seed)
    known = ngram.vocabulary(ngram.words(text), RARE)
    allowed = {w for w in known[COMMON:] if w.isalpha()}
    out: list[Task] = []
    for story in (" ".join(s.split()) for s in text.split(END)):
        if len(out) == limit:
            break
        # Quoted speech is left out, since cutting it at a full stop leaves open quotes.
        parts = [p.strip() for p in re.findall(r'[^.!?"]+[.!?]', story)]
        parts = [p for p in parts if p[:1].isupper() and LENGTHS[0] <= len(p.split()) <= LENGTHS[1]
                 and len(set(ngram.words(p)) & allowed) >= 3]
        if parts:
            answer = parts[int(rng.uniform() * len(parts))]
            found = sorted(set(ngram.words(answer)) & allowed)
            out.append(Task([found[i] for i in rng.permutation(len(found))[:3]], answer))
    return out


def collate(chosen: list[Task], tokenizer: Tokenizer, mask_prompt: bool = True
            ) -> tuple[Tensor, Tensor]:
    pairs = [example(tokenizer, instruction(t.words), t.answer) for t in chosen]
    n = max(len(x) for x, _ in pairs)
    x = torch.zeros(len(pairs), n, dtype=torch.long)
    y = torch.full((len(pairs), n), IGNORE)
    for i, (tokens, targets) in enumerate(pairs):
        x[i, : len(tokens)] = torch.tensor(tokens)
        y[i, : len(targets)] = torch.tensor(targets if mask_prompt
                                            else [*tokens[1:], targets[-1]])
    return x, y


def loss_of(model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
    return nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=IGNORE)


def fit(model: LanguageModel, data: list[Task], tokenizer: Tokenizer, steps: int, lr: float,
        batch: int = 32, mask_prompt: bool = True) -> float:
    """Train the parameters that are not frozen. Return the seconds used."""
    rng, began = Rng(3), time.time()
    chosen = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(chosen, lr)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    losses = []
    for t in range(1, steps + 1):
        pick = [data[int(rng.uniform() * len(data))] for _ in range(batch)]
        loss = loss_of(model, *collate(pick, tokenizer, mask_prompt))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(chosen, 1.0)
        opt.step()
        plan.step()
        losses.append(loss.item())
        if t % 100 == 0:
            print(f"{t}/{steps} loss {np.mean(losses[-100:]):.3f} {time.time() - began:.0f} s",
                  flush=True)
    return time.time() - began


def prepare(argv: list[str]) -> tuple[Params, Tokenizer, list[Task], list[Task]]:
    """Weights, tokenizer, training tasks, and tasks from the last tenth of the text."""
    torch.set_num_threads(2)
    text = Path(argv[0]).read_text()
    params, about = load_weights(Path(argv[1]))
    merges = [(str(a), str(b)) for a, b in about["merges"]]  # type: ignore[attr-defined]
    tokenizer = Tokenizer(merges)
    cut = len(text) * 9 // 10
    return (params, tokenizer, tasks(text[:cut], 12000, 0),
            tasks(text[cut:], 400, 1))


def main(argv: list[str], ranks: tuple[int, ...] = RANKS) -> None:
    params, tokenizer, train, _ = prepare(argv)
    steps = int(argv[3]) if len(argv) > 3 else 4000
    out: Params = {}
    for rank in ranks:
        torch.manual_seed(0)
        model = pretrained(params)
        add_lora(model, rank)
        fit(model, train, tokenizer, steps, 5e-3)
        out |= {f"r{rank}.{k}": v for k, v in adapter(model).items()}
    save_weights(Path(argv[2]), out, ranks=list(ranks), alpha=ALPHA)


if __name__ == "__main__":
    main(sys.argv[1:])
