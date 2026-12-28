"""Numbers on the page about instruction tuning.

    python -m ai.language.measure_lora <text file> <story_llm.bin> <adapters.bin> [steps]

Trains the variants that the page compares with the stored adapters.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from ai.core import Params, load_weights
from ai.language.bpe import Tokenizer
from ai.language.lora import instruction, merge, singular_values, template, used
from ai.language.train_llm import LanguageModel
from ai.language.train_lora import (
    ALPHA,
    Task,
    add_lora,
    add_prefix,
    collate,
    fit,
    loss_of,
    prepare,
    pretrained,
)

PREFIX = 16


def held_out_loss(model: LanguageModel, tasks: list[Task], tokenizer: Tokenizer) -> float:
    """Mean loss per token of the reference answers."""
    total = count = 0.0
    with torch.no_grad():
        for i in range(0, len(tasks), 20):
            x, y = collate(tasks[i : i + 20], tokenizer)
            n = float((y >= 0).sum())
            total += float(loss_of(model, x, y)) * n
            count += n
    return total / count


def write(model: LanguageModel, tokenizer: Tokenizer, requests: list[list[str]], length: int,
          temperature: float = 0.7) -> list[tuple[str, bool]]:
    """One sampled answer per request, and whether it ended before `length` tokens."""
    generator = torch.Generator().manual_seed(0)
    # Prompts of equal length can be extended together.
    prompts = [tokenizer.encode(template(instruction(w))) for w in requests]
    done: dict[int, tuple[str, bool]] = {}
    for n in sorted({len(p) for p in prompts}):
        rows = [i for i, p in enumerate(prompts) if len(p) == n]
        x = torch.tensor([prompts[i] for i in rows])
        with torch.no_grad():
            for _ in range(length):
                p = (model(x)[:, -1] / temperature).softmax(-1)
                x = torch.cat([x, torch.multinomial(p, 1, generator=generator)], 1)
        for i, row in zip(rows, x[:, n:].tolist(), strict=True):
            end = row.index(0) if 0 in row else len(row)
            done[i] = tokenizer.decode(row[:end]), end < len(row)
    return [done[i] for i in range(len(prompts))]


def report(name: str, model: LanguageModel, trained: int, tasks: list[Task],
           tokenizer: Tokenizer, answers: int, length: int) -> None:
    requests = [t.words for t in tasks[:answers]]
    written = write(model, tokenizer, requests, length)
    share = np.mean([used(w, text) for w, (text, _) in zip(requests, written, strict=True)])
    ended = np.mean([end for _, end in written])
    print(f"{name}: {trained} trained, loss {held_out_loss(model, tasks, tokenizer):.4f}, "
          f"requested words {share:.3f}, ended {ended:.3f}", flush=True)
    print("   ", repr(written[0][0][:160]), requests[0], flush=True)


def spectrum(base: Params, tuned: Params, name: str) -> str:
    s = np.linalg.svd(tuned[name] - base[name], compute_uv=False)
    energy = np.cumsum(s**2) / np.sum(s**2)
    return " ".join(f"{r}: {energy[r - 1]:.3f}" for r in (1, 2, 4, 8, 16, 32, 64))


def main(argv: list[str], answers: int = 400, length: int = 60) -> None:
    params, tokenizer, train, test = prepare(argv)
    steps = int(argv[3]) if len(argv) > 3 else 4000
    adapters, about = load_weights(Path(argv[2]))

    def show(name: str, model: LanguageModel, trained: int) -> None:
        report(name, model, trained, test, tokenizer, answers, length)

    show("pretrained", pretrained(params), 0)
    ranks = about["ranks"]
    assert isinstance(ranks, list)
    for r in ranks:
        one = {k.removeprefix(f"r{r}."): v for k, v in adapters.items() if k.startswith(f"r{r}.")}
        show(f"LoRA r={r}", pretrained(merge(params, one, ALPHA / r)),
             sum(v.size for v in one.values()))
        print("    singular values of the update of b0.q",
              np.round(ALPHA / r * singular_values(one["b0.q.A"], one["b0.q.B"]), 3))

    def tuned(add: int | None, lr: float, mask_prompt: bool = True) -> LanguageModel:
        torch.manual_seed(0)
        model = pretrained(params)
        if add == 0:
            add_prefix(model, PREFIX)
        elif add:
            add_lora(model, add)
        fit(model, train, tokenizer, steps, lr, mask_prompt=mask_prompt)
        return model

    def size(model: LanguageModel) -> int:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    model = tuned(4, 5e-3, mask_prompt=False)
    show("LoRA r=4, loss on the prompt too", model, size(model))
    model = tuned(0, 2e-2)
    show(f"prefix of {PREFIX}", model, size(model))
    model = tuned(None, 5e-4)
    show("all weights", model, size(model))
    full = model.export()
    for name in ("b0.q", "b3.v"):
        print("share of the squared update of", name, "in the first singular values:",
              spectrum(params, full, name))


if __name__ == "__main__":
    main(sys.argv[1:])
