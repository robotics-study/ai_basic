"""Numbers on the page about reasoning and test-time compute.

    python -m ai.language.measure_reasoning <folder with addition_*.bin> [problems]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from ai.attention.train_transformer import Transformer
from ai.foundations.rng import Rng
from ai.language.reasoning import (
    DIGITS,
    Format,
    answer,
    best_of,
    carry_chain,
    length,
    prompt,
    steps,
    vote,
)
from ai.language.train_reasoning import extend, problems, read, sample

FORMATS: tuple[Format, ...] = ("direct", "scratchpad")
COUNTS = (1, 3, 5, 9, 17, 33, 65)
SAMPLES = 128                    # drawn once per problem, then resampled


def right(model: Transformer, kind: Format, pairs: list[tuple[int, int]], temperature: float,
          generator: torch.Generator | None = None) -> np.ndarray:
    written = sample(model, pairs, kind, temperature, generator)
    return np.array([answer(w) == a + b for w, (a, b) in zip(written, pairs, strict=True)])


def with_chain(count: int, chain: int, seed: int) -> list[tuple[int, int]]:
    """Problems whose longest carry chain has the given length."""
    out: list[tuple[int, int]] = []
    while len(out) < count:
        out += [p for p in problems(4096, seed) if carry_chain(*p) == chain]
        seed += 1
    return out[:count]


def corrupted(a: int, b: int, step: int) -> tuple[str, int]:
    """The start of a scratchpad with a wrong digit in one step, and the answer that follows it."""
    written = steps(a, b)[: step + 1]
    wrong = (int(written[-1][-1]) + 5) % 10
    written[-1] = f"{written[-1][:-1]}{wrong}"
    truth = f"{a + b:0{DIGITS + 1}d}"
    place = DIGITS - step
    return prompt(a, b) + ",".join(written), int(truth[:place] + str(wrong) + truth[place + 1:])


def follow(model: Transformer, pairs: list[tuple[int, int]], step: int) -> tuple[float, float]:
    """After a wrong digit: share of answers that repeat it, and share that are still right."""
    starts, implied = zip(*(corrupted(a, b, step) for a, b in pairs), strict=True)
    got = [answer(w) for w in extend(model, list(starts), length("scratchpad"), 0)]
    return (float(np.mean([g == w for g, w in zip(got, implied, strict=True)])),
            float(np.mean([g == a + b for g, (a, b) in zip(got, pairs, strict=True)])))


def aggregate(answers: np.ndarray, truth: np.ndarray, n: int, rng: Rng) -> tuple[float, float]:
    """Accuracy of the vote and of a perfect verifier over n of the drawn answers."""
    voted = found = 0
    for row, t in zip(answers.tolist(), truth.tolist(), strict=True):
        chosen = [row[i] for i in rng.permutation(len(row))[:n]]
        voted += vote([a if a >= 0 else None for a in chosen]) == t
        found += t in chosen
    return voted / len(truth), found / len(truth)


def main(argv: list[str], count: int = 2000, sampled: int = 300) -> None:
    torch.set_num_threads(2)
    count = int(argv[1]) if len(argv) > 1 else count
    models = {k: read(Path(argv[0]) / f"addition_{k}.bin", k) for k in FORMATS}
    pairs = problems(count, 0)
    print(f"{count} random problems: greedy, then sampled at temperature 1")
    for kind, model in models.items():
        print(kind, f"{right(model, kind, pairs, 0).mean():.4f}",
              f"{right(model, kind, pairs, 1, torch.Generator().manual_seed(0)).mean():.4f}")
    print("longest carry chain: greedy accuracy", *FORMATS)
    for chain in range(DIGITS + 1):
        chosen = with_chain(count // 2, chain, 1000)
        print(chain, *(f"{right(m, k, chosen, 0).mean():.4f}" for k, m in models.items()))
    print("wrong digit in step 1..5: answer repeats it, answer is right")
    for step in range(DIGITS):
        copied, correct = follow(models["scratchpad"], pairs[:200], step)
        print(step + 1, f"{copied:.3f} {correct:.3f}")
    asked = pairs[:sampled]
    truth = np.array([a + b for a, b in asked])
    for kind, temperature in (("direct", 1.0), ("scratchpad", 1.0), ("scratchpad", 1.5)):
        chosen_kind: Format = "direct" if kind == "direct" else "scratchpad"
        generator = torch.Generator().manual_seed(1)
        repeated = [p for p in asked for _ in range(SAMPLES)]
        written = sample(models[chosen_kind], repeated, chosen_kind, temperature, generator)
        found = [answer(w) for w in written]
        answers = np.array([-1 if a is None else a for a in found]).reshape(-1, SAMPLES)
        share = (answers == truth[:, None]).mean(1)
        print(f"{kind} T={temperature}: mean p {share.mean():.3f}, p = 0 for "
              f"{(share == 0).mean():.3f}, p < 1/2 for {(share < 0.5).mean():.3f} of the problems")
        print("N, vote, verifier, mean of 1-(1-p)^N, 1-(1-mean p)^N")
        rng = Rng(5)
        for n in COUNTS:
            voted, best = aggregate(answers, truth, n, rng)
            print(n, f"{voted:.3f} {best:.3f} {np.mean([best_of(p, n) for p in share]):.3f} "
                  f"{best_of(float(share.mean()), n):.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
