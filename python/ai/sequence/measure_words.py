"""Numbers on the page about language modeling and word embeddings.

    python -m ai.sequence.measure_words <text file> [ngrams] [neural] [pmi] [analogies]
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np

from ai.sequence import embeddings
from ai.sequence.embeddings import Array
from ai.sequence.ngram import Method, NGram
from ai.sequence.train_embeddings import NEGATIVES, POWER, WIDTH, WINDOW, fit, read, start
from ai.sequence.train_neural_lm import perplexity, train

VALUES: dict[Method, tuple[float, ...]] = {
    "mle": (0,), "add": (1, 0.1, 0.01, 0.001), "interpolation": (0.5, 0.6, 0.7, 0.8, 0.9),
    "kneser-ney": (0.5, 0.6, 0.7, 0.8, 0.9)}

# Pairs in the same relation. Every ordered pair of rows of a group is one question.
RELATIONS = {
    "gender": "boy girl, he she, his her, father mother, dad mom, man woman, king queen, "
              "brother sister, prince princess, grandpa grandma",
    "plural": "cat cats, dog dogs, bird birds, tree trees, toy toys, flower flowers, car cars, "
              "friend friends, ball balls, apple apples, rock rocks, book books",
    "past tense": "go went, see saw, find found, run ran, eat ate, want wanted, play played, "
                  "look looked, say said, help helped, take took, make made"}


def questions(known: list[str], pairs: str) -> list[tuple[int, int, int, int]]:
    index = {w: i for i, w in enumerate(known)}
    rows = [[index[w] for w in pair.split()] for pair in pairs.split(", ")
            if all(w in index for w in pair.split())]
    return [(a, b, c, d) for a, b in rows for c, d in rows if a != c]


def accuracy(vectors: Array, asked: list[tuple[int, int, int, int]], exclude: bool) -> float:
    """Share of questions whose first answer is right. Usually the three given words are skipped."""
    right = [embeddings.nearest(vectors, embeddings.analogy(vectors, a, b, c), 1,
                                (a, b, c) if exclude else ())[0][0] == d for a, b, c, d in asked]
    return float(np.mean(right))


def ngrams(tokens: list[int], held_out: list[int], size: int, highest: int = 5) -> None:
    half = len(held_out) // 2
    print("order", "method", "value", "perplexity")
    for order in range(1, highest + 1):
        model = NGram(tokens, order, size)
        for method, values in VALUES.items():
            # The value is chosen on the first half of the held-out text and tested on the second.
            best = min(values, key=lambda v: model.perplexity(held_out[:half], method, v))
            print(order, method, best, f"{model.perplexity(held_out[half:], method, best):.2f}")
        seen = model.raw[-1].counts
        test = list(zip(*(held_out[half + i:] for i in range(order)), strict=False))
        unseen = np.mean([gram not in seen for gram in test])
        print(order, "distinct n-grams", len(seen), "unseen in the test text", f"{unseen:.4f}",
              "training perplexity", f"{model.perplexity(tokens[:half], 'mle'):.2f}")


def neural(tokens: list[int], held_out: list[int], size: int, steps: int = 6000) -> None:
    half = len(held_out) // 2
    print("context", "parameters", "perplexity")
    for context in (2, 4):
        model = train(tokens, size, context, steps)
        n = sum(p.numel() for p in model.parameters())
        print(context, n, f"{perplexity(model, held_out[half:]):.2f}", flush=True)


def pmi(pairs: Array, steps: int = 1000) -> None:
    want = embeddings.shifted_pmi(pairs, embeddings.noise(pairs, POWER), NEGATIVES)
    seen = pairs > 0
    print("width", "loss", "rms difference to the shifted PMI", "correlation")
    for width in (16, 64, 256):
        tables, losses = fit(pairs, width, steps)
        got = (tables["words"] @ tables["contexts"].T)[seen]
        weight = pairs[seen] / pairs.sum()
        rms = np.sqrt((weight * (got - want[seen]) ** 2).sum())
        r = np.corrcoef(got, want[seen])[0, 1]
        print(width, f"{losses[-1]:.4f}", f"{rms:.3f}", f"{r:.3f}", flush=True)
    s = np.where(seen, want, -np.inf)
    q = NEGATIVES * pairs.sum(1, keepdims=True) * embeddings.noise(pairs, POWER)
    least = (pairs * np.logaddexp(0, -np.where(seen, s, 0)) + q * np.logaddexp(0, s)).sum()
    print("minimum over all score tables", f"{least / pairs.sum():.4f}")


def analogies(pairs: Array, known: list[str], steps: int = 1000, width: int = WIDTH) -> None:
    sgns = fit(pairs, width, steps)[0]["words"]
    first = start(len(pairs), width + 2, 0)
    first["words"][:, -1] = 1
    first["contexts"][:, -2] = 1
    counts = embeddings.fit(partial(embeddings.glove, pairs=pairs), first, steps, 0.02)[0]
    # The authors of GloVe use the sum of the two vectors of a word.
    both = counts["words"][:, :width] + counts["contexts"][:, :width]
    print("relation", "questions", "SGNS", "SGNS without exclusion", "GloVe",
          "GloVe without exclusion")
    for name, listed in RELATIONS.items():
        asked = questions(known, listed)
        if asked:
            print(name, len(asked), *(f"{accuracy(v, asked, e):.3f}" for v in (sgns, both)
                                      for e in (True, False)))


def main(argv: list[str]) -> None:
    tokens, held_out, known = read(Path(argv[0]))
    chosen = argv[1:] or ["ngrams", "neural", "pmi", "analogies"]
    pairs = embeddings.cooccurrence(tokens, len(known), WINDOW)
    if "ngrams" in chosen:
        ngrams(tokens, held_out, len(known))
    if "neural" in chosen:
        neural(tokens, held_out, len(known))
    if "pmi" in chosen:
        pmi(pairs)
    if "analogies" in chosen:
        analogies(pairs, known)


if __name__ == "__main__":
    main(sys.argv[1:])
