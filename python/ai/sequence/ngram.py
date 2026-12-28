"""n-gram language models: maximum likelihood, add-k, interpolation and Kneser-Ney smoothing.

Every method except the first two mixes the estimate for a context with the estimate for the
context without its first word, down to the uniform distribution.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Literal

END = "<end>"                    # the end of a story, also the start of the next one
UNKNOWN = "<unk>"                # every word outside the vocabulary
WORD = re.compile(r"<\|endoftext\|>|[a-z]+(?:'[a-z]+)?|[.,!?\"]")
QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})

Method = Literal["mle", "add", "interpolation", "kneser-ney"]
Gram = tuple[int, ...]


def words(text: str) -> list[str]:
    """Lower-case words and punctuation marks."""
    found = WORD.findall(text.translate(QUOTES).lower())
    return [END if w == "<|endoftext|>" else w for w in found]


def vocabulary(tokens: list[str], size: int) -> list[str]:
    """The unknown word, then the most frequent words. Ties are broken alphabetically."""
    ranked = sorted(Counter(tokens).items(), key=lambda item: (-item[1], item[0]))
    return [UNKNOWN, *(w for w, _ in ranked[: size - 1])]


def encode(tokens: list[str], known: list[str]) -> list[int]:
    index = {w: i for i, w in enumerate(known)}
    return [index.get(w, 0) for w in tokens]


class Level:
    """Counts of the n-grams of one order, grouped by the context, the first n - 1 words."""

    def __init__(self, counts: Counter[Gram]) -> None:
        self.counts = counts
        self.total: Counter[Gram] = Counter()     # sum of the counts after each context
        self.distinct: Counter[Gram] = Counter()  # number of different words after each context
        for gram, n in counts.items():
            self.total[gram[:-1]] += n
            self.distinct[gram[:-1]] += 1


class NGram:
    def __init__(self, tokens: list[int], order: int, size: int) -> None:
        self.order, self.size = order, size
        self.raw = [Level(Counter(zip(*(tokens[i:] for i in range(n)), strict=False)))
                    for n in range(1, order + 1)]
        # Below the highest order Kneser-Ney counts the different words that precede an n-gram.
        self.preceded = [Level(Counter(gram[1:] for gram in higher.counts))
                         for higher in self.raw[1:]]

    def probability(self, context: Gram, word: int, method: Method, value: float) -> float:
        """p(word | context) for a context of order - 1 words.

        `value` is k of add-k, the weight of the higher order, or the discount. An unseen
        context has no maximum-likelihood estimate and is given probability 0.
        """
        if method in ("mle", "add"):
            level = self.raw[-1]
            k = value if method == "add" else 0
            total = level.total[context] + k * self.size
            return (level.counts[(*context, word)] + k) / total if total else 0
        p = 1 / self.size
        for n in range(1, self.order + 1):
            seen = context[self.order - n:]
            continuation = method == "kneser-ney" and n < self.order
            level = (self.preceded if continuation else self.raw)[n - 1]
            total = level.total[seen]
            if not total:
                break  # a longer context has not occurred either
            count = level.counts[(*seen, word)]
            if method == "interpolation":
                p = value * count / total + (1 - value) * p
            else:
                p = max(count - value, 0) / total + value * level.distinct[seen] / total * p
        return p

    def perplexity(self, tokens: list[int], method: Method, value: float = 0) -> float:
        """Over every word that has a complete context. Infinite if any probability is 0."""
        loss, n = 0.0, len(tokens) - self.order + 1
        for i in range(n):
            *context, word = tokens[i : i + self.order]
            p = self.probability(tuple(context), word, method, value)
            if p == 0:
                return math.inf
            loss -= math.log(p)
        return math.exp(loss / n)
