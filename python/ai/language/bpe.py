"""Byte-pair encoding: a vocabulary of frequent character sequences, learned by merging pairs.

Text is first cut into words that keep their leading space, and merges never cross a word.
"""

from __future__ import annotations

import re
from collections import Counter

END = "<|endoftext|>"
WORD = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s")
BASE = ["\n", *map(chr, range(32, 127))]
QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
                        "\u2014": "-", "\u2013": "-"})


def clean(text: str) -> str:
    return "".join(c for c in text.translate(QUOTES) if c in BASE)


def merge(symbols: list[str], pair: tuple[str, str]) -> list[str]:
    out: list[str] = []
    for s in symbols:
        # A symbol that was just merged must not serve as the left half again.
        if out and (out[-1], s) == pair:
            out[-1] = s = "".join(pair)
            continue
        out.append(s)
    return out


def learn(text: str, size: int) -> list[tuple[str, str]]:
    """Return the merges, most frequent pair first, until the vocabulary has `size` entries."""
    words = [(list(w), n) for w, n in Counter(WORD.findall(clean(text))).items()]
    pairs: Counter[tuple[str, str]] = Counter()
    where: dict[tuple[str, str], set[int]] = {}
    for i, (symbols, n) in enumerate(words):
        for pair in zip(symbols, symbols[1:], strict=False):
            pairs[pair] += n
            where.setdefault(pair, set()).add(i)
    merges: list[tuple[str, str]] = []
    while len(merges) < size - len(BASE) - 1:
        best = max(pairs, key=lambda p: (pairs[p], p))
        merges.append(best)
        for i in where.pop(best):
            old, n = words[i]
            new = merge(old, best)
            for pair in zip(old, old[1:], strict=False):
                pairs[pair] -= n
            for pair in zip(new, new[1:], strict=False):
                pairs[pair] += n
                where.setdefault(pair, set()).add(i)
            words[i] = (new, n)
        del pairs[best]
    return merges


class Tokenizer:
    def __init__(self, merges: list[tuple[str, str]]) -> None:
        self.rank = {pair: i for i, pair in enumerate(merges)}
        self.vocabulary = [END, *BASE, *(a + b for a, b in merges)]
        self.index = {s: i for i, s in enumerate(self.vocabulary)}
        self.known: dict[str, list[int]] = {}

    def word(self, word: str) -> list[int]:
        """Apply the learned merges in the order in which they were learned."""
        if word not in self.known:
            symbols = list(word)
            while len(symbols) > 1:
                pairs = zip(symbols, symbols[1:], strict=False)
                best = min(pairs, key=lambda p: self.rank.get(p, len(self.rank)))
                if best not in self.rank:
                    break
                symbols = merge(symbols, best)
            self.known[word] = [self.index[s] for s in symbols]
        return self.known[word]

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for i, part in enumerate(text.split(END)):
            out += [0] * (i > 0)
            for w in WORD.findall(clean(part)):
                out += self.word(w)
        return out

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.vocabulary[t] for t in tokens)
