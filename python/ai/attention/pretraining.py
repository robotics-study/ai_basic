"""One transformer, three pretraining objectives: masked words, the next word, corrupted spans.

The objectives differ in the input, in the targets and in the attention mask.

    masked   some words are hidden and predicted, and every position reads every other one
    causal   the target at each position is the next word, and later positions are not read
    span     spans of the input are replaced by sentinels and written out after the input;
             all positions read the whole input, and the output is read from left to right
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ai.attention.transformer import norm, stack
from ai.core import Params, softmax
from ai.foundations.rng import Rng

Array = NDArray[np.float64]
Kind = Literal["masked", "causal", "span"]

MASK = "<mask>"
SENTINELS = ("<1>", "<2>", "<3>", "<4>", "<5>")
SPECIAL = (MASK, *SENTINELS)     # stored after the words of the vocabulary
IGNORE = -1                      # target of a position that does not enter the loss
HEADS = 4


@dataclass
class Example:
    tokens: list[int]
    targets: list[int]           # what each position predicts, or IGNORE
    shared: int                  # number of positions that every position may read


def mask_words(words: list[int], size: int, rng: Rng, rate: float = 0.15) -> Example:
    """BERT: of the chosen words 80% become the mask, 10% a random word, 10% stay.

    `size` is the number of ordinary words, and the mask is token `size`.
    """
    tokens, targets = list(words), [IGNORE] * len(words)
    for i, w in enumerate(words):
        if rng.uniform() < rate:
            targets[i] = w
            u = rng.uniform()
            tokens[i] = size if u < 0.8 else int(rng.uniform() * size) if u < 0.9 else w
    return Example(tokens, targets, len(words))


def next_words(words: list[int]) -> Example:
    return Example(words[:-1], words[1:], 0)


def corrupt_spans(words: list[int], size: int, spans: list[tuple[int, int]]) -> Example:
    """T5: replace each span (start, end) by a sentinel, then list the sentinels and the spans.

    One more sentinel ends the output. The input positions have no targets.
    """
    inputs, outputs, at = [], [], 0
    for i, (start, end) in enumerate(spans):
        inputs += [*words[at:start], size + 1 + i]
        outputs += [size + 1 + i, *words[start:end]]
        at = end
    inputs += words[at:]
    outputs.append(size + 1 + len(spans))
    tokens = inputs + outputs
    targets = [IGNORE] * len(inputs) + outputs[1:]
    return Example(tokens[:-1], targets, len(inputs))


def draw_spans(length: int, count: int, longest: int, rng: Rng) -> list[tuple[int, int]]:
    """Spans of 1 to `longest` words, one in each of `count` equal parts of the text."""
    out = []
    part = length // count
    for i in range(count):
        n = 1 + int(rng.uniform() * min(longest, part - 1))
        # The last word of a part is kept, so two spans never touch.
        start = i * part + int(rng.uniform() * (part - n))
        out.append((start, start + n))
    return out


def forward(p: Params, tokens: list[int], kind: Kind, shared: int = 0
            ) -> dict[str, Array | list[Array]]:
    """Scores over the vocabulary at every position, and the attention weights of each block."""
    x = p["token"][tokens] + p["position"][: len(tokens)]
    stream, weights = stack(p, x, HEADS, causal=kind != "masked", shared=shared)
    return {"scores": norm(stream[-1], p["n.g"], p["n.b"]) @ p["token"].T + p["c"],
            "weights": weights}


def fill_masked(p: Params, words: list[int], blank: int, size: int) -> Array:
    """p(word | the words on both sides) of the model trained with masked words."""
    tokens = [*words[:blank], size, *words[blank + 1:]]
    return ordinary(p, tokens, blank, "masked", size)


def fill_next(p: Params, words: list[int], blank: int, size: int) -> Array:
    """p(word | the words on the left) of the causal model."""
    return ordinary(p, words[:blank], blank - 1, "causal", size)


def fill_span(p: Params, words: list[int], blank: int, size: int) -> Array:
    """p(first word of the span | the text around the sentinel) of the model trained with spans."""
    e = corrupt_spans(words, size, [(blank, blank + 1)])
    return ordinary(p, e.tokens[: e.shared + 1], e.shared, "span", size, e.shared)


def ordinary(p: Params, tokens: list[int], at: int, kind: Kind, size: int, shared: int = 0
             ) -> Array:
    """The distribution at one position, restricted to the ordinary words."""
    scores = np.asarray(forward(p, tokens, kind, shared)["scores"])
    return softmax(scores[at, :size])


def log_likelihood(p: Params, words: list[int], size: int) -> float:
    """log p(second word, ..., last word | first word) of the causal model."""
    scores = np.asarray(forward(p, words[:-1], "causal")["scores"])[:, :size]
    chosen = softmax(scores)[np.arange(len(words) - 1), words[1:]]
    return float(np.log(chosen).sum())


def rescore(p: Params, words: list[int], blank: int, size: int, count: int
            ) -> list[tuple[int, float]]:
    """Fill the blank with a causal model by Bayes' rule.

    p(word | left, right) is proportional to p(left, word, right). The `count` words that are
    most probable after the left context are inserted, and the likelihoods are normalized.
    """
    first = fill_next(p, words, blank, size)
    candidates = np.argsort(-first, kind="stable")[:count]
    scores = np.array([log_likelihood(p, [*words[:blank], int(w), *words[blank + 1:]], size)
                       for w in candidates])
    share = softmax(scores)
    order = np.argsort(-share, kind="stable")
    return [(int(candidates[i]), float(share[i])) for i in order]


def generate_span(p: Params, words: list[int], blank: int, size: int, longest: int) -> list[int]:
    """The most probable output of the span model for one blank, up to the closing sentinel."""
    e = corrupt_spans(words, size, [(blank, blank + 1)])
    tokens = e.tokens[: e.shared + 1]
    out: list[int] = []
    while len(out) < longest:
        word = int(np.asarray(forward(p, tokens + out, "span", e.shared)["scores"])[-1].argmax())
        if word >= size:
            break
        out.append(word)
    return out
