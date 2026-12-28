"""Addition with and without intermediate tokens, and what repeated sampling adds.

    direct       48215+17390=065605.
    scratchpad   48215+17390=5+0+0=05,1+9+0=10,2+3+1=06,8+7+0=15,4+1+1=06,065605.

A step of the scratchpad adds two digits and the carry of the step before it, lowest digits
first, and writes the new carry and the digit of the sum.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Literal

import numpy as np

from ai.attention.transformer import forward
from ai.core import Params, softmax
from ai.foundations.rng import Rng

ALPHABET = "0123456789+=,."
DIGITS = 5
HEADS = 4
Format = Literal["direct", "scratchpad"]


def prompt(a: int, b: int) -> str:
    return f"{a:0{DIGITS}d}+{b:0{DIGITS}d}="


def steps(a: int, b: int) -> list[str]:
    """The column additions, lowest digit first."""
    out, carry = [], 0
    for i in range(DIGITS):
        x, y = a // 10**i % 10, b // 10**i % 10
        total = x + y + carry
        out.append(f"{x}+{y}+{carry}={total:02d}")
        carry = total // 10
    return out


def solution(a: int, b: int, kind: Format) -> str:
    answer = f"{a + b:0{DIGITS + 1}d}."
    return answer if kind == "direct" else ",".join([*steps(a, b), answer])


def length(kind: Format) -> int:
    """Number of characters of a problem with its solution. All problems have the same length."""
    return len(prompt(0, 0) + solution(0, 0, kind))


def encode(text: str) -> list[int]:
    return [ALPHABET.index(c) for c in text]


def answer(text: str) -> int | None:
    """The number after the last comma or equals sign, or None if the text has no answer."""
    last = text.removesuffix(".").replace("=", ",").rsplit(",", 1)[-1]
    return int(last) if len(last) == DIGITS + 1 and last.isdigit() else None


def carry_chain(a: int, b: int) -> int:
    """Largest number of consecutive columns that hand on a carry."""
    longest = run = carry = 0
    for i in range(DIGITS):
        carry = int(a // 10**i % 10 + b // 10**i % 10 + carry >= 10)
        run = run + 1 if carry else 0
        longest = max(longest, run)
    return longest


def complete(p: Params, text: str, kind: Format, temperature: float, rng: Rng
             ) -> tuple[str, list[float]]:
    """Write the missing characters. Temperature 0 always takes the most probable one.

    Return the characters and the probability that the model gave to each of them.
    """
    written, probabilities = "", []
    while len(text) + len(written) < length(kind):
        scores = np.asarray(forward(p, encode(text + written), HEADS)["scores"])[-1]
        if temperature:
            chosen = pick(softmax(scores / temperature), rng.uniform())
        else:
            chosen = int(scores.argmax())
        probabilities.append(float(softmax(scores)[chosen]))
        written += ALPHABET[chosen]
    return written, probabilities


def pick(p: np.ndarray, u: float) -> int:
    """The index at which the cumulative distribution exceeds u."""
    return min(int(np.searchsorted(np.cumsum(p), u, side="right")), len(p) - 1)


# What N samples achieve ---------------------------------------------------------------------

def best_of(p: float, n: int) -> float:
    """Probability that at least one of n independent samples is right."""
    return 1 - (1 - p) ** n


def majority(p: float, n: int) -> float:
    """Probability that more than half of n samples are right, for an odd n."""
    return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


def verified(p: float, n: int, accept_right: float, accept_wrong: float) -> float:
    """Probability of a right answer with an imperfect verifier.

    The first accepted sample is returned. If all n are rejected, the last one is returned.
    """
    accepted = p * accept_right + (1 - p) * accept_wrong
    if accepted == 0:
        return p
    none = (1 - accepted) ** n
    rejected_right = p * (1 - accept_right) / (1 - accepted) if accepted < 1 else 0
    return (1 - none) * p * accept_right / accepted + none * rejected_right


def vote(answers: list[int | None]) -> int | None:
    """The most frequent answer. Of equally frequent answers the one seen first wins."""
    counts = Counter(a for a in answers if a is not None)
    return counts.most_common(1)[0][0] if counts else None


def plurality(q: list[float], n: int, trials: int, rng: Rng) -> float:
    """Share of trials in which answer 0 wins the vote of n samples from the distribution q."""
    p = np.asarray(q)
    return sum(vote([pick(p, rng.uniform()) for _ in range(n)]) == 0
               for _ in range(trials)) / trials


def expected_steps(success: float, count: int, check_steps: bool) -> float:
    """Expected number of generated steps until a chain of `count` steps is right.

    A verifier that reads only the complete chain forces a new start after any error. One that
    reads every step allows the step to be repeated.
    """
    return count / success if check_steps else count / success**count
