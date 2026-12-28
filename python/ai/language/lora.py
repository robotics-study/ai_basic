"""Instruction tuning of the language model with low-rank updates of its attention matrices.

    W' = W + s B A        A has r rows, B has r columns, and only A and B are trained

The prompt follows a fixed template, and only the tokens of the answer enter the loss.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ai.core import Params, softmax
from ai.language.bpe import END, Tokenizer

Array = NDArray[np.float64]
IGNORE = -1                      # target of a position that does not enter the loss


def instruction(words: list[str]) -> str:
    return f"Write one sentence with the words {', '.join(words[:-1])} and {words[-1]}."


def template(request: str) -> str:
    """The text in front of the answer. The base model has never seen this format."""
    return f"{END}User: {request}\nAssistant:"


def example(tokenizer: Tokenizer, request: str, answer: str) -> tuple[list[int], list[int]]:
    """Input tokens and targets. The end-of-text token closes the answer and is a target."""
    prompt = tokenizer.encode(template(request))
    full = prompt + tokenizer.encode(f" {answer}{END}")
    targets = [IGNORE] * (len(prompt) - 1) + full[len(prompt):]
    return full[:-1], targets


def masked_loss(scores: Array, targets: list[int]) -> float:
    """Mean negative log-likelihood of the positions that have a target."""
    kept = [i for i, w in enumerate(targets) if w != IGNORE]
    p = softmax(scores[kept])[np.arange(len(kept)), [targets[i] for i in kept]]
    return float(-np.log(p).mean())


def gradients(g: Array, a: Array, b: Array, scale: float) -> tuple[Array, Array]:
    """Derivatives with respect to A and B, where g is the derivative with respect to W'."""
    return scale * b.T @ g, scale * g @ a.T


def merge(params: Params, adapter: Params, scale: float) -> Params:
    """Replace every adapted matrix W by W + scale * B A. The other tensors are shared."""
    out = dict(params)
    for name in adapter:
        if name.endswith(".A"):
            w = name[:-2]
            new = params[w] + scale * adapter[f"{w}.B"] @ adapter[name]
            # The browser stores the result as float32, so round it the same way.
            out[w] = new.astype("<f4").astype(np.float64)
    return out


def singular_values(a: Array, b: Array) -> Array:
    """Of B A. With A' = U S V' the matrix B V S has the same ones and only r columns."""
    _, s, v = np.linalg.svd(a.T, full_matrices=False)
    return np.linalg.svd(b @ v.T * s, compute_uv=False)


def prefix_attention(q: Array, k: Array, v: Array, prefix_k: Array, prefix_v: Array
                     ) -> tuple[Array, Array]:
    """One head with trained keys and values in front of those of the tokens.

    Return the output of every row of q and the total weight that it gives to the prefix.
    """
    scores = q @ np.concatenate([prefix_k, k]).T / np.sqrt(q.shape[1])
    weights = softmax(scores)
    return weights @ np.concatenate([prefix_v, v]), weights[:, : len(prefix_k)].sum(1)


def used(words: list[str], answer: str) -> float:
    """Share of the requested words that occur in the answer as whole words."""
    found = "".join(c if c.isalpha() else " " for c in answer.lower()).split()
    return float(np.mean([w in found for w in words]))
