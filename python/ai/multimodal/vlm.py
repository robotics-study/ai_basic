"""A vision-language model: the frozen CLIP image encoder feeds a causal decoder.

    image tokens = W_down relu(W_up norm(patch rows of the image encoder) + b) + c
    sequence     = [image tokens; words of the question; ?] + position
    the decoder predicts the answer one word at a time, ending with <end>
"""

from __future__ import annotations

import numpy as np

from ai.attention.transformer import Array, norm, stack
from ai.core import Params
from ai.multimodal import clip
from ai.multimodal.scenes import INDEX, VOCABULARY, ids

HEADS = 4
LONGEST = 32


def image_tokens(vision: Params, p: Params, image: Array) -> Array:
    stream, _ = clip.see(vision, image)
    features = norm(stream[-1][1:], vision["v.n.g"], vision["v.n.b"])
    hidden = np.maximum(features @ p["m.up"].T + p["m.up.b"], 0)
    return hidden @ p["m.down"].T + p["m.down.b"]


def forward(p: Params, image: Array, tokens: list[int]) -> dict[str, Array | list[Array]]:
    """image is the output of image_tokens.

    Return the scores after every position, the attention weights and the stream.
    """
    x = np.vstack([image, p["token"][tokens]])
    stream, weights = stack(p, x + p["position"][: len(x)], HEADS)
    return {"scores": norm(stream[-1], p["n.g"], p["n.b"]) @ p["V"].T + p["c"],
            "weights": weights, "stream": stream}


def answer(vision: Params, p: Params, image: Array, question: list[str]) -> list[str]:
    """Greedy decoding until <end>."""
    seen = image_tokens(vision, p, image)
    tokens = [*ids(question), INDEX["?"]]
    words: list[str] = []
    while len(words) < LONGEST:
        best = int(np.argmax(np.asarray(forward(p, seen, tokens)["scores"])[-1]))
        if best == INDEX["<end>"]:
            break
        tokens.append(best)
        words.append(VOCABULARY[best])
    return words
