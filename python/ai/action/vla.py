"""A vision-language-action model: the vision-language model with action tokens in its vocabulary.

The weights hold the image encoder (v.*), the projector (m.*) and the decoder. Each control step
reads the camera image and the instruction and decodes three tokens: x move, y move, gripper.
"""

from __future__ import annotations

import numpy as np

from ai.attention.transformer import Array
from ai.core import Params
from ai.multimodal import vlm
from ai.multimodal.scenes import VOCABULARY as WORDS

from .tabletop import ACTIONS

VOCABULARY = [*WORDS, "put", *ACTIONS]
INDEX = {w: i for i, w in enumerate(VOCABULARY)}
# Each of the three tokens may only be one of the actions for its slot.
SLOTS = [[INDEX[a] for a in ACTIONS if a[0] == s] for s in "xy"] + [[INDEX["open"], INDEX["close"]]]


def prompt(words: list[str]) -> list[int]:
    return [*(INDEX[w] for w in words), INDEX["?"]]


def act(p: Params, image: Array, words: list[str]) -> tuple[int, int, bool]:
    seen = vlm.image_tokens(p, p, image)
    tokens = prompt(words)
    for slot in SLOTS:
        scores = np.asarray(vlm.forward(p, seen, tokens)["scores"])[-1]
        tokens.append(slot[int(np.argmax(scores[slot]))])
    dx, dy, grip = (VOCABULARY[t] for t in tokens[-3:])
    return int(dx[1:]), int(dy[1:]), grip == "close"
