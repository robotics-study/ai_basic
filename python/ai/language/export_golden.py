"""Reference results of the language modules for document/scripts/check-parity.mjs.

    python -m ai.language.export_golden
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ai.attention import pretraining
from ai.core import load_weights
from ai.foundations.rng import Rng
from ai.language import llm, lora, reasoning
from ai.language.bpe import Tokenizer
from ai.sequence import embeddings
from ai.sequence.ngram import Method, NGram, encode, vocabulary, words

DOCS = Path(__file__).resolve().parents[3] / "document"
TARGET = DOCS / "scripts/golden_language.json"
TEXT = ("The robot picks the red cube. The robot drops the cube! The arm picks a “red” ball, "
        "and the robot's arm moves.<|endoftext|>The arm drops the ball.")
METHODS: tuple[tuple[Method, float], ...] = (
    ("add", 0.5), ("interpolation", 0.7), ("kneser-ney", 0.75))
KINDS: tuple[pretraining.Kind, ...] = ("masked", "causal", "span")
FORMATS: tuple[reasoning.Format, ...] = ("direct", "scratchpad")


def weights(name: str) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    return load_weights(DOCS / f"src/weights/{name}.bin")


def names(about: dict[str, object]) -> list[str]:
    known = about["vocabulary"]
    assert isinstance(known, list)
    return [str(w) for w in known]


def ngram_golden() -> dict[str, object]:
    known = vocabulary(words(TEXT), 12)
    tokens = encode(words(TEXT), known)
    result = {method: [NGram(tokens, order, 12).perplexity(tokens[::-1], method, value)
                       for order in (1, 2, 3, 4)] for method, value in METHODS}
    return {"text": TEXT, "vocabulary": known, "perplexity": result}


def embeddings_golden() -> dict[str, object]:
    p, about = weights("word_vectors")
    index = {w: i for i, w in enumerate(names(about))}
    asked = [index[w] for w in ("boy", "girl", "he")]
    near = embeddings.nearest(p["words"], p["words"][index["dog"]], 8, (index["dog"],))
    found = embeddings.nearest(p["words"], embeddings.analogy(p["words"], *asked), 5)
    points = (embeddings.unit(p["words"][asked]) - p["mean"]) @ p["axes"].T
    return {"neighbors": np.ravel(near).tolist(), "analogy": np.ravel(found).tolist(),
            "points": points.ravel().tolist()}


def pretraining_golden() -> dict[str, object]:
    out: dict[str, object] = {}
    for kind in KINDS:
        p, about = weights(f"pretrained_{kind}")
        known = names(about)
        size = len(known) - len(pretraining.SPECIAL)
        text = encode(words("the cat saw a big dog and ran up the tree."), known[:size])
        fill = {"masked": pretraining.fill_masked, "causal": pretraining.fill_next,
                "span": pretraining.fill_span}[kind]
        out[kind] = fill(p, text, 5, size).tolist()
        if kind == "causal":
            out["rescored"] = np.ravel(pretraining.rescore(p, text, 5, size, 10)).tolist()
        if kind == "span":
            out["generated"] = pretraining.generate_span(p, text, 5, size, 5)
    return out


def lora_golden() -> dict[str, object]:
    base, about = weights("story_llm")
    adapters, _ = weights("story_lora")
    tokenizer = Tokenizer([(str(a), str(b)) for a, b in about["merges"]])  # type: ignore[attr-defined]
    one = {k.removeprefix("r4."): v for k, v in adapters.items() if k.startswith("r4.")}
    tokens = tokenizer.encode(lora.template(lora.instruction(["dog", "ball", "park"])))
    scores = llm.forward(lora.merge(base, one, 2.0), tokens, 4)["scores"]
    return {"tokens": tokens, "scores": np.asarray(scores)[-1].tolist(),
            "singular": lora.singular_values(one["b0.q.A"], one["b0.q.B"]).tolist()}


def reasoning_golden() -> dict[str, object]:
    out: dict[str, object] = {}
    for kind in FORMATS:
        p, _ = weights(f"addition_{kind}")
        rng, prompt = Rng(3), reasoning.prompt(48215, 17390)
        for temperature in (0.0, 1.5):
            text, probabilities = reasoning.complete(p, prompt, kind, temperature, rng)
            out[f"{kind} {temperature:g}"] = {"text": text, "probabilities": probabilities}
    out["chains"] = [reasoning.carry_chain(a, b)
                     for a, b in ((99999, 1), (12345, 23412), (50505, 50505), (95, 5))]
    out["formulas"] = [reasoning.best_of(0.3, 5), reasoning.majority(0.4, 9),
                       reasoning.verified(0.3, 6, 0.9, 0.2), reasoning.verified(0.3, 6, 0, 0)]
    return out


def golden() -> dict[str, object]:
    return {"ngram": ngram_golden(), "embeddings": embeddings_golden(),
            "pretraining": pretraining_golden(), "lora": lora_golden(),
            "reasoning": reasoning_golden()}


if __name__ == "__main__":
    TARGET.write_text(json.dumps(golden()) + "\n")
