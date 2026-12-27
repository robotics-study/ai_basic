"""Write reference results that document/scripts/check-parity.mjs compares with the browser.

    python -m ai.export_golden <folder with the MNIST .gz files>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ai.action import tabletop, vla
from ai.attention import seq2seq, transformer
from ai.core import load_weights
from ai.language import llm
from ai.language.bpe import Tokenizer
from ai.multimodal import clip, vlm
from ai.multimodal.scenes import INDEX, Scene, caption, render
from ai.sequence import lstm, rnn
from ai.vision import cnn
from ai.vision.cnn_train import load

DOCS = Path(__file__).resolve().parents[2] / "document"
TEXT = "once upon a time, there was a little girl"
COMMAND = "left after walk twice then back"
SCENE: Scene = ((0, "red", "circle"), (1, "green", "square"), (2, "blue", "triangle"),
                (3, "yellow", "cross"))
STORY = "Once upon a time, Lily found a “shiny” red ball—it was 42 cm wide!<|endoftext|>Tom"


def golden(mnist: Path) -> dict[str, object]:
    images, labels = load(mnist, "t10k")
    # The first test image of each digit doubles as a sample button on the CNN page.
    picks = [int(np.flatnonzero(labels == d)[0]) for d in range(10)]
    pixels = (images[picks, 0] * 255).round().astype(int).reshape(10, -1).tolist()
    (DOCS / "src/data/digits.json").write_text(json.dumps(pixels) + "\n")

    net, _ = load_weights(DOCS / "src/weights/digits_cnn.bin")
    a = cnn.forward(net, images[picks[3]][None])
    out: dict[str, object] = {
        "cnn": {"digit": 3, **{k: v.ravel().tolist() for k, v in a.items() if k != "input"}},
    }
    for kind, module in (("rnn", rnn), ("lstm", lstm)):
        params, about = load_weights(DOCS / f"src/weights/story_{kind}.bin")
        tokens = [str(about["alphabet"]).index(c) for c in TEXT]
        state: object = module.start(params)
        for token in tokens:
            scores, state = module.step(params, token, state)[:2]
        out[kind] = {
            "text": TEXT, "scores": scores.tolist(),
            "gradientNorms": module.gradient_norms(params, tokens, 1),
        }
    params, about = load_weights(DOCS / "src/weights/story_transformer.bin")
    tokens = [str(about["alphabet"]).index(c) for c in TEXT]
    trace = transformer.forward(params, tokens, int(str(about["heads"])))
    out["transformer"] = {
        "text": TEXT, "scores": trace["scores"][-1].tolist(),
        "stream": trace["stream"][-1][-1].tolist(), "weights": trace["weights"][1][2, -1].tolist(),
    }
    params, about = load_weights(DOCS / "src/weights/commands_attention.bin")
    words = [list(about["words"]).index(w) for w in [*COMMAND.split(), "."]]  # type: ignore[call-overload]
    steps = seq2seq.decode(params, words, list(about["symbols"]).index("."))  # type: ignore[call-overload]
    out["seq2seq"] = {"command": COMMAND, **{
        k: np.concatenate([s[k] for s in steps]).tolist()
        for k in ("scores", "weights", "context")}}
    params, about = load_weights(DOCS / "src/weights/story_llm.bin")
    tokens = Tokenizer([(str(a), str(b)) for a, b in about["merges"]]).encode(STORY)  # type: ignore[attr-defined]
    trace = llm.forward(params, tokens, int(str(about["heads"])))
    out["llm"] = {"text": STORY, "tokens": tokens, "scores": trace["scores"][-1].tolist(),
                  "weights": trace["weights"][2][3, -1].tolist()}
    vision, _ = load_weights(DOCS / "src/weights/scenes_clip.bin")
    decoder, _ = load_weights(DOCS / "src/weights/scenes_vlm.bin")
    image = render(SCENE)
    captions = [caption(SCENE), caption(SCENE[:2]), "a red cross at the top left".split()]
    seen = vlm.image_tokens(vision, decoder, image)
    question = "what color is the triangle".split()
    words = vlm.answer(vision, decoder, image, question)
    tokens = [INDEX[w] for w in [*question, "?", *words]]
    out["vlm"] = {"scene": [list(o) for o in SCENE], "captions": captions, "question": question,
                  "image": image.ravel().tolist(),
                  "embedding": clip.embed_image(vision, image).tolist(),
                  "similarity": clip.similarity(vision, image, captions).tolist(), "tokens": tokens,
                  "scores": np.asarray(vlm.forward(decoder, seen, tokens)["scores"])[-1].tolist()}
    policy, _ = load_weights(DOCS / "src/weights/tabletop_vla.bin")
    things = tuple(tabletop.Thing(x, y, c, s) for x, y, c, s in (
        (8, 8, "red", "circle"), (24, 8, "blue", "cross"), (24, 24, "yellow", "square")))
    world = tabletop.step(tabletop.World(things, 9, 9), 0, 0, True)
    words = "put the blue cross at the bottom left".split()
    camera = tabletop.render(world)
    dx, dy, close = vla.act(policy, camera, words)
    seen = vlm.image_tokens(policy, policy, camera)
    scores = np.asarray(vlm.forward(policy, seen, vla.prompt(words))["scores"])[-1]
    out["vla"] = {"words": words, "image": camera.ravel().tolist(), "action": [dx, dy, int(close)],
                  "scores": scores.tolist()}
    return out


if __name__ == "__main__":
    (DOCS / "src/data").mkdir(parents=True, exist_ok=True)
    (DOCS / "scripts/golden.json").write_text(json.dumps(golden(Path(sys.argv[1]))) + "\n")
