from pathlib import Path

import numpy as np
import pytest
import torch

from ai.core import load_weights
from ai.multimodal import clip, measure_vlm, scenes, train_clip, train_vlm, vlm
from ai.multimodal.scenes import caption, questions, render

SCENE: scenes.Scene = ((0, "red", "circle"), (3, "blue", "square"))


def test_render_draws_each_shape_in_its_cell() -> None:
    image = render(((0, "red", "circle"), (1, "green", "square"), (2, "blue", "triangle"),
                    (3, "yellow", "cross")))
    lit = image.max(0) > 0
    counts = [int(lit[r:r + 16, c:c + 16].sum()) for r in (0, 16) for c in (0, 16)]
    assert counts == [88, 100, 60, 80]
    assert tuple(image[:, 8, 8]) == scenes.COLORS["red"]
    noisy = render(SCENE, np.random.default_rng(0))
    assert np.min(noisy) >= 0 and np.max(noisy) <= 1 and not np.array_equal(noisy, render(SCENE))


def test_captions_and_questions_follow_the_scene() -> None:
    want = "a red circle at the top left and a blue square at the bottom right"
    assert " ".join(caption(SCENE[::-1])) == want
    asked = {" ".join(q): " ".join(a) for q, a in questions(SCENE)}
    assert asked["how many objects are there"] == "two"
    assert asked["what is at the top right"] == "nothing"
    assert asked["what color is the square"] == "blue"
    assert asked["where is the red circle"] == "top left"
    twins = ((0, "red", "circle"), (1, "red", "circle"))
    # Two identical objects have no single colour or place, so those questions are left out.
    assert not any(q[0] == "where" or q[1] == "color" for q, _ in questions(twins))
    assert scenes.ids(["a", "red"]) == [scenes.INDEX["a"], scenes.INDEX["red"]]


def test_random_scenes_use_distinct_cells() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = scenes.random_scene(rng)
        assert 1 <= len(s) <= 3 and len({c for c, _, _ in s}) == len(s)


def test_patches_are_in_reading_order() -> None:
    image = np.random.default_rng(0).random((3, 32, 32))
    rows = clip.patches(image)
    assert rows.shape == (16, 192)
    np.testing.assert_array_equal(rows[5], image[:, 8:16, 8:16].ravel())


def test_numpy_encoders_match_torch() -> None:
    torch.manual_seed(0)
    model = train_clip.Clip().double()
    p = model.export()
    image = render(SCENE)
    with torch.no_grad():
        u = model.image(torch.from_numpy(clip.patches(image))[None]).numpy()[0]
        v = model.text(*train_clip.texts([caption(SCENE)], "cpu")).numpy()[0]
    np.testing.assert_allclose(clip.embed_image(p, image), u, atol=1e-12)
    np.testing.assert_allclose(clip.embed_text(p, caption(SCENE)), v, atol=1e-12)
    assert clip.similarity(p, image, [caption(SCENE), ["a"]]).shape == (2,)


def test_batches_without_rebinding_negatives() -> None:
    swapped = ((0, "blue", "circle"), (3, "red", "square"))
    kept = train_clip.distinct_bags(np.arange(3), [SCENE, swapped, ((1, "red", "cross"),)], 3)
    assert kept.tolist() == [0, 2]


def test_answer_targets_start_after_the_question() -> None:
    tokens, targets = train_vlm.batch([SCENE], np.random.default_rng(0), "cpu")
    row = tokens[0].tolist()
    start = row.index(scenes.INDEX["?"]) + 1
    answer = [t for t in targets[0].tolist() if t != -100]
    assert answer == row[start:len(answer) + start] and answer[-1] == scenes.INDEX["<end>"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    folder = tmp_path_factory.mktemp("models")
    train_clip.main([str(folder / "clip.bin"), "3"], count=300)
    train_clip.main([str(folder / "plain.bin"), "2", "--no-swaps"], count=300)
    train_vlm.main([str(folder / "clip.bin"), str(folder / "vlm.bin"), "3"], count=300)
    return folder / "clip.bin", folder / "vlm.bin"


def test_training_writes_both_models(tiny: tuple[Path, Path]) -> None:
    vision, about = load_weights(tiny[0])
    decoder, _ = load_weights(tiny[1])
    assert about["swaps"] is True
    assert load_weights(tiny[0].parent / "plain.bin")[1]["swaps"] is False
    assert decoder["m.up"].shape == (96, 64)
    image = render(SCENE)
    seen = vlm.image_tokens(vision, decoder, image)
    with torch.no_grad():
        model = train_vlm.Decoder().double()
        train_vlm.load(model, decoder)
        rows = clip.patches(image)[None].astype(np.float32)
        features = train_vlm.features_of(vision, rows, "cpu").double()
        want = model(features, torch.tensor([[3, 4]])).numpy()[0]
    np.testing.assert_allclose(vlm.forward(decoder, seen, [3, 4])["scores"], want, atol=1e-5)
    words = vlm.answer(vision, decoder, image, "describe the image".split())
    assert len(words) <= vlm.LONGEST and "<end>" not in words


def test_measurement_prints_every_table(tiny: tuple[Path, Path],
                                        capsys: pytest.CaptureFixture[str]) -> None:
    measure_vlm.main([str(tiny[0]), str(tiny[1]), "3"])
    out = capsys.readouterr().out
    assert "colors swapped" in out and "four objects" in out and "describe the image" in out
    swapped = measure_vlm.swaps(SCENE)
    assert swapped["cells swapped"] == ((0, "blue", "square"), (3, "red", "circle"))
