from pathlib import Path

import numpy as np
import pytest
import torch

from ai.core import load_weights, save_weights
from ai.language import bpe, llm, measure_llm, train_llm
from ai.language.train_llm import LanguageModel


def test_merges_follow_frequency_and_stay_inside_words() -> None:
    merges = bpe.learn("aaab aaab aaab", 99)
    assert merges[0] == ("a", "a")
    tokenizer = bpe.Tokenizer(merges)
    assert all(" " not in a + b or (a + b).startswith(" ") for a, b in merges)
    text = "the “quick” brown fox—jumps.<|endoftext|>Hi 42!\n"
    assert tokenizer.decode(tokenizer.encode(text)) == bpe.clean(text)


def test_merge_does_not_reuse_a_new_symbol() -> None:
    assert bpe.merge(list("aaa"), ("a", "a")) == ["aa", "a"]


def test_rotation_makes_scores_depend_on_the_offset_only() -> None:
    rng = np.random.default_rng(0)
    q, k = rng.normal(size=(2, 8))
    at = lambda v, t: llm.rotate(np.tile(v, (t + 1, 1)))[t]  # noqa: E731
    assert np.isclose(at(q, 5) @ at(k, 2), at(q, 13) @ at(k, 10))
    assert np.allclose(np.linalg.norm(at(q, 7)), np.linalg.norm(q))


def test_model_matches_pytorch() -> None:
    torch.manual_seed(0)
    model = LanguageModel(50, width=16, heads=4, groups=2, hidden=24, depth=2)
    x = torch.randint(50, (11,))
    with torch.no_grad():
        want = model(x[None]).numpy()[0]
    out = llm.forward(model.export(), x.tolist(), 4)
    np.testing.assert_allclose(out["scores"], want, atol=1e-5)
    assert np.asarray(out["weights"]).shape == (2, 4, 11, 11)


def test_int8_rows_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    params = {"m": rng.normal(size=(5, 7)), "zero": np.zeros((2, 3)), "g": rng.normal(size=4)}
    save_weights(tmp_path / "w.bin", params, int8=("m", "zero"), note=1)
    back, about = load_weights(tmp_path / "w.bin")
    assert about == {"note": 1} and np.all(back["zero"] == 0)
    step = np.abs(params["m"]).max(1, keepdims=True) / 127
    assert np.all(np.abs(back["m"] - params["m"]) <= step / 2 + 1e-7)
    np.testing.assert_allclose(back["g"], params["g"], atol=1e-6)


def test_training_and_measurement(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = "".join(f"once a {w} sat on a mat with a {v}. " for w in ("cat", "dog", "fox")
                   for v in ("hat", "bat", "cup")) * 60
    (tmp_path / "t.txt").write_text(text)
    train_llm.main([str(tmp_path / "t.txt"), str(tmp_path / "m.bin"), "2"], vocabulary=140)
    params, about = load_weights(tmp_path / "m.bin")
    merges = about["merges"]
    assert isinstance(merges, list) and len(merges) == 140 - 97
    assert params["token"].shape == (140, 160)
    capsys.readouterr()
    measure_llm.main([str(tmp_path / "t.txt"), str(tmp_path / "m.bin")], windows=2)
    row = capsys.readouterr().out.splitlines()[1].split()
    assert row[0] == "m" and float(row[2]) > float(row[3]) > 0
