from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from ai.attention import measure_pretraining, pretraining, train_pretraining
from ai.attention.pretraining import (
    IGNORE,
    Kind,
    corrupt_spans,
    draw_spans,
    fill_masked,
    fill_next,
    forward,
    log_likelihood,
    mask_words,
    next_words,
    rescore,
)
from ai.attention.train_pretraining import Model, collate, example
from ai.core import Params, load_weights
from ai.foundations.rng import Rng

SIZE = 9
WORDS = [3, 1, 4, 1, 5, 8, 2, 6]


@pytest.fixture
def params() -> Params:
    torch.manual_seed(0)
    model = Model(SIZE)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return model.export()


def test_masking_follows_the_rates() -> None:
    e = mask_words([1] * 40000, 1000, Rng(0))
    chosen = [t for t, y in zip(e.tokens, e.targets, strict=True) if y != IGNORE]
    assert len(chosen) / 40000 == pytest.approx(0.15, abs=0.01)
    assert chosen.count(1000) / len(chosen) == pytest.approx(0.8, abs=0.02)
    assert chosen.count(1) / len(chosen) == pytest.approx(0.1, abs=0.02)
    assert all(t == 1 for t, y in zip(e.tokens, e.targets, strict=True) if y == IGNORE)


def test_targets_of_the_causal_and_the_span_objective() -> None:
    e = next_words([5, 6, 7])
    assert (e.tokens, e.targets, e.shared) == ([5, 6], [6, 7], 0)
    e = corrupt_spans([1, 2, 3, 4, 5, 6], SIZE, [(1, 3), (4, 5)])
    a, b, end = SIZE + 1, SIZE + 2, SIZE + 3
    assert e.tokens == [1, a, 4, b, 6, a, 2, 3, b, 5]
    assert e.targets == [IGNORE] * 5 + [2, 3, b, 5, end]
    assert e.shared == 5


def test_spans_are_disjoint() -> None:
    rng = Rng(0)
    for _ in range(200):
        spans = draw_spans(24, 3, 5, rng)
        assert all(1 <= b - a <= 5 for a, b in spans) and spans[-1][1] < 24
        assert all(first[1] < second[0] for first, second in zip(spans, spans[1:], strict=False))


@pytest.mark.parametrize("kind", measure_pretraining.KINDS)
def test_numpy_matches_pytorch(kind: Kind, params: Params) -> None:
    model = train_pretraining.restore(params, SIZE)
    e = example(kind, WORDS * 3, SIZE, Rng(4))
    longer = example(kind, WORDS * 4, SIZE, Rng(5))
    x, _, mask = collate([e, longer])
    with torch.no_grad():
        want = model(x, mask)[0, : len(e.tokens)].numpy()
    got = np.asarray(forward(params, e.tokens, kind, e.shared)["scores"])
    np.testing.assert_allclose(got, want, atol=1e-3)


def test_what_each_objective_may_read(params: Params) -> None:
    other = [*WORDS[:-1], 7]
    a, b = (np.asarray(forward(params, w, "causal")["scores"]) for w in (WORDS, other))
    np.testing.assert_allclose(a[:-1], b[:-1])
    a, b = (np.asarray(forward(params, w, "masked")["scores"]) for w in (WORDS, other))
    assert not np.allclose(a[0], b[0])
    weights = np.asarray(forward(params, WORDS, "span", 3)["weights"])
    allowed = np.tril(np.ones((8, 8), bool)) | (np.arange(8) < 3)
    assert np.all((weights > 0) == allowed)


def test_the_causal_model_gives_a_joint_distribution(params: Params) -> None:
    total = sum(np.exp(log_likelihood(params, [3, a, b], SIZE))
                for a in range(SIZE) for b in range(SIZE))
    assert total == pytest.approx(1)


def test_rescoring_is_the_conditional_of_the_joint(params: Params) -> None:
    got = dict(rescore(params, WORDS, 2, SIZE, SIZE))
    joint = np.array([np.exp(log_likelihood(params, [*WORDS[:2], w, *WORDS[3:]], SIZE))
                      for w in range(SIZE)])
    np.testing.assert_allclose([got[w] for w in range(SIZE)], joint / joint.sum())
    # A blank at the end has nothing on its right, so both rules agree.
    last = dict(rescore(params, WORDS, 7, SIZE, SIZE))
    np.testing.assert_allclose([last[w] for w in range(SIZE)], fill_next(params, WORDS, 7, SIZE))


def test_hidden_words_do_not_reach_the_prediction(params: Params) -> None:
    other = [*WORDS[:3], 7, *WORDS[4:]]
    for fill in (fill_masked, fill_next, pretraining.fill_span):
        p = fill(params, WORDS, 3, SIZE)
        assert p.sum() == pytest.approx(1)
        np.testing.assert_allclose(p, fill(params, other, 3, SIZE))


def test_generated_span_stops_at_a_sentinel(params: Params) -> None:
    favor = {**params, "c": params["c"].copy()}
    favor["c"][4] += 1000
    assert pretraining.generate_span(favor, WORDS, 3, SIZE, 3) == [4, 4, 4]
    favor["c"][SIZE + 2] += 2000
    assert pretraining.generate_span(favor, WORDS, 3, SIZE, 3) == []


def test_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                  monkeypatch: pytest.MonkeyPatch) -> None:
    rng = Rng(0)
    names = ["tom", "sam", "saw", "ran", "red", "cat", "dog", "had"]
    story = lambda: " ".join(  # noqa: E731
        " ".join(names[int(rng.uniform() * 8)] for _ in range(6)) + "." for _ in range(4))
    (tmp_path / "t.txt").write_text("<|endoftext|>".join(story() for _ in range(200)))
    monkeypatch.setattr(train_pretraining, "WIDTH", 8)
    size = 11
    for kind in measure_pretraining.KINDS:
        train_pretraining.main(
            [kind, str(tmp_path / "t.txt"), str(tmp_path / f"pretrained_{kind}.bin"), "2"], size)
    params, about = load_weights(tmp_path / "pretrained_masked.bin")
    assert params["c"].shape == (size + 6,) and np.asarray(about["vocabulary"])[size] == "<mask>"
    capsys.readouterr()
    monkeypatch.setattr(measure_pretraining, "fine_tune",
                        partial(measure_pretraining.fine_tune, steps=2))
    measure_pretraining.main([str(tmp_path / "t.txt"), str(tmp_path), "1"], asked=3, tests=20,
                             labels=(10,))
    out = capsys.readouterr().out
    assert "causal, whole sentence" in out and "10 masked" in out


def test_training_reports_its_loss(capsys: pytest.CaptureFixture[str],
                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_pretraining, "WIDTH", 4)
    train_pretraining.fit(Model(SIZE), "causal", WORDS * 20, SIZE, 500, count=2)
    assert "500/500" in capsys.readouterr().out
