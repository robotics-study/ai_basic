import math
from pathlib import Path

import numpy as np
import pytest

from ai.core import load_weights
from ai.foundations.rng import Rng
from ai.sequence import embeddings, measure_words, train_embeddings, train_neural_lm
from ai.sequence.ngram import END, Method, NGram, encode, vocabulary, words

CORPUS = "the robot picks the red cube. the robot drops the cube. the arm picks the ball."
VALUES: dict[Method, float] = {"mle": 0, "add": 0.5, "interpolation": 0.7, "kneser-ney": 0.75}


def model(order: int) -> tuple[NGram, list[int], list[str]]:
    tokens = words(CORPUS)
    known = vocabulary(tokens, 99)
    ids = encode(tokens, known)
    return NGram(ids, order, len(known)), ids, known


def test_words_and_vocabulary() -> None:
    assert words("Tom\u2019s “red” ball!<|endoftext|>It") == [
        "tom's", '"', "red", '"', "ball", "!", END, "it"]
    known = vocabulary(["b", "a", "b", "c", "a", "d"], 3)
    assert known == ["<unk>", "a", "b"]
    assert encode(["a", "d", "b"], known) == [1, 0, 2]


@pytest.mark.parametrize("method", list(VALUES))
@pytest.mark.parametrize("order", [1, 2, 3])
def test_probabilities_sum_to_one(method: Method, order: int) -> None:
    lm, ids, known = model(order)
    for i in range(len(ids) - order + 1):
        context = tuple(ids[i : i + order - 1])
        total = sum(lm.probability(context, w, method, VALUES[method]) for w in range(len(known)))
        assert total == pytest.approx(1)


def test_counts_maximize_the_likelihood() -> None:
    """The training perplexity of relative frequencies is below that of every smoothed model."""
    lm, ids, _ = model(2)
    best = lm.perplexity(ids, "mle")
    assert all(best < lm.perplexity(ids, m, v) for m, v in VALUES.items() if m != "mle")
    # It is the exponential of the conditional entropy of the bigrams.
    level = lm.raw[1]
    entropy = -sum(n * math.log(n / level.total[g[:-1]]) for g, n in level.counts.items())
    assert best == pytest.approx(math.exp(entropy / level.counts.total()))


def test_limits_of_smoothing() -> None:
    lm, ids, known = model(2)
    pair = (ids[0],), ids[1]
    assert lm.probability(*pair, "add", 1e9) == pytest.approx(1 / len(known), rel=1e-6)
    assert lm.probability(*pair, "interpolation", 1) == lm.probability(*pair, "mle", 0)
    assert lm.probability(*pair, "kneser-ney", 0) == lm.probability(*pair, "mle", 0)
    unseen = (0,), ids[1]
    assert lm.probability(*unseen, "mle", 0) == 0
    assert lm.probability(*unseen, "add", 1) == pytest.approx(1 / len(known))
    assert math.isinf(lm.perplexity([ids[1], ids[0], ids[0]], "mle"))


def test_uniform_model_has_perplexity_equal_to_the_vocabulary() -> None:
    lm, ids, known = model(1)
    assert lm.perplexity(ids, "add", 1e12) == pytest.approx(len(known), rel=1e-6)


def test_kneser_ney_keeps_the_unigram_marginal() -> None:
    """With an undiscounted continuation estimate the bigram reproduces the word frequencies."""
    lm, ids, known = model(2)
    level, d = lm.raw[1], 0.75
    different = lm.preceded[0]
    contexts = level.total
    n = contexts.total()
    for w in range(1, len(known)):
        share = different.counts[(w,)] / different.total[()]
        p = sum(total / n * (max(level.counts[(*h, w)] - d, 0) / total
                             + d * level.distinct[h] / total * share)
                for h, total in contexts.items())
        assert p == pytest.approx(ids[1:].count(w) / n)


def pairs(size: int = 12, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).integers(1, 20, (size, size)).astype(float)
    return x + x.T


def test_cooccurrence_weights_the_distance() -> None:
    got = embeddings.cooccurrence([0, 1, 2], 3, 2)
    np.testing.assert_allclose(got, np.array([[0, 1, 0.5], [1, 0, 1], [0.5, 1, 0]]))


def difference(f: object, x: np.ndarray, i: tuple[int, int]) -> float:
    assert callable(f)
    h = np.zeros_like(x)
    h[i] = 1e-6
    return float((f(x + h) - f(x - h)) / 2e-6)


def test_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(1)
    p = pairs()
    q = embeddings.noise(p, 0.75)
    w, c = rng.normal(size=(2, 12, 6))
    _, dw, dc = embeddings.negative_sampling(w, c, p, q, 3)
    assert dw[2, 1] == pytest.approx(
        difference(lambda x: embeddings.negative_sampling(x, c, p, q, 3)[0], w, (2, 1)), rel=1e-5)
    assert dc[5, 0] == pytest.approx(
        difference(lambda x: embeddings.negative_sampling(w, x, p, q, 3)[0], c, (5, 0)), rel=1e-5)
    _, dw, dc = embeddings.glove(w, c, p)
    assert dw[2, 1] == pytest.approx(
        difference(lambda x: embeddings.glove(x, c, p)[0], w, (2, 1)), rel=1e-5)
    assert np.all(dw[:, -1] == 0) and np.all(dc[:, -2] == 0)


def test_negative_sampling_reaches_the_shifted_pmi() -> None:
    p = pairs(8)
    q = embeddings.noise(p, 1.0)
    rng = np.random.default_rng(0)
    start = {"words": 0.1 * rng.normal(size=(8, 8)), "contexts": 0.1 * rng.normal(size=(8, 8))}
    tables, losses = embeddings.fit(
        lambda w, c: embeddings.negative_sampling(w, c, p, q, 5), start, 3000, 0.05)
    want = embeddings.shifted_pmi(p, q, 5)
    np.testing.assert_allclose(tables["words"] @ tables["contexts"].T, want, atol=1e-2)
    # With unigram noise the score plus log k is the pointwise mutual information.
    joint = p / p.sum()
    np.testing.assert_allclose(
        want + math.log(5), np.log(joint / np.outer(joint.sum(1), joint.sum(0))))
    assert losses[-1] < losses[0]


def test_neighbors_analogy_and_axes() -> None:
    v = np.array([[1.0, 0, 0], [1, 1, 0], [0, 0, 2], [0, 1, 2], [3, 0.1, 0]])
    assert embeddings.nearest(v, v[0], 2, (0,))[0][0] == 4
    assert embeddings.nearest(v, embeddings.analogy(v, 0, 1, 2), 1, (0, 1, 2))[0][0] == 3
    axes = embeddings.principal_axes(v, 3)
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-12)
    spread = ((v - v.mean(0)) @ axes.T).var(0)
    assert spread[0] >= spread[1] >= spread[2]


def text(path: Path) -> Path:
    rng = Rng(0)
    names = ["boy", "girl", "he", "she", "cat", "cats", "dog", "dogs", "saw", "ran"]
    path.write_text(" ".join(names[int(rng.uniform() * 10)] for _ in range(6000)))
    return path


def test_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                  monkeypatch: pytest.MonkeyPatch) -> None:
    source = text(tmp_path / "t.txt")
    train_embeddings.main([str(source), str(tmp_path / "w.bin"), "5"], size=11)
    params, about = load_weights(tmp_path / "w.bin")
    assert params["words"].shape == (11, 64) and params["axes"].shape == (3, 64)
    assert len(np.asarray(about["vocabulary"])) == 11
    np.testing.assert_allclose(np.linalg.norm(params["words"], axis=1), 1, atol=0.02)

    tokens, held_out, known = train_embeddings.read(source, 11)
    table = embeddings.cooccurrence(tokens, 11, 5)
    capsys.readouterr()
    measure_words.ngrams(tokens, held_out, 11, highest=2)
    measure_words.neural(tokens, held_out, 11, steps=2)
    measure_words.pmi(table, steps=2)
    measure_words.analogies(table, known, steps=2, width=4)
    out = capsys.readouterr().out
    assert "kneser-ney" in out and "gender 2" in out and "minimum over" in out
    called: list[str] = []
    for name in ("ngrams", "neural", "pmi", "analogies"):
        monkeypatch.setattr(measure_words, name, lambda *_, name=name: called.append(name))
    measure_words.main([str(source)])
    assert called == ["ngrams", "neural", "pmi", "analogies"]


def test_neural_model_learns_a_deterministic_text() -> None:
    tokens = [1, 2, 3, 4, 5] * 400
    trained = train_neural_lm.train(tokens, 6, 2, 60)
    assert train_neural_lm.perplexity(trained, tokens) < 1.1
