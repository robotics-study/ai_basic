import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ai.core import load_weights
from ai.foundations.rng import Rng
from ai.language import measure_reasoning, reasoning, train_reasoning
from ai.language.reasoning import (
    answer,
    best_of,
    carry_chain,
    complete,
    expected_steps,
    majority,
    plurality,
    prompt,
    solution,
    steps,
    verified,
    vote,
)


def test_the_written_solution_is_the_sum() -> None:
    assert prompt(48215, 17390) + solution(48215, 17390, "direct") == "48215+17390=065605."
    for a, b in ((48215, 17390), (99999, 1), (0, 0), (99999, 99999)):
        for kind in measure_reasoning.FORMATS:
            text = prompt(a, b) + solution(a, b, kind)
            assert answer(text) == a + b and len(text) == reasoning.length(kind)
        digits = "".join(s[-1] for s in reversed(steps(a, b)))
        assert int(steps(a, b)[-1][-2] + digits) == a + b
    assert answer("1+1=2") is None and answer("1+1=0000+2.") is None


def test_carry_chain() -> None:
    assert carry_chain(99999, 1) == 5
    assert carry_chain(12345, 23412) == 0
    assert carry_chain(50505, 50505) == 1
    assert carry_chain(95, 5) == 2


def test_closed_forms_match_enumeration() -> None:
    p, n = 0.3, 5
    chance = [(math.prod(p if r else 1 - p for r in case), case)
              for case in np.ndindex(*(2,) * n)]
    assert best_of(p, n) == pytest.approx(sum(q for q, c in chance if any(c)))
    assert majority(p, n) == pytest.approx(sum(q for q, c in chance if sum(c) > n / 2))


def test_verifier_against_simulation_and_limits() -> None:
    p, n, right, wrong = 0.3, 4, 0.9, 0.2
    rng = np.random.default_rng(0)
    correct = rng.random((200000, n)) < p
    accepted = rng.random((200000, n)) < np.where(correct, right, wrong)
    first = np.where(accepted.any(1), accepted.argmax(1), n - 1)
    assert verified(p, n, right, wrong) == pytest.approx(
        correct[np.arange(200000), first].mean(), abs=5e-3)
    assert verified(p, n, 1, 0) == pytest.approx(best_of(p, n))
    assert verified(p, 1, right, wrong) == pytest.approx(p)
    assert verified(p, 10**6, right, wrong) == pytest.approx(
        p * right / (p * right + (1 - p) * wrong))
    assert verified(p, 3, 0, 0) == p and verified(p, 3, 1, 1) == pytest.approx(p)


def test_majority_increases_above_one_half_and_decreases_below() -> None:
    for n in (1, 3, 9, 33):
        assert majority(0.6, n + 2) > majority(0.6, n)
        assert majority(0.4, n + 2) < majority(0.4, n)
        assert majority(0.5, n) == pytest.approx(0.5)


def test_vote_finds_the_mode() -> None:
    assert vote([None, 3, 2, 2, 3]) == 3 and vote([None]) is None
    # The right answer has probability 0.4 but is the most probable one.
    q = [0.4, 0.3, 0.3]
    assert plurality(q, 1, 2000, Rng(0)) == pytest.approx(0.4, abs=0.04)
    assert plurality(q, 301, 200, Rng(0)) > 0.9
    assert plurality([0.3, 0.4, 0.3], 301, 200, Rng(0)) < 0.1


def test_checking_steps_shortens_the_search() -> None:
    assert expected_steps(1, 7, False) == expected_steps(1, 7, True) == 7
    assert expected_steps(0.5, 4, False) == 64 and expected_steps(0.5, 4, True) == 8
    rng, total = np.random.default_rng(0), 0
    for _ in range(4000):
        while True:
            total += 4
            if (rng.random(4) < 0.5).all():
                break
    assert total / 4000 == pytest.approx(64, rel=0.06)


def test_batched_writing_matches_the_numpy_model() -> None:
    torch.manual_seed(0)
    model = train_reasoning.model_for("direct")
    written = train_reasoning.sample(model, [(123, 456)], "direct", 0)[0]
    text, probabilities = complete(model.export(), prompt(123, 456), "direct", 0, Rng(0))
    assert prompt(123, 456) + text == written
    assert len(probabilities) == 7 and all(0 < p <= 1 for p in probabilities)
    warm, _ = complete(model.export(), prompt(123, 456), "direct", 2, Rng(0))
    assert len(warm) == 7


def test_corrupted_step() -> None:
    text, implied = measure_reasoning.corrupted(12345, 23412, 0)
    assert text == "12345+23412=5+2+0=02" and implied == 35752
    assert measure_reasoning.corrupted(12345, 23412, 4)[1] == 85757


def test_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(measure_reasoning, "SAMPLES", 4)
    monkeypatch.setattr(measure_reasoning, "COUNTS", (1, 3))
    for kind in measure_reasoning.FORMATS:
        train_reasoning.main([kind, str(tmp_path / f"addition_{kind}.bin"), "2"])
        assert load_weights(tmp_path / f"addition_{kind}.bin")[1]["format"] == kind
    capsys.readouterr()
    measure_reasoning.main([str(tmp_path), "20"], sampled=3)
    out = capsys.readouterr().out
    assert "longest carry chain" in out and "scratchpad T=1.5" in out


def test_training_reports_its_loss(capsys: pytest.CaptureFixture[str],
                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_reasoning, "WIDTH", 4)
    train_reasoning.train("direct", 500, batch=2)
    assert "500/500" in capsys.readouterr().out
