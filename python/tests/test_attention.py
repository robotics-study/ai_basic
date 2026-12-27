from pathlib import Path

import numpy as np
import pytest
import torch

from ai.attention import (
    measure_context,
    seq2seq,
    train_commands,
    train_transformer,
    transformer,
)
from ai.attention.commands import SYMBOLS, WORDS, execute, sample
from ai.attention.train_commands import Seq2Seq
from ai.attention.train_transformer import Transformer
from ai.core import load_weights, save_weights
from ai.sequence.train_chars import CharModel, encode


def test_commands_follow_the_rules() -> None:
    assert "".join(execute("walk twice then left".split())) == "FFL"
    assert "".join(execute("walk twice after left".split())) == "LFF"
    assert "".join(execute("left after walk then right after back".split())) == "BFLR"
    rng = np.random.default_rng(0)
    for clauses in range(1, 9):
        command = sample(rng, clauses)
        assert set(command) <= set(WORDS) and clauses <= len(execute(command)) <= 3 * clauses


def test_seq2seq_matches_pytorch() -> None:
    model = Seq2Seq(8, attention=True)
    x, n, y = train_commands.batch(np.random.default_rng(3), 6, None)
    with torch.no_grad():
        want = model(x, n, None, 12).numpy()
    params = model.export()
    for i in range(6):
        steps = seq2seq.decode(params, x[i, : n[i]].tolist(), len(SYMBOLS) - 1, limit=12)
        for t, step in enumerate(steps):
            np.testing.assert_allclose(step["scores"], want[i, t], atol=1e-5)
            np.testing.assert_allclose(step["weights"].sum(), 1)


def test_transformer_matches_pytorch() -> None:
    model = Transformer(width=16, heads=2, depth=2)
    tokens = encode("once upon a time")
    with torch.no_grad():
        want = model(tokens[None]).numpy()[0]
    out = transformer.forward(model.export(), tokens.tolist(), 2)
    np.testing.assert_allclose(out["scores"], want, atol=1e-4)
    assert len(out["weights"]) == 2 and len(out["stream"]) == 3


def test_a_position_never_reads_later_ones() -> None:
    params = Transformer(width=16, heads=2, depth=2).export()
    a = transformer.forward(params, encode("a red ball").tolist(), 2)
    b = transformer.forward(params, encode("a red door").tolist(), 2)
    np.testing.assert_allclose(a["scores"][:6], b["scores"][:6])
    assert not np.allclose(a["scores"][6:], b["scores"][6:])


def test_without_positions_the_order_of_the_past_is_invisible() -> None:
    params = Transformer(width=16, heads=2, depth=1).export()
    params["position"] = np.zeros_like(params["position"])
    a, b = (transformer.forward(params, encode(t).tolist(), 2) for t in ("abcd", "cabd"))
    np.testing.assert_allclose(a["scores"][-1], b["scores"][-1])


def test_commands_write_weights(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(train_commands, "TESTED", range(1, 3))
    train_commands.main([str(tmp_path / "c.bin"), "500"])
    params, about = load_weights(tmp_path / "c.bin")
    scores = about["exact_match"]
    assert about["words"] == WORDS and isinstance(scores, list) and len(scores) == 2
    assert params["dec.C"].shape == (256, 64)

    (tmp_path / "t.txt").write_text("a small dog ran home. " * 400)
    train_transformer.main([str(tmp_path / "t.txt"), str(tmp_path / "t.bin"), "2"])
    save_weights(tmp_path / "l.bin", CharModel("lstm", 5).export())
    capsys.readouterr()
    measure_context.main([str(tmp_path / f) for f in ("t.txt", "l.bin", "t.bin")], windows=3)
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == ["characters", "l", "t"]
    assert all(float(v) > 0 for line in lines[1:] for v in line.split()[1:])
