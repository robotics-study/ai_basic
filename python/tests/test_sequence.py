from pathlib import Path

import numpy as np
import pytest
import torch

from ai.core import load_weights, save_weights
from ai.sequence import lstm, measure_gradient_norms, rnn
from ai.sequence.train_chars import ALPHABET, CharModel, encode, train


def test_encode_drops_unknown_characters() -> None:
    text = "Hi 9é!<|endoftext|>\nA"
    assert "".join(ALPHABET[i] for i in encode(text)) == "hi !\n\na"


def test_rnn_matches_pytorch() -> None:
    model = CharModel("rnn", 12)
    tokens = encode("once upon a time")
    with torch.no_grad():
        want = model(tokens[None]).numpy()[0]
    params = model.export()
    h = rnn.start(params)
    for t, token in enumerate(tokens.tolist()):
        got, h = rnn.step(params, token, h)
        np.testing.assert_allclose(got, want[t], atol=1e-5)


def test_lstm_matches_pytorch() -> None:
    model = CharModel("lstm", 12)
    tokens = encode("once upon a time")
    with torch.no_grad():
        want = model(tokens[None]).numpy()[0]
    params = model.export()
    state = lstm.start(params)
    for t, token in enumerate(tokens.tolist()):
        got, state, gates = lstm.step(params, token, state)
        np.testing.assert_allclose(got, want[t], atol=1e-5)
        assert all(((0 < g) & (g < 1)).all() for g in gates.values())


def test_gradient_norms_match_autograd() -> None:
    """Rebuild both cells in PyTorch and compare the gradient of every earlier state."""
    tokens, target = encode("a red ball").tolist(), 5
    for kind, module in (("rnn", rnn), ("lstm", lstm)):
        params = CharModel(kind, 7).export()
        p = {k: torch.tensor(v) for k, v in params.items()}
        h = c = torch.zeros(7, dtype=torch.double)
        kept = []
        for token in tokens:
            z = p["W"][:, token] + p["U"] @ h + p["b"]
            if kind == "rnn":
                h = torch.tanh(z)
            else:
                i, f, g, o = z.chunk(4)
                c = f.sigmoid() * c + i.sigmoid() * g.tanh()
            seen = h if kind == "rnn" else c
            if not seen.requires_grad:
                seen.requires_grad_()
            seen.retain_grad()
            kept.append(seen)
            if kind == "lstm":
                h = o.sigmoid() * torch.tanh(c)
        (p["V"] @ h + p["c"]).log_softmax(0)[target].backward()
        want = [float(s.grad.norm()) for s in kept if s.grad is not None]
        assert len(want) == len(kept)
        np.testing.assert_allclose(module.gradient_norms(params, tokens, target), want, rtol=1e-6)


def test_training_beats_uniform_guessing(tmp_path: Path) -> None:
    data = encode("the cat sat on the mat. " * 200)
    for kind in ("rnn", "lstm"):
        model, loss = train(kind, data, 250, hidden=24, size=16, length=24, lr=1e-2)
        assert loss < 0.5 * np.log(len(ALPHABET))
        save_weights(tmp_path / "m.bin", model.export(), kind=kind)
        params, about = load_weights(tmp_path / "m.bin")
        assert about == {"kind": kind}
        np.testing.assert_allclose(params["U"], model.export()["U"], atol=1e-7)


def test_median_gradient_norms_is_reported_for_both_cells(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "t.txt").write_text("a small dog ran home. " * 100)
    for kind in ("rnn", "lstm"):
        save_weights(tmp_path / f"{kind}.bin", CharModel(kind, 5).export())
    measure_gradient_norms.main([str(tmp_path / f) for f in ("t.txt", "rnn.bin", "lstm.bin")])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == ["distance", "rnn", "lstm"]
    assert all(float(v) >= 0 for line in lines[1:] for v in line.split()[1:])
