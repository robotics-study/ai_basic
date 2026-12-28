from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ai.core import load_weights, save_weights, softmax
from ai.language import bpe, lora, measure_lora, train_lora
from ai.language.llm import forward
from ai.language.train_llm import LanguageModel
from ai.language.train_lora import Low, adapter, add_lora, add_prefix


def test_loss_counts_the_answer_only() -> None:
    tokenizer = bpe.Tokenizer([])
    request = lora.instruction(["dog", "ball", "sun"])
    assert request == "Write one sentence with the words dog, ball and sun."
    tokens, targets = lora.example(tokenizer, request, "A dog.")
    answer = [t for t in targets if t != lora.IGNORE]
    assert tokenizer.decode(answer) == " A dog." + bpe.END
    n = len(tokens) - len(answer)
    assert targets[:n] == [lora.IGNORE] * n and targets[n:-1] == tokens[n + 1:]

    rng = np.random.default_rng(0)
    scores = rng.normal(size=(len(tokens), len(tokenizer.vocabulary)))
    want = -np.mean([np.log(softmax(scores[n + i])[w]) for i, w in enumerate(answer)])
    assert lora.masked_loss(scores, targets) == pytest.approx(want)
    other = scores.copy()
    other[:n] = rng.normal(size=other[:n].shape)
    assert lora.masked_loss(other, targets) == lora.masked_loss(scores, targets)


def test_gradients_match_autograd() -> None:
    torch.manual_seed(0)
    layer = Low(nn.Linear(5, 7, bias=False).double(), 2).double()
    with torch.no_grad():
        layer.B.normal_()
    x = torch.randn(4, 5, dtype=torch.double)
    merged = (layer.base.weight + layer.scale * layer.B @ layer.A).detach().requires_grad_()
    layer(x).sin().sum().backward()
    (x @ merged.T).sin().sum().backward()
    assert merged.grad is not None and layer.A.grad is not None and layer.B.grad is not None
    da, db = lora.gradients(merged.grad.numpy(), layer.A.detach().numpy(),
                            layer.B.detach().numpy(), layer.scale)
    np.testing.assert_allclose(da, layer.A.grad.numpy())
    np.testing.assert_allclose(db, layer.B.grad.numpy())


def test_the_first_step_moves_b_only_and_projects_the_gradient() -> None:
    rng = np.random.default_rng(0)
    g, a, b, s, lr = rng.normal(size=(7, 5)), rng.normal(size=(2, 5)), np.zeros((7, 2)), 4.0, 0.1
    da, db = lora.gradients(g, a, b, s)
    assert np.all(da == 0)
    np.testing.assert_allclose(s * (b - lr * db) @ a, -lr * s**2 * g @ a.T @ a)


def test_rank_and_singular_values() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(3, 9)), rng.normal(size=(8, 3))
    full = np.linalg.svd(b @ a, compute_uv=False)
    np.testing.assert_allclose(lora.singular_values(a, b), full[:3])
    assert np.all(full[3:] < 1e-12)
    # A gradient is a sum of one outer product per token.
    delta, x = rng.normal(size=(8, 2)), rng.normal(size=(2, 9))
    assert np.linalg.matrix_rank(delta @ x) == 2


def small() -> LanguageModel:
    torch.manual_seed(0)
    return LanguageModel(50, width=16, heads=4, groups=2, hidden=24, depth=2)


def test_merged_matrix_gives_the_same_model() -> None:
    model = small()
    base = model.export()
    x = torch.randint(50, (9,))
    with torch.no_grad():
        before = model(x[None])
        add_lora(model, 2)
        np.testing.assert_allclose(model(x[None]), before)
        for block in model.blocks:
            for name in train_lora.TARGETS:
                getattr(block, name).B.normal_(std=0.1)
        want = model(x[None])[0].numpy()
    merged = lora.merge(base, adapter(model), train_lora.ALPHA / 2)
    np.testing.assert_allclose(forward(merged, x.tolist(), 4)["scores"], want, atol=1e-4)
    assert merged["b0.k"] is base["b0.k"]


def test_prefix_mixes_two_attention_outputs() -> None:
    rng = np.random.default_rng(0)
    q, k, v = (rng.normal(size=(n, 4)) for n in (3, 5, 5))
    pk, pv = rng.normal(size=(2, 2, 4))
    out, share = lora.prefix_attention(q, k, v, pk, pv)
    plain = softmax(q @ k.T / 2) @ v
    own = softmax(q @ pk.T / 2) @ pv
    np.testing.assert_allclose(out, (1 - share)[:, None] * plain + share[:, None] * own)


def test_prefix_changes_the_model_and_only_the_prefix_is_trained() -> None:
    model = small()
    x = torch.randint(50, (1, 9))
    with torch.no_grad():
        before = model(x)
    add_prefix(model, 3)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 2 * 2 * 2 * 3 * 4
    after = model(x)
    assert not torch.allclose(before, after)
    changed = x.clone()
    changed[0, -1] = (x[0, -1] + 1) % 50
    # Tokens still do not read later ones.
    torch.testing.assert_close(model(changed)[:, :-1], after[:, :-1])


def test_used_counts_whole_words() -> None:
    assert lora.used(["dog", "sun"], "The Dog's sunny day") == 0.5


def test_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                  monkeypatch: pytest.MonkeyPatch) -> None:
    story = "One day a {} saw the {} near a {} and had fun."
    names = ["fox", "cat", "cow", "hen", "pig", "owl"]
    text = bpe.END.join(story.format(names[i % 6], names[(i + 1) % 6], names[(i + 2) % 6])
                        for i in range(300))
    (tmp_path / "t.txt").write_text(text)
    monkeypatch.setattr(train_lora, "COMMON", 0)
    params = LanguageModel(97, width=160).export()
    save_weights(tmp_path / "m.bin", params, merges=[])
    args = [str(tmp_path / f) for f in ("t.txt", "m.bin", "a.bin")]
    train_lora.main([*args, "1"], ranks=(1, 2))
    saved, about = load_weights(tmp_path / "a.bin")
    assert about["ranks"] == [1, 2] and saved["r2.b0.q.A"].shape[0] == 2
    capsys.readouterr()
    # Two held-out tasks are enough to run every branch.
    whole = measure_lora.prepare
    monkeypatch.setattr(measure_lora, "prepare",
                        lambda argv: (*whole(argv)[:3], whole(argv)[3][:2]))
    measure_lora.main([*args, "1"], answers=2, length=2)
    out = capsys.readouterr().out
    assert "LoRA r=2" in out and "prefix of 16" in out and "all weights" in out


def test_training_reports_its_loss(capsys: pytest.CaptureFixture[str]) -> None:
    model = LanguageModel(97, width=16, heads=4, groups=2, hidden=24, depth=1)
    add_lora(model, 1)
    task = train_lora.Task(["a", "b", "c"], "a b c")
    train_lora.fit(model, [task], bpe.Tokenizer([]), 100, 1e-3, batch=1)
    assert "100/100" in capsys.readouterr().out
