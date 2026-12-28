"""Learn a vocabulary, then pretrain the language model on the same text.

    python -m ai.language.train_llm <text file> <output.bin> [steps]
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import Tensor, nn

from ai.core import Params, save_weights
from ai.language.bpe import Tokenizer, learn
from ai.sequence.train_chars import fit

VOCABULARY = 2048
CONTEXT = 256


class RMSNorm(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        return x * (x.pow(2).mean(-1, keepdim=True) + 1e-5).rsqrt() * self.weight


def rotate(x: Tensor) -> Tensor:
    n, half = x.shape[-2], x.shape[-1] // 2
    rate = 10000.0 ** (-torch.arange(half, device=x.device) / half)
    angle = torch.arange(n, device=x.device)[:, None] * rate
    a, b = x.chunk(2, -1)
    return torch.cat([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1)


class Block(nn.Module):
    def __init__(self, width: int, heads: int, groups: int, hidden: int) -> None:
        super().__init__()
        self.size, self.share = width // heads, heads // groups

        def linear(a: int, b: int) -> nn.Linear:
            return nn.Linear(a, b, bias=False)

        self.n1, self.n2 = RMSNorm(width), RMSNorm(width)
        self.q, self.o = linear(width, width), linear(width, width)
        self.k, self.v = (linear(width, groups * self.size) for _ in range(2))
        self.gate, self.up = linear(width, hidden), linear(width, hidden)
        self.down = linear(hidden, width)

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        z = self.n1(x)
        q, k, v = (m(z).view(b, n, -1, self.size).transpose(1, 2) for m in (self.q, self.k, self.v))
        mixed = self.attend(rotate(q), rotate(k), v)
        x = x + self.o(mixed.transpose(1, 2).reshape(b, n, d))
        z = self.n2(x)
        return x + self.down(nn.functional.silu(self.gate(z)) * self.up(z))

    def attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        k, v = (m.repeat_interleave(self.share, 1) for m in (k, v))
        return nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)


class LanguageModel(nn.Module):
    def __init__(self, vocabulary: int, width: int = 160, heads: int = 4, groups: int = 2,
                 hidden: int = 432, depth: int = 4) -> None:
        super().__init__()
        self.token = nn.Embedding(vocabulary, width)
        nn.init.normal_(self.token.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(width, heads, groups, hidden) for _ in range(depth))
        self.norm = RMSNorm(width)

    def forward(self, x: Tensor) -> Tensor:
        z = self.token(x)
        for block in self.blocks:
            z = block(z)
        return self.norm(z) @ self.token.weight.T

    def export(self) -> Params:
        p = {k: v.detach().cpu().double().numpy() for k, v in self.named_parameters()}
        return {k.replace("blocks.", "b").replace(".weight", "").replace("norm", "n"): v
                for k, v in p.items()}


def matrices(params: Params) -> tuple[str, ...]:
    """The tensors stored as int8: every matrix, which is nearly all of the parameters."""
    return tuple(k for k, v in params.items() if v.ndim == 2)


def main(argv: list[str], vocabulary: int = VOCABULARY) -> None:
    text = Path(argv[0]).read_text()
    steps = int(argv[2]) if len(argv) > 2 else 5000
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    # The held-out tenth must not influence the vocabulary either.
    merges = learn(text[: len(text) * 9 // 10], vocabulary)
    tokenizer = Tokenizer(merges)
    data = torch.tensor(tokenizer.encode(text))
    print(f"{len(data)} tokens, {len(text) / len(data):.2f} characters per token", flush=True)
    torch.manual_seed(0)
    model = LanguageModel(vocabulary).to(device)
    held_out = fit(model, data, steps, size=64, length=CONTEXT, lr=2e-3, device=device, name="llm")
    params = model.export()
    save_weights(Path(argv[1]), params, int8=matrices(params), heads=4, context=CONTEXT,
                 merges=merges, held_out_loss=round(held_out, 4))
    print(f"held-out loss {held_out:.4f} nats per token")


if __name__ == "__main__":
    main(sys.argv[1:])
