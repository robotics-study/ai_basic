"""Train the character transformer on the same text, windows and step count as the LSTM.

    python -m ai.attention.train_transformer <text file> <output.bin> [steps]
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import Tensor, nn

from ai.core import Params, save_weights
from ai.sequence.train_chars import ALPHABET, encode, fit

CONTEXT = 160


class Block(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        z = self.n1(x)
        q, k, v = (m(z).view(b, n, self.heads, -1).transpose(1, 2)
                   for m in (self.q, self.k, self.v))
        mixed = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(mixed.transpose(1, 2).reshape(b, n, d))
        return x + self.down(self.up(self.n2(x)).relu())


class Transformer(nn.Module):
    def __init__(self, width: int = 96, heads: int = 4, depth: int = 3) -> None:
        super().__init__()
        self.token = nn.Embedding(len(ALPHABET), width)
        self.position = nn.Embedding(CONTEXT, width)
        for table in (self.token, self.position):
            nn.init.normal_(table.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, len(ALPHABET))

    def forward(self, x: Tensor) -> Tensor:
        z = self.token(x) + self.position(torch.arange(x.shape[1], device=x.device))
        for block in self.blocks:
            z = block(z)
        return self.head(self.norm(z))

    def export(self) -> Params:
        short = {"token.weight": "token", "position.weight": "position", "norm.weight": "n.g",
                 "norm.bias": "n.b", "head.weight": "V", "head.bias": "c"}
        out = {}
        for name, value in self.named_parameters():
            if name.startswith("blocks."):
                _, i, layer, kind = name.split(".")
                suffix = {"weight": ".g" if layer[0] == "n" else "", "bias": ".b"}[kind]
                name = f"b{i}.{layer}{suffix}"
            out[short.get(name, name)] = value.detach().cpu().double().numpy()
        return out


def main(argv: list[str]) -> None:
    steps = int(argv[2]) if len(argv) > 2 else 6000
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    model = Transformer().to(device)
    held_out = fit(model, encode(Path(argv[0]).read_text()), steps, length=CONTEXT, device=device,
                   name="transformer")
    save_weights(Path(argv[1]), model.export(), alphabet=ALPHABET, heads=4, context=CONTEXT,
                 held_out_loss=round(held_out, 4))
    print(f"transformer held-out loss {held_out:.4f} nats per character")


if __name__ == "__main__":
    main(sys.argv[1:])
