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
    def __init__(self, width: int, heads: int, causal: bool = True) -> None:
        super().__init__()
        self.heads, self.causal = heads, causal
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """`mask` is true where a position (row) may read another one, and replaces `causal`."""
        b, n, d = x.shape
        z = self.n1(x)
        q, k, v = (m(z).view(b, n, self.heads, -1).transpose(1, 2)
                   for m in (self.q, self.k, self.v))
        mixed = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=self.causal and mask is None)
        x = x + self.o(mixed.transpose(1, 2).reshape(b, n, d))
        return x + self.down(self.up(self.n2(x)).relu())


class Transformer(nn.Module):
    def __init__(self, width: int = 96, heads: int = 4, depth: int = 3,
                 symbols: int = len(ALPHABET), context: int = CONTEXT) -> None:
        super().__init__()
        self.token = nn.Embedding(symbols, width)
        self.position = nn.Embedding(context, width)
        for table in (self.token, self.position):
            nn.init.normal_(table.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, symbols)

    def forward(self, x: Tensor) -> Tensor:
        z = self.token(x) + self.position(torch.arange(x.shape[1], device=x.device))
        for block in self.blocks:
            z = block(z)
        return self.head(self.norm(z))

    def export(self) -> Params:
        return export(self)


SHORT = {"token.weight": "token", "position.weight": "position", "norm.weight": "n.g",
         "norm.bias": "n.b", "head.weight": "V", "head.bias": "c"}


def short(name: str) -> str:
    """The name of a parameter in the weight file, e.g. blocks.0.n1.weight -> b0.n1.g."""
    head, found, tail = name.rpartition("blocks.")
    if found:
        i, rest = tail.split(".", 1)
        name = f"{head}b{i}.{rest}"
    elif name in SHORT:
        return SHORT[name]
    layer, _, kind = name.rpartition(".")
    if kind == "weight":
        # Normalization layers are named n, n1, n2 and keep a gain; other weights are matrices.
        return layer + (".g" if layer.rsplit(".", 1)[-1][0] == "n" else "")
    return layer + ".b" if kind == "bias" else name


def export(module: nn.Module, prefix: str = "") -> Params:
    return {prefix + short(name): value.detach().cpu().double().numpy()
            for name, value in module.named_parameters()}


def load(module: nn.Module, params: Params, prefix: str = "") -> None:
    """Copy weights saved by export back into a module of the same shape."""
    with torch.no_grad():
        for name, value in module.named_parameters():
            value.copy_(torch.from_numpy(params[prefix + short(name)]))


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
