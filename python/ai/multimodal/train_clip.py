"""Train CLIP on synthetic scenes.

    python -m ai.multimodal.train_clip <output.bin> [steps] [--no-swaps]

--no-swaps keeps captions that bind the same words differently out of each batch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from ai.attention.train_transformer import Block, export
from ai.core import Params, save_weights
from ai.multimodal.clip import PATCH, patches
from ai.multimodal.scenes import INDEX, VOCABULARY, Scene, caption, ids, random_scene, render

WIDTH = 64
TEXT = 40       # longest caption of three objects is 23 words


class ImageEncoder(nn.Module):
    def __init__(self, width: int = WIDTH, heads: int = 4, depth: int = 3) -> None:
        super().__init__()
        self.patch = nn.Linear(3 * PATCH * PATCH, width)
        self.cls = nn.Parameter(torch.randn(1, width) * 0.02)
        self.position = nn.Parameter(torch.randn(17, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, heads, causal=False) for _ in range(depth))
        self.n = nn.LayerNorm(width)
        self.proj = nn.Linear(width, width, bias=False)

    def stream(self, x: Tensor) -> Tensor:
        """x: (batch, 16, 192) -> normalised rows (batch, 17, width)."""
        z = torch.cat([self.cls.expand(len(x), 1, -1), self.patch(x)], 1) + self.position
        for block in self.blocks:
            z = block(z)
        return self.n(z)

    def forward(self, x: Tensor) -> Tensor:
        return nn.functional.normalize(self.proj(self.stream(x)[:, 0]), dim=-1)


class TextEncoder(nn.Module):
    def __init__(self, width: int = WIDTH, heads: int = 4, depth: int = 2) -> None:
        super().__init__()
        self.token = nn.Embedding(len(VOCABULARY), width)
        self.position = nn.Embedding(TEXT, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.n = nn.LayerNorm(width)
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, tokens: Tensor, ends: Tensor) -> Tensor:
        z = self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        for block in self.blocks:
            z = block(z)
        # Positions after <end> are padding, which a causal block cannot pass back to <end>.
        return nn.functional.normalize(self.proj(self.n(z[torch.arange(len(z)), ends])), dim=-1)


class Clip(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.image, self.text = ImageEncoder(), TextEncoder()
        self.scale = nn.Parameter(torch.tensor([float(np.log(1 / 0.07))]))

    def export(self) -> Params:
        return {**export(self.image, "v."), **export(self.text, "t."),
                "scale": self.scale.detach().cpu().double().numpy()}


def bank(count: int, seed: int, most: int = 3) -> tuple[list[Scene], np.ndarray]:
    """Scenes with their rendered patches, drawn once and reused by every batch."""
    rng = np.random.default_rng(seed)
    scenes = [random_scene(rng, most) for _ in range(count)]
    return scenes, np.stack([patches(render(s, rng)) for s in scenes]).astype(np.float32)


def texts(captions: list[list[str]], device: str) -> tuple[Tensor, Tensor]:
    rows = [[*ids(c), INDEX["<end>"]] for c in captions]
    tokens = torch.zeros(len(rows), max(map(len, rows)), dtype=torch.long)
    for i, r in enumerate(rows):
        tokens[i, : len(r)] = torch.tensor(r)
    return tokens.to(device), torch.tensor([len(r) - 1 for r in rows], device=device)


def loss_of(model: Clip, x: Tensor, captions: list[list[str]], device: str) -> Tensor:
    image = model.image(x)
    text = model.text(*texts(captions, device))
    logits = model.scale.exp() * image @ text.T
    # Two scenes in a batch can share a caption, and then both pairings are correct.
    same = torch.tensor([[a == b for b in captions] for a in captions], dtype=torch.float32,
                        device=device)
    target = same / same.sum(1, keepdim=True)
    cross = nn.functional.cross_entropy
    return (cross(logits, target) + cross(logits.T, target)) / 2


def distinct_bags(order: np.ndarray, scenes: list[Scene], size: int) -> np.ndarray:
    """The first scenes of order whose captions differ as multisets of words. Such a batch has no
    negative caption that uses the same words as a positive one with a different binding."""
    seen: set[tuple[str, ...]] = set()
    kept = []
    for i in order:
        bag = tuple(sorted(caption(scenes[i])))
        if bag not in seen:
            seen.add(bag)
            kept.append(i)
            if len(kept) == size:
                break
    return np.array(kept)


def train(steps: int, count: int = 60000, size: int = 256, device: str = "cpu",
          swaps: bool = True) -> Clip:
    torch.manual_seed(0)
    scenes, images = bank(count, 0)
    model = Clip().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=steps,
                                                   pct_start=0.1)
    rng = np.random.default_rng(1)
    for step in range(steps):
        if swaps:
            pick = rng.choice(count, size, replace=False)
        else:
            pick = distinct_bags(rng.permutation(count), scenes, size)
        x = torch.from_numpy(images[pick]).to(device)
        loss = loss_of(model, x, [caption(scenes[i]) for i in pick], device)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 500 == 0:
            print(f"clip {step + 1}/{steps} loss {loss.item():.3f}", flush=True)
    return model.cpu()


def main(argv: list[str], count: int = 60000) -> None:
    swaps = "--no-swaps" not in argv
    argv = [a for a in argv if a != "--no-swaps"]
    steps = int(argv[1]) if len(argv) > 1 else 4000
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = train(steps, count, device=device, swaps=swaps)
    save_weights(Path(argv[0]), model.export(), heads=4, vocabulary=VOCABULARY, swaps=swaps)


if __name__ == "__main__":
    main(sys.argv[1:])
