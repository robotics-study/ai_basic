"""Train the vision-language decoder on top of the frozen CLIP image encoder.

    python -m ai.multimodal.train_vlm <clip.bin> <output.bin> [steps]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from ai.attention.train_transformer import Block, export, load
from ai.core import Params, load_weights, save_weights
from ai.multimodal.scenes import INDEX, VOCABULARY, Scene, ids, questions
from ai.multimodal.train_clip import ImageEncoder, bank
from ai.multimodal.vlm import LONGEST

WIDTH = 96
PATCHES = 16
CONTEXT = 64    # 16 image tokens, a question of at most 7 words, ?, an answer and <end>


class Decoder(nn.Module):
    def __init__(self, vision: int = 64, width: int = WIDTH, heads: int = 4,
                 depth: int = 3, vocabulary: int = len(VOCABULARY)) -> None:
        super().__init__()
        self.m = nn.ModuleDict({"up": nn.Linear(vision, width), "down": nn.Linear(width, width)})
        self.token = nn.Embedding(vocabulary, width)
        self.position = nn.Embedding(CONTEXT, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocabulary)

    def forward(self, features: Tensor, tokens: Tensor) -> Tensor:
        image = self.m["down"](self.m["up"](features).relu())
        z = torch.cat([image, self.token(tokens)], 1)
        z = z + self.position(torch.arange(z.shape[1], device=z.device))
        for block in self.blocks:
            z = block(z)
        return self.head(self.norm(z))

    def export(self) -> Params:
        return export(self)


def examples(scene: Scene, rng: np.random.Generator) -> tuple[list[int], int]:
    """One random question with its answer, and the index where the answer starts."""
    question, answer = questions(scene)[int(rng.integers(len(questions(scene))))]
    prompt = [*ids(question), INDEX["?"]]
    return [*prompt, *ids(answer), INDEX["<end>"]], len(prompt)


def batch(scenes: list[Scene], rng: np.random.Generator, device: str) -> tuple[Tensor, Tensor]:
    """Inputs and targets. Targets are -100, which the loss ignores, except on the answer."""
    rows = [examples(s, rng) for s in scenes]
    longest = max(len(r) for r, _ in rows)
    tokens = torch.zeros(len(rows), longest, dtype=torch.long)
    targets = torch.full((len(rows), PATCHES + longest), -100, dtype=torch.long)
    for i, (r, start) in enumerate(rows):
        tokens[i, : len(r)] = torch.tensor(r)
        # The output at position j predicts token j + 1, so the answer is read one step early.
        targets[i, PATCHES + start - 1: PATCHES + len(r) - 1] = torch.tensor(r[start:])
    return tokens.to(device), targets.to(device)


def features_of(vision: Params, images: np.ndarray, device: str) -> Tensor:
    encoder = ImageEncoder()
    load(encoder, vision, "v.")
    encoder.to(device).eval()
    with torch.no_grad():
        return torch.cat([encoder.stream(torch.from_numpy(images[i: i + 1000]).to(device))[:, 1:]
                          for i in range(0, len(images), 1000)])


def train(vision: Params, steps: int, count: int = 60000, size: int = 128,
          device: str = "cpu") -> Decoder:
    torch.manual_seed(0)
    scenes, images = bank(count, 2)
    features = features_of(vision, images, device)
    model = Decoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=steps,
                                                   pct_start=0.1)
    rng = np.random.default_rng(3)
    for step in range(steps):
        pick = rng.choice(count, size, replace=False)
        tokens, targets = batch([scenes[i] for i in pick], rng, device)
        scores = model(features[torch.from_numpy(pick).to(device)], tokens)
        loss = nn.functional.cross_entropy(scores.flatten(0, 1), targets.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 500 == 0:
            print(f"vlm {step + 1}/{steps} loss {loss.item():.4f}", flush=True)
    return model.cpu()


def main(argv: list[str], count: int = 60000) -> None:
    steps = int(argv[2]) if len(argv) > 2 else 6000
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    vision, _ = load_weights(Path(argv[0]))
    model = train(vision, steps, count, device=device)
    save_weights(Path(argv[1]), model.export(), heads=4, vocabulary=VOCABULARY, longest=LONGEST)


if __name__ == "__main__":
    main(sys.argv[1:])
