"""Train the vision-language-action model by behaviour cloning of the scripted expert.

    python -m ai.action.train_vla <output.bin> <episodes> [steps] [--from clip.bin vlm.bin]
                                  [--hold-out shape] [--co-train]

Without --from, every weight starts at random. With it, the image encoder starts from CLIP and the
projector and decoder from the vision-language model, and the new token rows start at random.
With --hold-out, no instruction names that shape, although such objects still appear in scenes.
With --co-train, every step also trains on a batch of scene questions, as in co-fine-tuning.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from ai.attention.train_transformer import export, load, short
from ai.core import Params, load_weights, save_weights
from ai.multimodal import train_vlm
from ai.multimodal.clip import patches
from ai.multimodal.train_clip import ImageEncoder, bank
from ai.multimodal.train_vlm import PATCHES, Decoder

from . import tabletop
from .vla import INDEX, VOCABULARY, prompt

NOISE = 0.3     # probability that the executed action is a random one


class Vla(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.image = ImageEncoder()
        self.decoder = Decoder(vocabulary=len(VOCABULARY))

    def forward(self, x: Tensor, tokens: Tensor) -> Tensor:
        return self.decoder(self.image.stream(x)[:, 1:], tokens)

    def start_from(self, vision: Params, language: Params) -> None:
        load(self.image, vision, "v.")
        with torch.no_grad():
            for name, value in self.decoder.named_parameters():
                old = torch.from_numpy(language[short(name)])
                # The vocabulary only grew at its end, so the old token rows keep their meaning.
                value[: len(old)].copy_(old)

    def export(self) -> Params:
        return {**export(self.image, "v."), **export(self.decoder)}


def collect(episodes: int, seed: int, held_out: str = "") -> tuple[np.ndarray, list[list[int]]]:
    """Camera images and token rows (instruction, ?, expert action). With probability NOISE the
    executed action is random, so the data also covers states slightly off the expert's path."""
    rng = np.random.default_rng(seed)
    images, rows = [], []
    for _ in range(episodes):
        world, goal = tabletop.reset_where(rng, lambda g: held_out not in g.words)
        for _ in range(tabletop.LIMIT):
            if tabletop.done(world, goal):
                break
            label = tabletop.expert(world, goal)
            images.append(patches(tabletop.render(world, rng)))
            rows.append([*prompt(goal.words), *(INDEX[t] for t in tabletop.tokens(*label))])
            if rng.random() < NOISE:
                dx, dy = (int(d) for d in rng.integers(-3, 4, 2))
                label = (dx, dy, bool(rng.random() < 0.5))
            world = tabletop.step(world, *label)
    return np.stack(images).astype(np.float32), rows


def batch(rows: list[list[int]], device: str) -> tuple[Tensor, Tensor]:
    longest = max(map(len, rows))
    tokens = torch.zeros(len(rows), longest - 1, dtype=torch.long)
    targets = torch.full((len(rows), PATCHES + longest - 1), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        tokens[i, : len(r) - 1] = torch.tensor(r[:-1])
        # The last three outputs before each action token predict it.
        targets[i, PATCHES + len(r) - 4: PATCHES + len(r) - 1] = torch.tensor(r[-3:])
    return tokens.to(device), targets.to(device)


def train(images: np.ndarray, rows: list[list[int]], steps: int,
          start: tuple[Params, Params] | None, size: int = 128, device: str = "cpu",
          co_train: int = 0) -> Vla:
    """co_train is the number of scene-question examples drawn once and mixed into every step."""
    torch.manual_seed(0)
    model = Vla()
    if start:
        model.start_from(*start)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 5e-4, total_steps=steps,
                                                   pct_start=0.1)
    rng = np.random.default_rng(4)
    scenes, pictures = bank(co_train, 5) if co_train else ([], np.zeros(0))
    cross = nn.functional.cross_entropy
    for i in range(steps):
        pick = rng.choice(len(rows), size)
        tokens, targets = batch([rows[j] for j in pick], device)
        scores = model(torch.from_numpy(images[pick]).to(device), tokens)
        loss = cross(scores.flatten(0, 1), targets.flatten())
        if co_train:
            other = rng.choice(co_train, size)
            tokens, targets = train_vlm.batch([scenes[j] for j in other], rng, device)
            scores = model(torch.from_numpy(pictures[other]).to(device), tokens)
            loss = loss + cross(scores.flatten(0, 1), targets.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if (i + 1) % 500 == 0:
            print(f"vla {i + 1}/{steps} loss {loss.item():.4f}", flush=True)
    return model.cpu()


def main(argv: list[str]) -> None:
    start = None
    if "--from" in argv:
        at = argv.index("--from")
        start = (load_weights(Path(argv[at + 1]))[0], load_weights(Path(argv[at + 2]))[0])
        argv = argv[:at] + argv[at + 3:]
    co_train = 20000 if "--co-train" in argv else 0
    argv = [a for a in argv if a != "--co-train"]
    held_out = ""
    if "--hold-out" in argv:
        at = argv.index("--hold-out")
        held_out = argv[at + 1]
        argv = argv[:at] + argv[at + 2:]
    episodes = int(argv[1])
    steps = int(argv[2]) if len(argv) > 2 else 4000
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    images, rows = collect(episodes, 0, held_out)
    model = train(images, rows, steps, start, device=device, co_train=co_train)
    save_weights(Path(argv[0]), model.export(), heads=4, vocabulary=VOCABULARY,
                 pretrained=start is not None, episodes=episodes, samples=len(rows),
                 held_out=held_out, co_train=co_train > 0)


if __name__ == "__main__":
    main(sys.argv[1:])
