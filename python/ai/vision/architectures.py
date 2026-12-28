"""Convolutional architectures as lists of layers, with their cost and their receptive field.

No weights are needed: parameters, multiplications and receptive fields follow from the shapes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Style = Literal["plain", "bottleneck", "separable", "convnext"]


@dataclass(frozen=True)
class Layer:
    """A convolution, or a pooling layer if it has no outputs of its own (weights = False)."""

    inp: int
    out: int
    k: int
    stride: int = 1
    groups: int = 1
    dilation: int = 1
    weights: bool = True
    extra: int = 2          # parameters per output map: 1 for a bias, 2 for batch normalization
    whole: bool = False     # reads one value per map, as in squeeze-and-excitation

    def parameters(self) -> int:
        if not self.weights:
            return 0
        return self.out * (self.inp // self.groups * self.k**2 + self.extra)

    def size(self, n: int) -> int:
        """Output size with "same" padding."""
        return n if self.whole else math.ceil(n / self.stride)

    def multiplications(self, n: int) -> int:
        """For an output of n x n positions."""
        if not self.weights:
            return 0
        return self.out * (self.inp // self.groups) * self.k**2 * (1 if self.whole else n * n)


@dataclass(frozen=True)
class Block:
    name: str
    layers: tuple[Layer, ...]
    residual: bool = False                  # the input is added to the output
    shortcut: tuple[Layer, ...] = ()        # layers on the path of the input
    scales: int = 0                         # further parameters, such as a scale per map


@dataclass(frozen=True)
class Network:
    name: str
    size: int                               # height and width of the input
    blocks: tuple[Block, ...]
    classes: int = 1000
    hidden: tuple[int, ...] = ()            # fully connected layers before the last one
    final: int = 1                          # positions per axis read by the first of them
    norm: int = 0                           # normalization in front of the classifier


@dataclass(frozen=True)
class Report:
    name: str
    maps: int
    size: int
    parameters: int
    multiplications: int
    field: int              # width of the receptive field in input pixels
    step: int               # distance between adjacent units in input pixels
    variance: float         # of the influence of the input pixels on one unit, along one axis


def report(net: Network) -> list[Report]:
    """One row per block, then one for the classifier."""
    out = []
    n, maps, field, step, variance = net.size, 3, 1, 1, 0.0
    for block in net.blocks:
        parameters, products, before, added = block.scales, 0, n, 0.0
        for layer in block.layers:
            n = layer.size(n)
            parameters += layer.parameters()
            products += layer.multiplications(n)
            if not layer.whole:
                field += layer.dilation * (layer.k - 1) * step
                # A uniform kernel of k taps has the variance (k^2 - 1) / 12.
                added += (layer.dilation * step) ** 2 * (layer.k**2 - 1) / 12
                step *= layer.stride
                maps = layer.out
        for layer in block.shortcut:
            parameters += layer.parameters()
            products += layer.multiplications(layer.size(before))
        # Half of the influence passes along the shortcut, which adds no spread.
        variance += added / 2 if block.residual else added
        out.append(Report(block.name, maps, n, parameters, products, field, step, variance))
    inp, parameters, products = maps * net.final**2, net.norm, 0
    for units in (*net.hidden, net.classes):
        parameters += (inp + 1) * units
        products += inp * units
        inp = units
    return [*out, Report("classifier", net.classes, 1, parameters, products, net.size, 0, variance)]


def spread(influence: Array, layer: Layer, size: int) -> Array:
    """Distribute the influence on the outputs of a layer over its inputs, along both axes."""
    if layer.whole or (layer.k == 1 and layer.stride == 1):
        return influence
    reach = layer.dilation * (layer.k - 1)
    # The padding that "same" adds, with the smaller part first.
    before = max((influence.shape[0] - 1) * layer.stride + reach + 1 - size, 0) // 2
    for _ in range(2):
        out = np.zeros((size, influence.shape[1]))
        for u in range(layer.k):
            at = layer.stride * np.arange(len(influence)) + layer.dilation * u - before
            inside = (at >= 0) & (at < size)
            out[at[inside]] += influence[inside] / layer.k
        influence = out.T
    return influence


def influence(net: Network, upto: int) -> Array:
    """Derivative of the central unit after block `upto` by every input pixel.

    All kernels are uniform with sum 1 and there is no activation function, so the result shows
    the effect of the architecture alone. Residual blocks average their two paths.
    """
    sizes = [net.size]
    for block in net.blocks[:upto + 1]:
        for layer in block.layers:
            sizes.append(layer.size(sizes[-1]))
    g = np.zeros((sizes[-1], sizes[-1]))
    g[sizes[-1] // 2, sizes[-1] // 2] = 1
    for block in net.blocks[upto::-1]:
        straight = g
        for layer in block.layers[::-1]:
            sizes.pop()
            g = spread(g, layer, sizes[-1])
        if block.residual:
            for layer in block.shortcut:
                straight = spread(straight, layer, sizes[-1])
            g = (straight + g) / 2
    return g


def vgg16() -> Network:
    blocks, inp = [], 3
    for stage, (count, out) in enumerate(((2, 64), (2, 128), (3, 256), (3, 512), (3, 512)), 1):
        for i in range(count):
            blocks.append(Block(f"conv{stage}.{i + 1}", (Layer(inp, out, 3, extra=1),)))
            inp = out
        blocks.append(Block(f"pool{stage}", (Layer(out, out, 2, 2, weights=False),)))
    return Network("VGG-16", 224, tuple(blocks), hidden=(4096, 4096), final=7)


def resnet(name: str, depths: tuple[int, ...], bottleneck: bool) -> Network:
    blocks = [Block("conv1", (Layer(3, 64, 7, 2),)),
              Block("pool1", (Layer(64, 64, 3, 2, weights=False),))]
    inp = 64
    for stage, count in enumerate(depths):
        width = 64 * 2**stage
        out = 4 * width if bottleneck else width
        for i in range(count):
            s = 2 if stage and not i else 1
            layers = ((Layer(inp, width, 1, s), Layer(width, width, 3), Layer(width, out, 1))
                      if bottleneck else (Layer(inp, out, 3, s), Layer(out, out, 3)))
            shortcut = () if inp == out and s == 1 else (Layer(inp, out, 1, s),)
            blocks.append(Block(f"conv{stage + 2}.{i + 1}", layers, True, shortcut))
            inp = out
    return Network(name, 224, tuple(blocks))


def separable(inp: int, out: int, k: int = 3, stride: int = 1, dilation: int = 1
              ) -> tuple[Layer, Layer]:
    return Layer(inp, inp, k, stride, inp, dilation), Layer(inp, out, 1)


def mobilenet() -> Network:
    blocks, inp = [Block("conv1", (Layer(3, 32, 3, 2),))], 32
    plan = ((64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2), *[(512, 1)] * 5, (1024, 2),
            (1024, 1))
    for i, (out, s) in enumerate(plan, 2):
        blocks.append(Block(f"conv{i}", separable(inp, out, stride=s)))
        inp = out
    return Network("MobileNet", 224, tuple(blocks))


def inverted(maps: int, k: int, dilation: int = 1) -> tuple[Layer, ...]:
    """Depthwise layer with one normalization, then 1x1 layers with four times as many maps."""
    return (Layer(maps, maps, k, groups=maps, dilation=dilation, extra=1 + 2),
            Layer(maps, 4 * maps, 1, extra=1), Layer(4 * maps, maps, 1, extra=1))


def convnext_tiny() -> Network:
    blocks, inp = [Block("stem", (Layer(3, 96, 4, 4, extra=3),))], 96
    for stage, (count, out) in enumerate(((3, 96), (3, 192), (9, 384), (3, 768)), 1):
        if stage > 1:
            blocks.append(Block(f"down{stage}", (Layer(inp, out, 2, 2, extra=1),), scales=2 * inp))
        # The output of every block is multiplied by a learned scale per map.
        blocks += [Block(f"conv{stage}.{i + 1}", inverted(out, 7), True, scales=out)
                   for i in range(count)]
        inp = out
    return Network("ConvNeXt-T", 224, tuple(blocks), norm=2 * 768)


def efficientnet(depth: float = 1, width: float = 1, size: int = 224) -> Network:
    """EfficientNet-B0 for the factors 1, 1 and the input size 224."""
    def maps(n: int) -> int:
        """Nearest multiple of 8 that does not lose more than a tenth."""
        rounded = max(8, int(n * width + 4) // 8 * 8)
        return rounded + 8 if rounded < 0.9 * n * width else rounded

    inp = maps(32)
    blocks = [Block("conv1", (Layer(3, inp, 3, 2),))]
    plan = ((1, 16, 1, 3, 1), (6, 24, 2, 3, 2), (6, 40, 2, 5, 2), (6, 80, 3, 3, 2),
            (6, 112, 3, 5, 1), (6, 192, 4, 5, 2), (6, 320, 1, 3, 1))
    for stage, (expand, wide, count, k, stride) in enumerate(plan, 2):
        out = maps(wide)
        for i in range(math.ceil(depth * count)):
            s, inner, few = stride if not i else 1, expand * inp, inp // 4
            layers = (*((Layer(inp, inner, 1),) if expand > 1 else ()),
                      Layer(inner, inner, k, s, inner),
                      Layer(inner, few, 1, extra=1, whole=True),
                      Layer(few, inner, 1, extra=1, whole=True), Layer(inner, out, 1))
            blocks.append(Block(f"conv{stage}.{i + 1}", layers, inp == out and s == 1))
            inp = out
    top = max(1280, maps(1280)) if width > 1 else 1280
    return Network("EfficientNet-B0", size, (*blocks, Block("conv9", (Layer(inp, top, 1),))))


def stack(style: Style, depth: int, k: int, dilation: int, residual: bool, width: int = 64,
          size: int = 96) -> Network:
    """Three stages of `depth` blocks. The first block of the later stages halves the size."""
    blocks, inp = [Block("conv1", (Layer(3, width, 3),))], width
    for stage in range(3):
        out = width * 2**stage
        if stage:
            blocks.append(Block(f"down{stage + 1}", (Layer(inp, out, 2, 2),)))
        layers = {
            "plain": (Layer(out, out, k, dilation=dilation),) * 2,
            "bottleneck": (Layer(out, out // 4, 1), Layer(out // 4, out // 4, k, dilation=dilation),
                           Layer(out // 4, out, 1)),
            "separable": separable(out, out, k, dilation=dilation) * 2,
            "convnext": inverted(out, k, dilation),
        }[style]
        blocks += [Block(f"conv{stage + 1}.{i + 1}", layers, residual) for i in range(depth)]
        inp = out
    return Network("stack", size, tuple(blocks), 10)


def networks() -> list[Network]:
    return [vgg16(), resnet("ResNet-34", (3, 4, 6, 3), False),
            resnet("ResNet-50", (3, 4, 6, 3), True), mobilenet(), efficientnet(), convnext_tiny()]
