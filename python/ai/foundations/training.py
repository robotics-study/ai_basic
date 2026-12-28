"""Mini-batch training of the multilayer perceptron with any of the update rules."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ai.foundations.mlp import Spec, backward, forward, init, squared_loss
from ai.foundations.optimization import Optimizer, State, step
from ai.foundations.rng import Rng

Array = NDArray[np.float64]


class Run:
    def __init__(self, spec: Spec, opt: Optimizer, x: Array, y: Array, batch: int,
                 seed: int) -> None:
        self.spec, self.opt, self.x, self.y, self.batch = spec, opt, x, y, batch
        self.rng = Rng(seed)
        self.params = init(spec, self.rng)
        self.state = State()
        self.order: list[int] = []

    def advance(self, scale: float = 1) -> float:
        """One step on the next batch. Returns the loss of the batch before the step."""
        if len(self.order) < self.batch:
            self.order = self.rng.permutation(len(self.x))
        rows, self.order = self.order[: self.batch], self.order[self.batch :]
        t = forward(self.spec, self.params, self.x[rows])
        loss, d = squared_loss(t.z[-1], self.y[rows])
        grads, _ = backward(self.spec, self.params, t, d)
        self.params = step(self.opt, self.params, grads, self.state, scale)
        return loss

    def loss(self) -> float:
        """Loss over all examples."""
        return squared_loss(forward(self.spec, self.params, self.x).z[-1], self.y)[0]
