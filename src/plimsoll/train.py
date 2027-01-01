"""A training loop that keeps the numbers a diagnosis needs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .nn import Sequential
from .tensor import Tensor, as_tensor


@dataclass
class TrainingRun:
    """Losses and per-parameter gradient norms, one entry per step."""

    losses: list[float] = field(default_factory=list)
    gradient_norms: dict[str, list[float]] = field(default_factory=dict)
    zero_grad_fraction: dict[str, list[float]] = field(default_factory=dict)
    steps: int = 0
    learning_rate: float = 0.0

    @property
    def final_loss(self) -> float:
        return self.losses[-1] if self.losses else float("nan")

    @property
    def first_loss(self) -> float:
        return self.losses[0] if self.losses else float("nan")


def mse(predictions: Tensor, targets: Tensor) -> Tensor:
    return ((predictions - targets) ** 2).mean()


def softmax_cross_entropy(logits: Tensor, one_hot: Tensor) -> Tensor:
    """Cross entropy computed from logits, shifted for numerical safety."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_normaliser = shifted.exp().sum(axis=1, keepdims=True).log()
    log_probabilities = shifted - log_normaliser
    return -((log_probabilities * one_hot).sum(axis=1)).mean()


def train(
    model: Sequential,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    features: np.ndarray,
    targets: np.ndarray,
    *,
    steps: int = 200,
    learning_rate: float = 0.1,
    momentum: float = 0.0,
) -> TrainingRun:
    """Run ``steps`` full-batch updates and record what the gradients looked like."""
    run = TrainingRun(steps=steps, learning_rate=learning_rate)
    parameters = model.parameters()
    velocity = {name: np.zeros_like(tensor.data) for name, tensor in parameters.items()}
    inputs = as_tensor(features)
    expected = as_tensor(targets)

    for _ in range(steps):
        # numpy would print a warning per overflowing op; the diagnosis is where
        # a non-finite loss or gradient gets reported, so keep the log clean here.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            model.zero_grad()
            loss = loss_fn(model(inputs), expected)
            loss.backward()
        run.losses.append(float(loss.item()))
        for name, tensor in parameters.items():
            run.gradient_norms.setdefault(name, []).append(float(np.linalg.norm(tensor.grad)))
            dead = float(np.mean(tensor.grad == 0.0))
            run.zero_grad_fraction.setdefault(name, []).append(dead)
            velocity[name] = momentum * velocity[name] - learning_rate * tensor.grad
            tensor.data = tensor.data + velocity[name]
    return run
