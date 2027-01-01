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
    clip_norm: float | None = None,
) -> TrainingRun:
    """Run ``steps`` full-batch updates and record what the gradients looked like."""
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if not np.isfinite(learning_rate) or learning_rate < 0:
        raise ValueError("learning_rate must be finite and non-negative")
    if not np.isfinite(momentum) or momentum < 0:
        raise ValueError("momentum must be finite and non-negative")
    if clip_norm is not None and (not np.isfinite(clip_norm) or clip_norm <= 0):
        raise ValueError("clip_norm must be finite and positive")

    inputs = as_tensor(features)
    expected = as_tensor(targets)
    if inputs.ndim == 0 or expected.ndim == 0 or inputs.shape[0] != expected.shape[0]:
        raise ValueError("features and targets must have the same number of rows")

    run = TrainingRun(steps=steps, learning_rate=learning_rate)
    parameters = model.parameters()
    velocity = {name: np.zeros_like(tensor.data) for name, tensor in parameters.items()}

    for _ in range(steps):
        # numpy would print a warning per overflowing op; the diagnosis is where
        # a non-finite loss or gradient gets reported, so keep the log clean here.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            model.zero_grad()
            loss = loss_fn(model(inputs), expected)
            loss.backward()
            run.losses.append(float(loss.item()))

            norms: dict[str, float] = {}
            for name, tensor in parameters.items():
                norm = float(np.linalg.norm(tensor.grad))
                norms[name] = norm
                run.gradient_norms.setdefault(name, []).append(norm)
                dead = float(np.mean(tensor.grad == 0.0))
                run.zero_grad_fraction.setdefault(name, []).append(dead)

            if clip_norm is not None:
                global_norm = float(np.sqrt(sum(n * n for n in norms.values())))
                scale = (
                    clip_norm / global_norm
                    if np.isfinite(global_norm) and global_norm > clip_norm
                    else 1.0
                )
            else:
                scale = 1.0

            for name, tensor in parameters.items():
                grad = tensor.grad * scale if scale != 1.0 else tensor.grad
                velocity[name] = momentum * velocity[name] - learning_rate * grad
                tensor.data = tensor.data + velocity[name]
    return run
