"""Layers with explicit, seeded initialisation so a run is reproducible."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .tensor import Tensor, as_tensor

ACTIVATIONS = ("linear", "relu", "tanh")


class Dense:
    """A dense layer: ``activation(x @ weight + bias)``."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        rng: np.random.Generator,
        activation: str = "relu",
        name: str | None = None,
    ) -> None:
        if n_in <= 0 or n_out <= 0:
            raise ValueError("layer dimensions n_in and n_out must be positive")
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        scale = np.sqrt(2.0 / n_in) if activation == "relu" else np.sqrt(1.0 / n_in)
        self.weight = Tensor(rng.normal(0.0, scale, size=(n_in, n_out)), requires_grad=True)
        self.bias = Tensor(np.zeros(n_out), requires_grad=True)
        self.activation = activation
        self.name = name or f"dense{n_in}x{n_out}"

    def __call__(self, inputs: Tensor) -> Tensor:
        pre = as_tensor(inputs) @ self.weight + self.bias
        if self.activation == "relu":
            return pre.relu()
        if self.activation == "tanh":
            return pre.tanh()
        return pre

    def parameters(self) -> dict[str, Tensor]:
        return {f"{self.name}.weight": self.weight, f"{self.name}.bias": self.bias}


class Sequential:
    """A stack of dense layers."""

    def __init__(self, layers: Sequence[Dense]) -> None:
        if not layers:
            raise ValueError("a model needs at least one layer")
        self.layers = list(layers)

    def __call__(self, inputs: Any) -> Tensor:
        out = as_tensor(inputs)
        for layer in self.layers:
            out = layer(out)
        return out

    def parameters(self) -> dict[str, Tensor]:
        params: dict[str, Tensor] = {}
        for layer in self.layers:
            params.update(layer.parameters())
        return params

    def zero_grad(self) -> None:
        for tensor in self.parameters().values():
            tensor.zero_grad()

    def parameter_count(self) -> int:
        return sum(tensor.data.size for tensor in self.parameters().values())


def mlp(n_in: int, hidden: Sequence[int], n_out: int, rng: np.random.Generator) -> Sequential:
    """Build ``n_in -> hidden... -> n_out`` with ReLU inside and a linear head."""
    if n_in <= 0 or n_out <= 0:
        raise ValueError("n_in and n_out must be positive")
    if any(size <= 0 for size in hidden):
        raise ValueError("hidden layer sizes must be positive")
    sizes = [n_in, *hidden, n_out]
    layers = [
        Dense(sizes[index], sizes[index + 1], rng, activation="relu", name=f"layer{index}")
        for index in range(len(sizes) - 2)
    ]
    layers.append(
        Dense(
            sizes[-2],
            sizes[-1],
            rng,
            activation="linear",
            name=f"layer{len(sizes) - 2}",
        )
    )
    return Sequential(layers)
