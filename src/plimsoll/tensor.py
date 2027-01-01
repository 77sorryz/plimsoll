"""A small reverse-mode autodiff over numpy arrays.

Enough to build a two-layer network and to check its gradients by hand. Every
operation records a closure that pushes the upstream gradient back, so
``loss.backward()`` fills ``.grad`` on every tensor that asked for one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def as_tensor(value: Any) -> Tensor:
    return value if isinstance(value, Tensor) else Tensor(value)


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum a gradient back down to the shape a broadcast operand started with."""
    grad = np.asarray(grad, dtype=float)
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    """An array plus the gradient that flows into it."""

    def __init__(
        self,
        data: Any,
        requires_grad: bool = False,
        _children: tuple[Tensor, ...] = (),
        _op: str = "",
    ) -> None:
        self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.requires_grad = requires_grad
        self._backward: Callable[[], None] = lambda: None
        self._children = _children
        self._op = _op

    # -- basics ------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, op={self._op or 'leaf'})"

    def zero_grad(self) -> None:
        self.grad = np.zeros_like(self.data)

    def item(self) -> float:
        if self.data.size != 1:
            raise ValueError("item() needs a single-element tensor")
        return float(self.data.reshape(-1)[0])

    def backward(self) -> None:
        order: list[Tensor] = []
        seen: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]

        while stack:
            node, expanded = stack.pop()
            node_id = id(node)
            if expanded:
                order.append(node)
                continue
            if node_id in seen:
                continue
            seen.add(node_id)
            stack.append((node, True))
            for child in node._children:
                if id(child) not in seen:
                    stack.append((child, False))

        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            node._backward()

    def _result(self, data: Any, children: tuple[Tensor, ...], op: str) -> Tensor:
        return Tensor(data, any(child.requires_grad for child in children), children, op)

    # -- arithmetic --------------------------------------------------------
    def __add__(self, other: Any) -> Tensor:
        other = as_tensor(other)
        out = self._result(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + unbroadcast(out.grad, self.data.shape)
            if other.requires_grad:
                other.grad = other.grad + unbroadcast(out.grad, other.data.shape)

        out._backward = _backward
        return out

    def __radd__(self, other: Any) -> Tensor:
        return self + other

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other: Any) -> Tensor:
        return self + (-as_tensor(other))

    def __rsub__(self, other: Any) -> Tensor:
        return as_tensor(other) + (-self)

    def __mul__(self, other: Any) -> Tensor:
        other = as_tensor(other)
        out = self._result(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + unbroadcast(out.grad * other.data, self.data.shape)
            if other.requires_grad:
                other.grad = other.grad + unbroadcast(out.grad * self.data, other.data.shape)

        out._backward = _backward
        return out

    def __rmul__(self, other: Any) -> Tensor:
        return self * other

    def __truediv__(self, other: Any) -> Tensor:
        return self * as_tensor(other) ** -1.0

    def __rtruediv__(self, other: Any) -> Tensor:
        return as_tensor(other) * self**-1.0

    def __matmul__(self, other: Any) -> Tensor:
        other = as_tensor(other)
        if self.ndim != 2 or other.ndim != 2:
            raise ValueError("matmul here takes two 2-D tensors")
        out = self._result(self.data @ other.data, (self, other), "@")

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + out.grad @ other.data.T
            if other.requires_grad:
                other.grad = other.grad + self.data.T @ out.grad

        out._backward = _backward
        return out

    def __pow__(self, exponent: float) -> Tensor:
        out = self._result(self.data**exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            if self.requires_grad:
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    local = exponent * self.data ** (exponent - 1.0)
                    contrib = np.where(out.grad == 0.0, 0.0, out.grad * local)
                self.grad = self.grad + contrib

        out._backward = _backward
        return out

    # -- nonlinearities and reductions -------------------------------------
    def exp(self) -> Tensor:
        out = self._result(np.exp(self.data), (self,), "exp")

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + out.grad * out.data

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        out = self._result(np.log(self.data), (self,), "log")

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + out.grad / self.data

        out._backward = _backward
        return out

    def tanh(self) -> Tensor:
        values = np.tanh(self.data)
        out = self._result(values, (self,), "tanh")

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + out.grad * (1.0 - values**2)

        out._backward = _backward
        return out

    def relu(self) -> Tensor:
        mask = (self.data > 0).astype(float)
        out = self._result(self.data * mask, (self,), "relu")

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + out.grad * mask

        out._backward = _backward
        return out

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        out = self._result(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward() -> None:
            if not self.requires_grad:
                return
            grad = out.grad
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else axis
                grad = np.expand_dims(grad, axes)
            self.grad = self.grad + np.broadcast_to(grad, self.data.shape)

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        if axis is None:
            count = self.data.size
        elif isinstance(axis, int):
            count = self.data.shape[axis]
        else:
            count = int(np.prod([self.data.shape[a] for a in axis]))
        return self.sum(axis=axis, keepdims=keepdims) / float(count)

    def max(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        """A maximum that carries no gradient: the usual log-sum-exp shift."""
        return Tensor(self.data.max(axis=axis, keepdims=keepdims))
