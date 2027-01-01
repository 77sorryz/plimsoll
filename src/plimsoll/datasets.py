"""Small, seeded problems to train on. No downloads, no fixtures."""

from __future__ import annotations

import numpy as np


def xor() -> tuple[np.ndarray, np.ndarray]:
    """The four points of XOR, the smallest problem a linear model cannot fit."""
    features = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    targets = np.array([[0.0], [1.0], [1.0], [0.0]])
    return features, targets


def blobs(
    rng: np.random.Generator,
    per_class: int = 60,
    classes: int = 3,
    spread: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian clusters on a circle, returned with one-hot targets."""
    if per_class <= 0:
        raise ValueError("per_class must be positive")
    if classes <= 0:
        raise ValueError("classes must be positive")
    if spread < 0:
        raise ValueError("spread must be non-negative")
    angles = np.linspace(0.0, 2.0 * np.pi, classes, endpoint=False)
    centres = np.stack([np.cos(angles), np.sin(angles)], axis=1) * 2.0
    features = np.concatenate(
        [rng.normal(centre, spread, size=(per_class, 2)) for centre in centres], axis=0
    )
    labels = np.repeat(np.arange(classes), per_class)
    one_hot = np.zeros((labels.size, classes))
    one_hot[np.arange(labels.size), labels] = 1.0
    return features, one_hot


def regression(
    rng: np.random.Generator, n: int = 80, noise: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """A noisy line: y = 2x - 1."""
    if n <= 0:
        raise ValueError("n must be positive")
    if noise < 0:
        raise ValueError("noise must be non-negative")
    features = rng.uniform(-2.0, 2.0, size=(n, 1))
    targets = 2.0 * features - 1.0 + rng.normal(0.0, noise, size=(n, 1))
    return features, targets


DATASETS = {"xor": xor, "blobs": blobs, "regression": regression}


def load(name: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    factory = DATASETS[name]
    return factory() if name == "xor" else factory(rng)  # type: ignore[call-arg]
