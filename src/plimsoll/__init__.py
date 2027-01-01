"""plimsoll - a load line for training loops.

    import numpy as np
    from plimsoll import mlp, mse, train, diagnose

    rng = np.random.default_rng(0)
    model = mlp(2, [8, 8], 1, rng)
    run = train(model, mse, features, targets, steps=300, learning_rate=0.5)
    print(diagnose(run).text())

The verdict comes from measurements you can act on: non-finite losses, a loss
that climbs, gradients that vanish or explode, and layers whose gradient is
entirely zero.
"""

from .datasets import DATASETS, blobs, load, regression, xor
from .diagnostics import (
    Check,
    GradientCheck,
    HealthReport,
    ParamCheck,
    check_gradients,
    diagnose,
)
from .nn import Dense, Sequential, mlp
from .tensor import Tensor, as_tensor
from .train import TrainingRun, mse, softmax_cross_entropy, train

__version__ = "1.0.0"

__all__ = [
    "DATASETS",
    "Check",
    "Dense",
    "GradientCheck",
    "HealthReport",
    "ParamCheck",
    "Sequential",
    "Tensor",
    "TrainingRun",
    "__version__",
    "as_tensor",
    "blobs",
    "check_gradients",
    "diagnose",
    "load",
    "mlp",
    "mse",
    "regression",
    "softmax_cross_entropy",
    "train",
    "xor",
]
