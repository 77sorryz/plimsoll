"""Train a small model and print its health report.

    python examples/diagnose_run.py            # healthy run
    python examples/diagnose_run.py 20         # same run with a learning rate that diverges
"""

from __future__ import annotations

import sys

import numpy as np

from plimsoll import diagnose, mlp, mse, train, xor


def main(learning_rate: float) -> int:
    features, targets = xor()
    model = mlp(2, [8, 8], 1, np.random.default_rng(0))
    run = train(model, mse, features, targets, steps=400, learning_rate=learning_rate)
    report = diagnose(run)
    print(report.text())
    return 0 if report.verdict != "overload" else 1


if __name__ == "__main__":
    raise SystemExit(main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.3))
