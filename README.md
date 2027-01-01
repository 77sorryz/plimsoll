# plimsoll

A load line for training loops. `plimsoll` watches the numbers a training run
produces — the loss curve, the gradient norm of every layer, the share of a
gradient that is exactly zero — and tells you which of the usual failures you are
heading into, before you spend another hour of compute on it.

```console
$ plimsoll check --dataset xor --steps 400 --lr 0.3
plimsoll: numerical health - SAFE
  loss      2.806e-01 -> 2.827e-06 over 400 steps
  grad      layer0.bias: last 2.15e-03, max 5.23e-01, zero 25%
  grad      layer0.weight: last 2.13e-03, max 5.18e-01, zero 50%
  ok        finite: loss stayed finite
  ok        not_diverging: last 2.827e-06 against best 2.827e-06
  ok        converging: 2.806e-01 -> 2.827e-06
  ...
```

The name is the mark painted on a ship's hull: one line you can read at a glance
that says how much load the structure is carrying, and when it is too much.

## What it catches

| check | what it means |
| --- | --- |
| `finite` | the loss became `nan` or `inf`, and at which step |
| `not_diverging` | the loss is climbing and far above its best value |
| `converging` | the loss is not falling at all |
| `no_plateau` | the loss stopped moving well before the end |
| `vanishing:<param>` | a layer's gradient has collapsed to nothing |
| `exploding:<param>` | a layer's gradient has blown past its ceiling |
| `dead:<param>` | nearly the whole gradient for a layer is exactly zero |

Three verdicts: `safe`, `caution` (learning problems: stuck, vanishing, dead) and
`overload` (numerical failure: non-finite, diverging, exploding). A run that has
already converged is not flagged for its small gradients; that is what
convergence looks like.

## Install

```console
pip install -e ".[dev]"
```

Python 3.10+, numpy. No framework, no GPU.

## Use it on your own loop

`plimsoll` ships a small autodiff (`Tensor`) and a training loop that records what
a diagnosis needs, so the whole thing works without PyTorch. Bring your own model
if you want — a diagnosis needs a `TrainingRun` with `losses`, `gradient_norms`
and `zero_grad_fraction`:

```python
import numpy as np
from plimsoll import mlp, mse, train, diagnose

features, targets = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]), np.array(
    [[0.0], [1.0], [1.0], [0.0]]
)
model = mlp(2, [8, 8], 1, np.random.default_rng(0))
run = train(model, mse, features, targets, steps=400, learning_rate=0.3)

report = diagnose(run)
print(report.verdict)            # safe
print(report.text())             # the table above
print(report.to_dict()["loss"])  # {'first': 0.28, 'last': 2.8e-06, 'steps': 400}
```

Thresholds are arguments, not constants:

```python
diagnose(run, vanishing=1e-5, exploding=1e2, dead_fraction=0.8, plateau_tolerance=1e-4)
```

## Check your gradients

Finite differences against the analytic gradient, on a sample of each parameter:

```python
from plimsoll import check_gradients

result = check_gradients(lambda: mse(model(inputs), expected), model.parameters())
print(result.ok, result.text())
```

```console
$ plimsoll gradcheck
plimsoll: gradient check - ok
  ok    layer0.weight: abs 2.58e-10, rel 1.27e-09 over 8 samples
  ok    layer0.bias: abs 5.00e-08, rel 3.56e-08 over 4 samples
```

A wrong `backward` shows up as a large absolute error on the parameter that owns
it, which is usually enough to find the op.

## CLI

```console
plimsoll check     --dataset xor --steps 400 --lr 0.3          # text report
plimsoll check     --dataset blobs --json                      # machine-readable
plimsoll check     --lr 20 --strict                            # exit 1 when not safe
plimsoll gradcheck --dataset regression --hidden 4
```

`--strict` makes the command fail unless the verdict is `safe`, so a training
smoke test in CI fails on a divergence instead of printing a warning nobody reads.

## What it does not do

- It does not train your model for you, and it is not a framework: the autodiff
  here exists so the diagnostics have something real to measure.
- It does not profile speed or memory. Those are different load lines.
- It reads the last tenth of the run for the gradient checks. A failure that
  happened early and recovered is visible in the loss checks, not the gradient
  ones.

## Layout

```
src/plimsoll/tensor.py        reverse-mode autodiff over numpy
src/plimsoll/nn.py            dense layers, seeded init
src/plimsoll/train.py         training loop that records losses and gradient norms
src/plimsoll/diagnostics.py   checks, verdict, finite-difference gradient check
src/plimsoll/datasets.py      xor, blobs, regression
src/plimsoll/cli.py           check and gradcheck
tests/                        gradient maths, training, verdicts, CLI
examples/                     a diagnosed run, printed
```

## Licence

MIT. See [LICENSE](LICENSE).
