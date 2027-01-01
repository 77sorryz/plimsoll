# Contributing

Thanks for looking. Small, focused changes are easiest to review.

## Setup

```console
git clone https://github.com/Tuhin-SnapD/plimsoll.git
cd plimsoll
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
```

## Before you open a pull request

```console
ruff check .
pytest
```

Both run in CI on Python 3.10 through 3.13. A new operation in `tensor.py` needs a
gradient test that compares it against finite differences; a new check in
`diagnostics.py` needs a run that triggers it and one that does not.

## What belongs here

- new operations with correct gradients and tests;
- checks that catch a real failure mode, with the threshold argued in the pull
  request;
- clearer reports: the text output is meant to be read at a glance.

Out of scope: a training framework, GPU kernels, and anything that needs a
dataset download to run the tests.
