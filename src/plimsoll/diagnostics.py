"""Turn a training run into a verdict, and check gradients against finite differences.

The idea is the load line painted on a ship's hull: a mark you can read at a
glance that says how much the structure is carrying, and when it is too much.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .tensor import Tensor

VERDICTS = ("safe", "caution", "overload")


@dataclass
class Check:
    """One thing that was measured, and whether it stayed inside its mark."""

    name: str
    ok: bool
    detail: str
    value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "detail": self.detail,
            "value": self.value,
        }


@dataclass
class HealthReport:
    """The verdict plus every measurement behind it."""

    verdict: str
    checks: list[Check] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    gradient_norms: dict[str, list[float]] = field(default_factory=dict)
    zero_grad_fraction: dict[str, list[float]] = field(default_factory=dict)
    converged: bool = False

    @property
    def flags(self) -> list[Check]:
        return [check for check in self.checks if not check.ok]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "converged": self.converged,
            "loss": {
                "first": self.losses[0] if self.losses else None,
                "last": self.losses[-1] if self.losses else None,
                "steps": len(self.losses),
            },
            "gradient_norms": {
                name: {
                    **_series_summary(values),
                    "zero_fraction": self.zero_grad_fraction.get(name, [0.0])[-1],
                }
                for name, values in self.gradient_norms.items()
            },
            "checks": [check.to_dict() for check in self.checks],
        }

    def text(self) -> str:
        lines = [f"plimsoll: numerical health - {self.verdict.upper()}"]
        if self.losses:
            first, last = self.losses[0], self.losses[-1]
            lines.append(f"  loss      {first:.3e} -> {last:.3e} over {len(self.losses)} steps")
        for name, values in sorted(self.gradient_norms.items()):
            summary = _series_summary(values)
            dead = self.zero_grad_fraction.get(name, [0.0])[-1]
            lines.append(
                f"  grad      {name}: last {summary['last']:.2e}, max {summary['max']:.2e}, "
                f"zero {dead:.0%}"
            )
        for check in self.checks:
            mark = "ok  " if check.ok else "FLAG"
            lines.append(f"  {mark}      {check.name}: {check.detail}")
        return "\n".join(lines)


def _series_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"first": 0.0, "last": 0.0, "max": 0.0, "mean_last_tenth": 0.0}
    tail = values[-max(1, len(values) // 10) :]
    return {
        "first": values[0],
        "last": values[-1],
        "max": max(values),
        "mean_last_tenth": float(np.mean(tail)),
    }


def diagnose(
    run: Any,
    *,
    vanishing: float = 1e-7,
    exploding: float = 1e3,
    dead_fraction: float = 0.9,
    plateau_tolerance: float = 1e-3,
) -> HealthReport:
    """Read a :class:`plimsoll.train.TrainingRun` and say how it went."""
    losses = [float(value) for value in run.losses]
    checks: list[Check] = []

    finite = all(np.isfinite(value) for value in losses)
    first_bad = next((index for index, value in enumerate(losses) if not np.isfinite(value)), None)
    checks.append(
        Check(
            "finite",
            finite,
            "loss stayed finite"
            if finite
            else f"loss became {losses[first_bad]} at step {first_bad}",
            None if first_bad is None else float(first_bad),
        )
    )

    converged = bool(finite and losses and losses[-1] <= max(1e-8, 1e-3 * abs(losses[0])))
    if finite and losses:
        best = min(losses)
        last = losses[-1]
        diverging = last > 10.0 * best + 1e-12 and last > losses[0]
        checks.append(
            Check(
                "not_diverging",
                not diverging,
                f"last {last:.3e} against best {best:.3e}",
                last / best if best else None,
            )
        )
        falling = last < losses[0]
        checks.append(
            Check(
                "converging",
                falling,
                f"{losses[0]:.3e} -> {last:.3e}",
                last - losses[0],
            )
        )
        window = max(1, len(losses) // 5)
        before = float(np.mean(losses[-2 * window : -window] or losses[:window]))
        after = float(np.mean(losses[-window:]))
        improvement = (before - after) / before if before else 0.0
        if converged:
            plateau_ok, plateau_detail = (
                True,
                "flat because the loss has already converged",
            )
        else:
            plateau_ok = improvement > plateau_tolerance
            plateau_detail = f"{improvement:.2%} improvement over the last {window} steps"
        checks.append(Check("no_plateau", plateau_ok, plateau_detail, improvement))

    norms = {
        name: [float(value) for value in values] for name, values in run.gradient_norms.items()
    }
    for name, values in sorted(norms.items()):
        tail = float(np.mean(values[-max(1, len(values) // 10) :])) if values else 0.0
        if converged:
            vanishing_ok, vanishing_detail = (
                True,
                f"mean gradient {tail:.2e}, small because the loss has converged",
            )
        else:
            vanishing_ok = tail >= vanishing
            vanishing_detail = f"mean gradient {tail:.2e} against a floor of {vanishing:.0e}"
        checks.append(Check(f"vanishing:{name}", vanishing_ok, vanishing_detail, tail))
        peak = max(values) if values else 0.0
        checks.append(
            Check(
                f"exploding:{name}",
                peak <= exploding,
                f"peak gradient {peak:.2e} against a ceiling of {exploding:.0e}",
                peak,
            )
        )

    dead = getattr(run, "zero_grad_fraction", {}) or {}
    for name, values in sorted(dead.items()):
        fraction = float(values[-1]) if values else 0.0
        if converged:
            dead_ok, dead_detail = (
                True,
                f"{fraction:.0%} of the gradient is zero, expected at convergence",
            )
        else:
            dead_ok = fraction <= dead_fraction
            dead_detail = f"{fraction:.0%} of the gradient is exactly zero"
        checks.append(Check(f"dead:{name}", dead_ok, dead_detail, fraction))

    failing = {check.name.split(":")[0] for check in checks if not check.ok}
    if failing & {"finite", "not_diverging", "exploding"}:
        verdict = "overload"
    elif failing:
        verdict = "caution"
    else:
        verdict = "safe"
    return HealthReport(
        verdict=verdict,
        checks=checks,
        losses=losses,
        gradient_norms=norms,
        zero_grad_fraction={name: [float(v) for v in values] for name, values in dead.items()},
        converged=converged,
    )


@dataclass
class ParamCheck:
    name: str
    max_abs_error: float
    max_rel_error: float
    samples: int
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_abs_error": self.max_abs_error,
            "max_rel_error": self.max_rel_error,
            "samples": self.samples,
            "ok": self.ok,
        }


@dataclass
class GradientCheck:
    params: list[ParamCheck] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(param.ok for param in self.params)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "params": [param.to_dict() for param in self.params]}

    def text(self) -> str:
        lines = [f"plimsoll: gradient check - {'ok' if self.ok else 'FAILED'}"]
        for param in self.params:
            mark = "ok  " if param.ok else "FAIL"
            lines.append(
                f"  {mark}  {param.name}: abs {param.max_abs_error:.2e}, "
                f"rel {param.max_rel_error:.2e} over {param.samples} samples"
            )
        return "\n".join(lines)


def check_gradients(
    fn: Callable[[], Tensor],
    params: dict[str, Tensor],
    *,
    eps: float = 1e-6,
    atol: float = 1e-6,
    rtol: float = 1e-4,
    max_elements: int = 8,
    seed: int = 0,
) -> GradientCheck:
    """Compare analytic gradients from ``fn`` with central finite differences."""
    for tensor in params.values():
        tensor.zero_grad()
    value = fn()
    if value.data.size != 1:
        raise ValueError("gradient checks need fn to return a single scalar")
    value.backward()
    analytic = {name: tensor.grad.copy() for name, tensor in params.items()}

    rng = np.random.default_rng(seed)
    results: list[ParamCheck] = []
    for name, tensor in params.items():
        flat = tensor.data.reshape(-1)
        count = min(max_elements, flat.size)
        indices = rng.choice(flat.size, size=count, replace=False)
        worst_abs = 0.0
        worst_rel = 0.0
        passed = True
        for index in indices:
            original = flat[index]
            flat[index] = original + eps
            plus = fn().item()
            flat[index] = original - eps
            minus = fn().item()
            flat[index] = original
            numeric = (plus - minus) / (2.0 * eps)
            reference = float(analytic[name].reshape(-1)[index])
            error = abs(numeric - reference)
            scale = max(abs(numeric) + abs(reference), 1e-12)
            worst_abs = max(worst_abs, error)
            worst_rel = max(worst_rel, error / scale)
            passed = passed and error <= atol + rtol * abs(reference)
            for leaf in params.values():
                leaf.zero_grad()
        results.append(ParamCheck(name, worst_abs, worst_rel, count, passed))
    return GradientCheck(params=results)
