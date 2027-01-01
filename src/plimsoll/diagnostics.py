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


def _json_safe(value: float | None) -> float | None:
    """Convert non-finite floats to ``None`` so reports serialize as valid JSON."""
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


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
            "value": _json_safe(self.value),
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
                "first": _json_safe(self.losses[0]) if self.losses else None,
                "last": _json_safe(self.losses[-1]) if self.losses else None,
                "steps": len(self.losses),
            },
            "gradient_norms": {
                name: {
                    **_series_summary(values, json_safe=True),
                    "zero_fraction": _json_safe(
                        self.zero_grad_fraction[name][-1]
                        if self.zero_grad_fraction.get(name)
                        else 0.0
                    ),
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
            dead_series = self.zero_grad_fraction.get(name)
            dead = dead_series[-1] if dead_series else 0.0
            lines.append(
                f"  grad      {name}: last {summary['last']:.2e}, max {summary['max']:.2e}, "
                f"zero {dead:.0%}"
            )
        for check in self.checks:
            mark = "ok  " if check.ok else "FLAG"
            lines.append(f"  {mark}      {check.name}: {check.detail}")
        return "\n".join(lines)


def _series_summary(values: list[float], *, json_safe: bool = False) -> dict[str, float | None]:
    if not values:
        return {"first": 0.0, "last": 0.0, "max": 0.0, "mean_last_tenth": 0.0}
    tail = values[-max(1, len(values) // 10) :]
    finite_values = [value for value in values if np.isfinite(value)]
    peak = max(finite_values) if finite_values else float("nan")
    mean_tail = float(np.mean(tail))
    raw: dict[str, float | None] = {
        "first": values[0],
        "last": values[-1],
        "max": peak if all(np.isfinite(value) for value in values) else float("nan"),
        "mean_last_tenth": mean_tail,
    }
    if json_safe:
        return {key: _json_safe(val) for key, val in raw.items()}
    return raw


def diagnose(
    run: Any,
    *,
    vanishing: float = 1e-7,
    exploding: float = 1e3,
    dead_fraction: float = 0.9,
    plateau_tolerance: float = 1e-3,
) -> HealthReport:
    """Read a :class:`plimsoll.train.TrainingRun` and say how it went."""
    if not np.isfinite(vanishing) or vanishing < 0:
        raise ValueError("vanishing must be finite and non-negative")
    if not np.isfinite(exploding) or exploding <= 0:
        raise ValueError("exploding must be finite and positive")
    if vanishing > exploding:
        raise ValueError("vanishing threshold must not exceed exploding threshold")
    if not np.isfinite(dead_fraction) or not (0.0 <= dead_fraction <= 1.0):
        raise ValueError("dead_fraction must be between 0 and 1")
    if not np.isfinite(plateau_tolerance) or plateau_tolerance < 0:
        raise ValueError("plateau_tolerance must be finite and non-negative")

    losses = [float(value) for value in run.losses]
    checks: list[Check] = []

    if not losses:
        checks.append(Check("non_empty", False, "no training steps were recorded", 0.0))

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
                _json_safe(last / best) if best else None,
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
        improvement = (before - after) / abs(before) if before else 0.0
        if converged:
            plateau_ok, plateau_detail = (
                True,
                "flat because the loss has already converged",
            )
        else:
            plateau_ok = improvement > plateau_tolerance
            pct = (
                f"{improvement:.2%}"
                if abs(improvement) < 100.0
                else f"{improvement * 100.0:.2e}%"
            )
            plateau_detail = f"{pct} improvement over the last {window} steps"
        checks.append(Check("no_plateau", plateau_ok, plateau_detail, improvement))

    norms = {
        name: [float(value) for value in values] for name, values in run.gradient_norms.items()
    }
    for name, values in sorted(norms.items()):
        non_finite_step = next(
            (index for index, value in enumerate(values) if not np.isfinite(value)), None
        )
        finite_values = [value for value in values if np.isfinite(value)]
        tail_slice = values[-max(1, len(values) // 10) :] if values else []
        tail_finite = [value for value in tail_slice if np.isfinite(value)]
        tail = float(np.mean(tail_finite)) if tail_finite else float("nan")
        if non_finite_step is not None and not tail_finite:
            vanishing_ok = True
            vanishing_detail = f"gradient became non-finite at step {non_finite_step}"
            vanishing_value: float | None = None
        elif converged:
            vanishing_ok = True
            vanishing_detail = f"mean gradient {tail:.2e}, small because the loss has converged"
            vanishing_value = tail if values else 0.0
        else:
            measured_tail = tail if values else 0.0
            vanishing_ok = measured_tail >= vanishing
            vanishing_detail = (
                f"mean gradient {measured_tail:.2e} against a floor of {vanishing:.0e}"
            )
            vanishing_value = measured_tail
        checks.append(Check(f"vanishing:{name}", vanishing_ok, vanishing_detail, vanishing_value))

        if non_finite_step is not None:
            checks.append(
                Check(
                    f"exploding:{name}",
                    False,
                    f"gradient became {values[non_finite_step]} at step {non_finite_step}",
                    None,
                )
            )
        else:
            peak = max(finite_values) if finite_values else 0.0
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
        if not np.isfinite(fraction):
            dead_ok = False
            dead_detail = "zero-gradient fraction is non-finite"
            dead_value: float | None = None
        elif converged:
            dead_ok = True
            dead_detail = f"{fraction:.0%} of the gradient is zero, expected at convergence"
            dead_value = fraction
        else:
            dead_ok = fraction <= dead_fraction
            dead_detail = f"{fraction:.0%} of the gradient is exactly zero"
            dead_value = fraction
        checks.append(Check(f"dead:{name}", dead_ok, dead_detail, dead_value))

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
            "max_abs_error": _json_safe(self.max_abs_error),
            "max_rel_error": _json_safe(self.max_rel_error),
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
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and non-negative")
    if not np.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and non-negative")
    if max_elements <= 0:
        raise ValueError("max_elements must be positive")

    for tensor in params.values():
        tensor.zero_grad()
    value = fn()
    if value.data.size != 1:
        raise ValueError("gradient checks need fn to return a single scalar")
    value.backward()
    analytic = {name: tensor.grad.copy() for name, tensor in params.items()}

    rng = np.random.default_rng(seed)
    results: list[ParamCheck] = []
    try:
        for name, tensor in params.items():
            total = tensor.data.size
            count = min(max_elements, total)
            indices = rng.choice(total, size=count, replace=False) if count else []
            worst_abs = 0.0
            worst_rel = 0.0
            passed = True
            analytic_flat = analytic[name].reshape(-1)
            for index in indices:
                coords = np.unravel_index(int(index), tensor.data.shape)
                original = float(tensor.data[coords])
                try:
                    tensor.data[coords] = original + eps
                    plus = fn().item()
                    tensor.data[coords] = original - eps
                    minus = fn().item()
                finally:
                    tensor.data[coords] = original
                numeric = (plus - minus) / (2.0 * eps)
                reference = float(analytic_flat[int(index)])
                error = abs(numeric - reference)
                if not np.isfinite(error):
                    worst_abs = float("nan")
                    worst_rel = float("nan")
                    passed = False
                else:
                    scale = max(abs(numeric) + abs(reference), 1e-12)
                    if np.isfinite(worst_abs):
                        worst_abs = max(worst_abs, error)
                        worst_rel = max(worst_rel, error / scale)
                    passed = passed and error <= atol + rtol * abs(reference)
                for leaf in params.values():
                    leaf.zero_grad()
            results.append(ParamCheck(name, worst_abs, worst_rel, count, passed))
    finally:
        for leaf in params.values():
            leaf.zero_grad()
    return GradientCheck(params=results)
