import numpy as np

from plimsoll import TrainingRun, check_gradients, diagnose, mlp, mse, train, xor
from plimsoll.diagnostics import VERDICTS
from plimsoll.tensor import Tensor, as_tensor


def converged_run() -> TrainingRun:
    features, targets = xor()
    model = mlp(2, [8, 8], 1, np.random.default_rng(0))
    return train(model, mse, features, targets, steps=400, learning_rate=0.3)


def test_a_healthy_run_is_safe():
    report = diagnose(converged_run())
    assert report.verdict == "safe"
    assert report.converged
    assert report.flags == []


def test_report_serialises_and_renders():
    report = diagnose(converged_run())
    payload = report.to_dict()
    assert payload["verdict"] in VERDICTS
    assert payload["loss"]["steps"] == 400
    assert "zero_fraction" in payload["gradient_norms"]["layer0.weight"]
    text = report.text()
    assert "numerical health" in text and "SAFE" in text
    assert "grad" in text and "ok" in text


def test_a_nan_loss_is_an_overload():
    run = TrainingRun(
        losses=[1.0, 0.8, float("nan"), 0.5],
        gradient_norms={"layer0.weight": [0.1, 0.1, 0.1, 0.1]},
        zero_grad_fraction={"layer0.weight": [0.0, 0.0, 0.0, 0.0]},
    )
    report = diagnose(run)
    assert report.verdict == "overload"
    finite = next(check for check in report.checks if check.name == "finite")
    assert not finite.ok and finite.value == 2.0


def test_exploding_gradients_are_an_overload():
    run = TrainingRun(
        losses=[1.0, 0.9, 0.8, 0.7],
        gradient_norms={"layer0.weight": [0.1, 10.0, 1e4, 1e5]},
        zero_grad_fraction={"layer0.weight": [0.0, 0.0, 0.0, 0.0]},
    )
    report = diagnose(run)
    assert report.verdict == "overload"
    exploding = next(check for check in report.checks if check.name == "exploding:layer0.weight")
    assert not exploding.ok


def test_a_stuck_run_with_dead_gradients_is_a_caution():
    run = TrainingRun(
        losses=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        gradient_norms={"layer0.weight": [1e-9] * 6},
        zero_grad_fraction={"layer0.weight": [0.95] * 6},
    )
    report = diagnose(run)
    assert report.verdict == "caution"
    names = {check.name for check in report.flags}
    assert "converging" in names
    assert "vanishing:layer0.weight" in names
    assert "dead:layer0.weight" in names


def test_thresholds_can_be_tightened():
    run = TrainingRun(
        losses=[1.0, 0.5, 0.2, 0.1],
        gradient_norms={"layer0.weight": [1e-4, 1e-4, 1e-4, 1e-4]},
        zero_grad_fraction={"layer0.weight": [0.0] * 4},
    )
    assert diagnose(run).verdict == "safe"
    assert diagnose(run, vanishing=1e-3).verdict == "caution"


def test_gradient_check_passes_on_a_real_model():
    features, targets = xor()
    model = mlp(2, [4], 1, np.random.default_rng(0))
    inputs = as_tensor(features)
    expected = as_tensor(targets)
    result = check_gradients(lambda: mse(model(inputs), expected), model.parameters())
    assert result.ok
    assert {param.name for param in result.params} == set(model.parameters())
    assert "gradient check" in result.text()


def test_gradient_check_catches_a_broken_gradient():
    parameter = Tensor(np.array([[1.0, 2.0]]), requires_grad=True)

    def detached() -> Tensor:
        # builds a tensor from data, so the graph to the parameter is gone
        return Tensor((parameter.data**2).sum())

    result = check_gradients(detached, {"p": parameter})
    assert not result.ok
    assert result.params[0].max_abs_error > 1.0


def test_gradient_check_rejects_non_scalar_output():
    parameter = Tensor(np.array([[1.0, 2.0]]), requires_grad=True)
    try:
        check_gradients(lambda: parameter * 2.0, {"p": parameter})
    except ValueError as error:
        assert "scalar" in str(error)
    else:  # pragma: no cover - the call above must raise
        raise AssertionError("expected a ValueError")
