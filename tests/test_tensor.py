import numpy as np
import pytest

from plimsoll.tensor import Tensor, unbroadcast


def numeric_gradient(fn, array: np.ndarray, index: int, eps: float = 1e-6) -> float:
    flat = array.reshape(-1)
    original = flat[index]
    flat[index] = original + eps
    plus = fn()
    flat[index] = original - eps
    minus = fn()
    flat[index] = original
    return (plus - minus) / (2 * eps)


def assert_gradients_match(build, shape, rng, samples=4):
    """Compare analytic gradients with central differences for a few entries."""
    parameter = Tensor(rng.normal(size=shape), requires_grad=True)
    out = build(parameter)
    out.backward()
    analytic = parameter.grad.copy()
    for index in range(min(samples, parameter.data.size)):
        numeric = numeric_gradient(lambda: build(parameter).item(), parameter.data, index)
        assert abs(numeric - analytic.reshape(-1)[index]) < 1e-6 + 1e-4 * abs(numeric)


@pytest.fixture
def rng():
    return np.random.default_rng(7)


def test_unbroadcast_restores_shape():
    grad = np.ones((4, 3))
    assert unbroadcast(grad, (3,)).shape == (3,)
    assert unbroadcast(grad, (1, 3)).shape == (1, 3)
    assert unbroadcast(np.ones((2, 4, 3)), (4, 3)).shape == (4, 3)


def test_add_and_multiply_gradients(rng):
    assert_gradients_match(lambda p: ((p * 3.0) + 2.0).sum(), (3, 2), rng)
    assert_gradients_match(lambda p: (p * p).sum(), (3, 2), rng)


def test_matmul_gradient(rng):
    weights = rng.normal(size=(4, 2))

    def build(parameter):
        return (parameter @ Tensor(weights)).sum()

    assert_gradients_match(build, (3, 4), rng)


def test_elementwise_ops_gradients(rng):
    assert_gradients_match(lambda p: p.exp().sum(), (2, 2), rng)
    assert_gradients_match(lambda p: (p * p + 1.0).log().sum(), (2, 2), rng)
    assert_gradients_match(lambda p: p.tanh().sum(), (2, 2), rng)
    assert_gradients_match(lambda p: p.relu().sum(), (2, 2), rng)
    assert_gradients_match(lambda p: (p**3).sum(), (2, 2), rng)


def test_reduction_gradients(rng):
    assert_gradients_match(lambda p: p.mean(), (3, 3), rng)
    assert_gradients_match(lambda p: p.sum(axis=0).sum(), (3, 3), rng)
    assert_gradients_match(lambda p: p.mean(axis=1, keepdims=True).sum(), (3, 3), rng)


def test_gradient_accumulates_when_a_tensor_is_used_twice(rng):
    parameter = Tensor([2.0], requires_grad=True)
    out = parameter * parameter
    out.backward()
    assert parameter.grad[0] == pytest.approx(4.0)


def test_only_requires_grad_tensors_get_gradients():
    tracked = Tensor([1.0, 2.0], requires_grad=True)
    plain = Tensor([3.0, 4.0])
    (tracked * plain).sum().backward()
    assert tracked.grad.tolist() == [3.0, 4.0]
    assert plain.grad.tolist() == [0.0, 0.0]


def test_zero_grad_clears_previous_gradients():
    parameter = Tensor([1.0], requires_grad=True)
    (parameter * 2.0).sum().backward()
    assert parameter.grad[0] == 2.0
    parameter.zero_grad()
    assert parameter.grad[0] == 0.0


def test_item_requires_a_single_element():
    with pytest.raises(ValueError):
        Tensor([1.0, 2.0]).item()
    assert Tensor([[5.0]]).item() == 5.0


def test_matmul_rejects_one_dimensional_input():
    with pytest.raises(ValueError):
        Tensor([1.0, 2.0]) @ Tensor([1.0, 2.0])
