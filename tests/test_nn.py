import numpy as np
import pytest

from plimsoll.datasets import blobs, load, regression, xor
from plimsoll.nn import Dense, Sequential, mlp
from plimsoll.tensor import as_tensor
from plimsoll.train import mse, softmax_cross_entropy, train


def test_dense_shapes_and_parameters():
    rng = np.random.default_rng(0)
    layer = Dense(3, 5, rng, activation="relu", name="first")
    out = layer(as_tensor(np.ones((4, 3))))
    assert out.shape == (4, 5)
    assert set(layer.parameters()) == {"first.weight", "first.bias"}
    assert layer.parameters()["first.weight"].shape == (3, 5)


def test_unknown_activation_is_rejected():
    with pytest.raises(ValueError):
        Dense(2, 2, np.random.default_rng(0), activation="softmax")


def test_sequential_needs_a_layer():
    with pytest.raises(ValueError):
        Sequential([])


def test_mlp_parameter_count_and_output_shape():
    rng = np.random.default_rng(0)
    model = mlp(2, [8, 8], 1, rng)
    assert model.parameter_count() == (2 * 8 + 8) + (8 * 8 + 8) + (8 * 1 + 1)
    assert model(as_tensor(np.zeros((5, 2)))).shape == (5, 1)


def test_training_reduces_loss_on_xor():
    features, targets = xor()
    rng = np.random.default_rng(0)
    model = mlp(2, [8, 8], 1, rng)
    run = train(model, mse, features, targets, steps=400, learning_rate=0.3)
    assert run.final_loss < 0.1 * run.first_loss
    assert len(run.losses) == 400
    assert len(run.gradient_norms["layer0.weight"]) == 400


def test_cross_entropy_training_learns_blobs():
    rng = np.random.default_rng(1)
    features, targets = blobs(rng, per_class=40)
    model = mlp(2, [10], 3, np.random.default_rng(2))
    run = train(model, softmax_cross_entropy, features, targets, steps=200, learning_rate=0.2)
    assert run.final_loss < 0.5 * run.first_loss


def test_load_rejects_unknown_dataset():
    with pytest.raises(ValueError):
        load("mnist", np.random.default_rng(0))


def test_regression_data_is_a_line():
    features, targets = regression(np.random.default_rng(0), n=10, noise=0.0)
    assert features.shape == (10, 1)
    assert np.allclose(targets, 2.0 * features - 1.0)
