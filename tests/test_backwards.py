import numpy as np
import pytest

from src.configs import TransformerConfig
from src.models.transformer import Transformer
from tests.gradient_utils import finite_difference, f_dummy, f_coupled
from src.utils import layer_norm
from src.operations import ReLU, layer_norm
from src.graph import Operand, Operation
from src import graph

@pytest.fixture
def model():
    return Transformer(
        TransformerConfig(
            n_layers=1,
            d_model=8,
            n_heads=2,
            d_ff=16,
            rng_seed=42,
        )
    )

def test_backwards_temp():
    model= Transformer(
        TransformerConfig(
            n_layers=1,
            lookup={"A": 0, "C": 1, "G": 2, "U": 3},
            rng_seed=42,
        )
    )
    seq =["ACGUACGUACGU"]
    y_pred = model.forward(seq)

    rng = model.rng
    G = np.ones((len(seq), len(seq[0]), model.d_model))
    Z_n = rng.normal(0, 1, model.H[-1].shape) # temporary variable for testing

    model.backward(G, Z_n)

    return -1

@pytest.mark.parametrize(
    "f, x, expected_J",
    [
        (
            f_dummy,
            np.array([1.0, 2.0, 3.0]),
            np.diag([2.0, 4.0, 6.0]),
        ),
        (
            f_dummy,
            np.array(2.0),
            np.array(4.0),
        ),
        (
            f_coupled,
            np.array([2, 3]),
            np.array([[4, 1], [3, 2]]),
        ),
    ],
    ids=["vector", "scalar", "matrix"],
)
def test_finite_difference(f, x, expected_J):
    J = finite_difference(f, x)

    assert J.shape == expected_J.shape

    np.testing.assert_allclose(
        J, expected_J, rtol=1e-5, atol=1e-8
    )


@pytest.mark.parametrize("parameter", ["Z", "gamma", "beta"])
def test_layer_norm_backward(model, parameter):
    rng = np.random.default_rng(42)

    shape = (2, 3, model.d_model)

    Z = rng.normal(size=shape)
    G = rng.normal(size=shape)

    gamma = rng.normal(size=model.d_model)
    beta = rng.normal(size=model.d_model)

    model.gamma_2[-1] = gamma
    model.beta_2[-1] = beta

    G_Z, G_gamma, G_beta = model.backward(G, Z)

    analytical = {
        "Z": G_Z,
        "gamma": G_gamma,
        "beta": G_beta,
    }

    def loss(Z, gamma, beta, eps = model.eps):
        H = layer_norm(Z, gamma, beta, eps)
        return np.sum(G * H)
    
    numerical_cases = {
        "Z": (lambda Z_: loss(Z_, gamma, beta), Z),
        "gamma": (lambda gamma_: loss(Z, gamma_, beta), gamma),
        "beta": (lambda beta_: loss(Z, gamma, beta_), beta),
    }

    f, x = numerical_cases[parameter]
    numerical = finite_difference(f, x)

    np.testing.assert_allclose(
    analytical[parameter], numerical, rtol=1e-5, atol=1e-8
    )

@pytest.mark.parametrize(
    "with_existing_gradients", [False, True], ids=["uninitialized", "existing"]
)
def test_zero_grad(with_existing_gradients):
    A = Operand(np.array([[1.0, -2.0], [-3.0, 4.0]]))
    gamma = Operand(np.array([1.0, 0.5]))
    beta = Operand(np.array([0.0, 1.0]))
    I = ReLU(A)
    C = layer_norm(I, gamma, beta, eps=1e-5)

    for node in (A, I, C):
        assert node.grad is None

    for node in (I, C):
        assert isinstance(node.creator, graph.LayerNorm if node is C else graph.ReLU)

    if with_existing_gradients:
        for node in (A, I, C):
            node.grad = np.full_like(node.value, 3.0)

    C.zero_grad()

    for node in (A, I, C):
        np.testing.assert_array_equal(node.grad, np.zeros_like(node.value), strict=True)


