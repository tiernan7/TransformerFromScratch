import numpy as np
import pytest

from src.configs import TransformerConfig
from src.models.transformer import Transformer
from src.graph import Operand, Operation
from src import graph
from src.operations import (
    ReLU,
    layer_norm,
)

@pytest.fixture(params=[1, 2], ids=["one_layer", "two_layers"])
def model(request: pytest.FixtureRequest):
    return Transformer(
        TransformerConfig(
            n_layers=request.param,
            lookup={"A": 0, "C": 1, "G": 2, "U": 3},
            rng_seed=42,
        )
    )


def test_forward_single_sequence(model: Transformer):
    seq = "ACGUACGUACGU"
    output = model.forward(seq)

    assert output.shape == (1, len(seq), model.d_model)
    assert np.all(np.isfinite(output))
    np.testing.assert_allclose(output.mean(axis=-1), 0.0, rtol=0, atol=1e-12)
    # Layer norm's epsilon makes the initial standard deviation slightly below 1.
    np.testing.assert_allclose(output.std(axis=-1), 1.0, rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    "sequences",
    [
        ["ACGUACGUACGU"],
        ["ACGUACGUACGU", "UGCAUGCAUGCA"],
        ["ACGUACGUACGU", "UGCAUGCAUGCA", "AAAAUUUUGGGG"],
    ],
    ids=["batch_of_one", "batch_of_two", "batch_of_three"],
)

def test_batching_independence(model: Transformer, sequences: list[str]):
    batched_output = model.forward(sequences)
    individual_outputs = np.stack(
        [model.forward_single(seq) for seq in sequences], axis=0
    )

    assert batched_output.shape == (
        len(sequences), len(sequences[0]), model.d_model
    )
    assert np.all(np.isfinite(batched_output))
    np.testing.assert_allclose(
        batched_output, individual_outputs, rtol=1e-10, atol=1e-12, equal_nan=False
    )


def test_attention_dimensions():
    config = TransformerConfig(
        d_model=64,
        n_heads=8,
        lookup={"A": 0, "C": 1, "G": 2, "U": 3},
        rng_seed=42,
    )

    model = Transformer(config)

    assert model.W_Q.shape == (1, 8, 64, 8)

def test_initialization_reproducibility():
    model_a = Transformer(TransformerConfig())
    model_b = Transformer(TransformerConfig())



    np.testing.assert_array_equal(
        model_a.W_Q,
        model_b.W_Q,
    )


def test_operand_construction():
    A = Operand(np.array([[1, 2], [3, 4]]))
    B = Operand(np.array([[1, 2], [3, 4]]))

    assert isinstance(A, Operand)
    assert isinstance(B, Operand)
    assert not(A is B)
    return A, B

def test_unimplemented_operations():
    A, B = test_operand_construction()

    with pytest.raises(NotImplementedError):
       C = Operation(A, B)


def test_relu_operation():
    A = Operand(np.array([[1, -2], [-3, 4]]))
    B = Operand(np.array([[1, -3], [-2, 4]]))
    C1 = ReLU(A)
    C2 = ReLU(B)

    assert isinstance(C1, graph.Operand)
    assert isinstance(C2, graph.Operand)
    assert np.array_equal(C1.value, np.array([[1, 0], [0, 4]]))
    assert np.array_equal(C1.value, C2.value)
    assert np.array_equal(C1, C2)
    assert C1 is not C2
    assert (C1.creator is not None) and (C2.creator is not None)
    assert C1.creator is not C2.creator

    return C1, C2



def test_layer_norm_operation():
    A = Operand(np.array([
        [1.0, 2.0, 6.0],
        [12.0, 8.0, 4.0],
        [5.0, 5.0, 5.0],
    ]))
    gamma = Operand(np.array([2.0, 0.5, -1.5]))
    beta = Operand(np.array([1.0, -2.0, 0.25]))
    eps = 1e-5

    output = layer_norm(A, gamma, beta, eps)

    assert isinstance(output, graph.Operand)
    assert output.value.shape == A.value.shape
    assert np.all(np.isfinite(output.value))

    # Row means are 3, 8, and 5; population variances are 14/3, 32/3, and 0.
    centered = np.array([[-2.0, -1.0, 3.0], [4.0, 0.0, -4.0], [0.0, 0.0, 0.0]])
    variance = np.array([[14.0 / 3.0], [32.0 / 3.0], [0.0]])
    expected = gamma.value * centered / np.sqrt(variance + eps) + beta.value
    np.testing.assert_allclose(
        output.value, expected, rtol=1e-12, atol=1e-12
    )
    # A constant row normalizes to zero, so its output is exactly beta.
    np.testing.assert_array_equal(output.value[2], beta.value)

    assert isinstance(output.creator, graph.LayerNorm)
    assert len(output.creator.inputs) == 3
    assert output.creator.inputs[0] is A
    assert output.creator.inputs[1] is gamma
    assert output.creator.inputs[2] is beta
