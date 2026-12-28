import numpy as np
import pytest

from src.configs import TransformerConfig
from src.models.transformer import Transformer


@pytest.fixture(params=[1, 2], ids=["one_layer", "two_layers"])
def model(request):
    return Transformer(
        TransformerConfig(
            n_layers=request.param,
            lookup={"A": 0, "C": 1, "G": 2, "U": 3},
            rng_seed=42,
        )
    )


def test_forward_single_sequence(model):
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

def test_batched_forward_matches_forward_single(model, sequences):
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