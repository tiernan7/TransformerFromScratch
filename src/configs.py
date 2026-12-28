import numpy as np
from dataclasses import dataclass

# configs for tranformer
@dataclass
class TransformerConfig:
    n_layers: int = 1
    vocab_size: int = 4
    max_seq_len: int = 100
    d_model: int = 128
    n_heads: int = 4
    d_k: int = d_model // n_heads
    d_v: int = d_model // n_heads
    d_ff: int = 256
    lookup: dict = None

    rng_seed: int = 42
    rng: np.random.Generator = np.random.default_rng(rng_seed)


# configs for MLP
@dataclass
class MLPConfig:
    input_size: int = 128
    hidden_sizes: list = [256, 128]
    output_size: int = 2

    

    rng_seed: int = 42
    rng: np.random.Generator = np.random.default_rng(rng_seed)

    