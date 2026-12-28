import numpy as np
from dataclasses import dataclass, field

# configs for tranformer
@dataclass
class TransformerConfig:
    n_layers: int = 1
    vocab_size: int = 4
    max_seq_len: int = 100
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 256

    lookup: dict[str, int] | None = None
    d_k: int | None = None
    d_v: int | None = None

    rng_seed: int = 42
    eps: float = 1e-5

    def __post_init__(self):
        if self.d_k is None:
            self.d_k = self.d_model // self.n_heads

        if self.d_v is None:
            self.d_v = self.d_model // self.n_heads
        

# configs for MLP
@dataclass
class MLPConfig:
    input_size: int = 128
    hidden_sizes: list = field(default_factory=lambda: [256, 128])
    output_size: int = 2

    

    rng_seed: int = 42
    rng: np.random.Generator = np.random.default_rng(rng_seed)

    