import numpy as np
from numpy import einsum

from src.utils import *
from src.configs import TransformerConfig


class Transformer:
    def __init__(self, config: TransformerConfig):
        self.config = config
        self.n_layers = config.n_layers
        self.vocab_size = config.vocab_size
        self.max_seq_len = config.max_seq_len
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_k = config.d_k
        self.d_v = config.d_v
        self.d_ff = config.d_ff
        self.rng_seed = config.rng_seed
        self.rng = np.random.default_rng(self.rng_seed)
        self.initialize_weights()
        self.lookup = config.lookup
        self.eps = config.eps
        

    def initialize_weights(self):
        # Token embedding matrix
        self.E = random_normal(self.vocab_size, self.d_model, self.rng)

        # Positional encoding matrix
        self.D = random_normal(self.max_seq_len, self.d_model, self.rng)

        # Query projection matrix
        self.W_Q = np.stack([
            np.stack([
            xavier_uniform(self.d_model, self.d_k, self.rng) for _ in range(self.n_heads)
            ], axis=0) for _ in range(self.n_layers)
        ], axis=0)

        # Key projection matrix
        self.W_K = np.stack([
            np.stack([
            xavier_uniform(self.d_model, self.d_k, self.rng) for _ in range(self.n_heads)
            ], axis=0) for _ in range(self.n_layers)
        ], axis=0)

        # Value projection matrix
        self.W_V = np.stack([
            np.stack([
                xavier_uniform(self.d_model, self.d_v, self.rng) for _ in range(self.n_heads)
            ], axis=0) for _ in range(self.n_layers)
        ], axis=0)

        # Output projection matrix
        self.W_O = np.stack([
            xavier_uniform(int(self.d_v * self.n_heads), self.d_model, self.rng) for _ in range(self.n_layers)
        ], axis=0)

        # Layer norm 1 weights
        self.gamma_1 = np.ones((self.n_layers, self.d_model))
        self.beta_1 = np.zeros((self.n_layers, self.d_model))

        # Feedforward network weights
        self.W_1 = np.stack([
            xavier_uniform(self.d_model, self.d_ff, self.rng) for _ in range(self.n_layers)
        ], axis=0)
        self.b_1 = np.stack([
            np.zeros(self.d_ff) for _ in range(self.n_layers)
        ], axis=0)
        self.W_2 = np.stack([
            xavier_uniform(self.d_ff, self.d_model, self.rng) for _ in range(self.n_layers)
        ], axis=0)
        self.b_2 = np.stack([
            np.zeros(self.d_model) for _ in range(self.n_layers)
        ], axis=0)

        # Layer norm 2 weights
        self.gamma_2 = np.ones((self.n_layers, self.d_model))
        self.beta_2 = np.zeros((self.n_layers, self.d_model))


    def forward(self, seq):
        if isinstance(seq, str):
            seq = [seq]
        self.seq_len = len(seq[0])
        batch_size = len(seq)
        self.batch_size = batch_size
        indices = np.stack([[self.lookup[base] for base in seq[i]] for i in range(batch_size)], axis = 0)
        self.H = [self.E[indices] + self.D[:indices.shape[1]]]
        for layer_i in range(self.n_layers):
            H_i = self.H[-1]
            A_i = softmax_row(einsum('bij,hjk,hmk,blm->bhil', H_i, self.W_Q[layer_i], self.W_K[layer_i], H_i, optimize=True) / np.sqrt(self.d_k))
            heads_i = einsum('bhil,blk,hkm->bhim', A_i, H_i, self.W_V[layer_i], optimize=True)
            delta_H_i = heads_i.swapaxes(1, 2).reshape(batch_size, H_i.shape[1], self.n_heads * self.d_v) @ self.W_O[layer_i]
            U = layer_norm(H_i + delta_H_i, self.gamma_1[layer_i], self.beta_1[layer_i], eps=self.eps)
            delta_U = relu(U @ self.W_1[layer_i] + self.b_1[layer_i]) @ self.W_2[layer_i] + self.b_2[layer_i]
            H_next = layer_norm(U + delta_U, self.gamma_2[layer_i], self.beta_2[layer_i], eps=self.eps)
            self.H.append(H_next)

        return self.H[-1]


    def forward_single(self, seq):
        return self.forward([seq])[0]

    def backward(self, G, Z_n):

        sigma_n2 = np.sqrt(
                    np.var(Z_n, axis=-1, keepdims=True) + self.eps
                )
        mu_n2 = np.mean(Z_n, axis=-1, keepdims=True)
        Zhat_n = (Z_n - mu_n2) / sigma_n2
        G_Zhat_n = G * self.gamma_2[-1][None, None, :]
        # np.einsum('dab,b->dab', G, self.gamma_2[-1])

        G_Z_n = (1.0 / sigma_n2) * (G_Zhat_n - np.mean(G_Zhat_n, axis=-1, keepdims=True) - Zhat_n * np.mean(G_Zhat_n * Zhat_n, axis=-1, keepdims=True))

        G_gamma_2n = np.sum(G * Zhat_n, axis=(0, 1))
        G_beta_2n = np.sum(G, axis=(0, 1))


        return G_Z_n, G_gamma_2n, G_beta_2n
    