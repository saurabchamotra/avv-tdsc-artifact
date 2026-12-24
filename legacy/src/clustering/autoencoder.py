"""
NumPy MLP autoencoder — Algorithm 1, line 14: `Train AE(X; Theta); Z <- Enc(X)`.

A minimal dependency-free autoencoder (single hidden encoder/decoder
layer, tanh activations, Adam optimizer). Kept in plain NumPy rather
than torch so the artifact has no heavy/optional deep-learning
dependency for its core reproduction path.

Notes carried over from development (see repository README):
  - SGD reliably undertrains this network; Adam is used throughout.
  - Early stopping is disabled in the production path: stopping on a
    validation criterion introduces run-to-run floating-point
    non-determinism across processes. Training instead runs a fixed
    number of epochs with a fixed seed for reproducibility.
  - All random draws are explicitly seeded (see `seed` argument).
"""
from __future__ import annotations

import numpy as np


class NumpyAutoencoder:
    def __init__(self, input_dim: int, latent_dim: int = 16,
                 hidden_dim: int | None = None, seed: int = 17):
        rng = np.random.default_rng(seed)
        hidden_dim = hidden_dim or max(latent_dim * 2, 8)

        def glorot(n_in, n_out):
            limit = np.sqrt(6.0 / (n_in + n_out))
            return rng.uniform(-limit, limit, size=(n_in, n_out))

        self.W1 = glorot(input_dim, hidden_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = glorot(hidden_dim, latent_dim)
        self.b2 = np.zeros(latent_dim)
        self.W3 = glorot(latent_dim, hidden_dim)
        self.b3 = np.zeros(hidden_dim)
        self.W4 = glorot(hidden_dim, input_dim)
        self.b4 = np.zeros(input_dim)

        self._params = ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]
        self._m = {p: np.zeros_like(getattr(self, p)) for p in self._params}
        self._v = {p: np.zeros_like(getattr(self, p)) for p in self._params}
        self._t = 0

    @staticmethod
    def _tanh(x):
        return np.tanh(x)

    @staticmethod
    def _dtanh(a):
        return 1.0 - a ** 2

    def _forward(self, X):
        h1 = self._tanh(X @ self.W1 + self.b1)
        z = self._tanh(h1 @ self.W2 + self.b2)
        h2 = self._tanh(z @ self.W3 + self.b3)
        xhat = h2 @ self.W4 + self.b4
        return h1, z, h2, xhat

    def encode(self, X: np.ndarray) -> np.ndarray:
        _, z, _, _ = self._forward(X)
        return z

    def _adam_step(self, grads: dict, lr: float, beta1=0.9, beta2=0.999, eps=1e-8):
        self._t += 1
        for p in self._params:
            g = grads[p]
            self._m[p] = beta1 * self._m[p] + (1 - beta1) * g
            self._v[p] = beta2 * self._v[p] + (1 - beta2) * (g ** 2)
            m_hat = self._m[p] / (1 - beta1 ** self._t)
            v_hat = self._v[p] / (1 - beta2 ** self._t)
            update = lr * m_hat / (np.sqrt(v_hat) + eps)
            setattr(self, p, getattr(self, p) - update)

    def fit(self, X: np.ndarray, epochs: int = 200, lr: float = 1e-3,
            batch_size: int = 256, seed: int = 17, verbose: bool = False):
        rng = np.random.default_rng(seed)
        n = X.shape[0]

        for epoch in range(epochs):
            perm = rng.permutation(n)
            epoch_loss = 0.0
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                xb = X[idx]
                bs = xb.shape[0]

                h1, z, h2, xhat = self._forward(xb)
                diff = xhat - xb
                loss = float(np.mean(diff ** 2))
                epoch_loss += loss * bs

                d_xhat = 2.0 * diff / bs
                gW4 = h2.T @ d_xhat
                gb4 = d_xhat.sum(axis=0)

                d_h2 = (d_xhat @ self.W4.T) * self._dtanh(h2)
                gW3 = z.T @ d_h2
                gb3 = d_h2.sum(axis=0)

                d_z = (d_h2 @ self.W3.T) * self._dtanh(z)
                gW2 = h1.T @ d_z
                gb2 = d_z.sum(axis=0)

                d_h1 = (d_z @ self.W2.T) * self._dtanh(h1)
                gW1 = xb.T @ d_h1
                gb1 = d_h1.sum(axis=0)

                grads = dict(W1=gW1, b1=gb1, W2=gW2, b2=gb2,
                             W3=gW3, b3=gb3, W4=gW4, b4=gb4)
                self._adam_step(grads, lr=lr)

            if verbose and (epoch % max(1, epochs // 10) == 0):
                print(f"  epoch {epoch:4d}  recon MSE = {epoch_loss / n:.6f}")

        return self
