"""Simple fusion baselines: PyTorch MLP/logistic baseline + pure-Python logistic baseline."""

from __future__ import annotations

import math

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    _HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    _HAS_TORCH = False


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class PurePythonLogisticBaseline:
    """L2-regularized logistic regression in pure Python for deterministic CPU smoke baselines.

    NOTE: Used for software verification and transparent baseline comparisons when torch/sklearn
    are unavailable. Never saved as a production checkpoint.
    """

    def __init__(self, l2: float = 0.05, lr: float = 0.1, epochs: int = 200) -> None:
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.weights: list[float] = []
        self.bias: float = 0.0

    def fit(self, X: list[list[float]], y: list[int]) -> "PurePythonLogisticBaseline":
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and same length.")
        n = len(X)
        d = len(X[0])
        self.weights = [0.0] * d
        self.bias = 0.0
        for _ in range(self.epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            for xi, yi in zip(X, y):
                z = self.bias + sum(wj * xj for wj, xj in zip(self.weights, xi))
                err = _sigmoid(z) - float(yi)
                for j in range(d):
                    grad_w[j] += err * xi[j]
                grad_b += err
            for j in range(d):
                self.weights[j] -= self.lr * ((grad_w[j] / n) + self.l2 * self.weights[j])
            self.bias -= self.lr * (grad_b / n)
        return self

    def predict_logits(self, X: list[list[float]]) -> list[float]:
        return [
            self.bias + sum(wj * xj for wj, xj in zip(self.weights, xi))
            for xi in X
        ]

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [_sigmoid(z) for z in self.predict_logits(X)]


if _HAS_TORCH:

    class SimpleFusionBaseline(nn.Module):
        """Transparent logistic or 1-hidden-layer MLP fusion baseline (Ablation #5)."""

        def __init__(self, input_dim: int, hidden_dim: int = 0, dropout: float = 0.1) -> None:
            super().__init__()
            if hidden_dim > 0:
                self.net: nn.Module = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                )
            else:
                self.net = nn.Linear(input_dim, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1)
