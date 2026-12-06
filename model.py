"""A small multilayer perceptron with hand-written backpropagation.

No autograd, no framework: every gradient below is derived by hand and
checked against the shapes of the matrices it multiplies.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)  # keeps exp() from overflowing
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


class MLP:
    """Fully connected network: input -> ReLU -> hidden -> softmax over classes."""

    def __init__(self, sizes: tuple[int, ...] = (784, 128, 10), seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        self.params: dict[str, np.ndarray] = {}
        for layer, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:]), start=1):
            # He initialisation: keeps activation variance stable through ReLU layers.
            self.params[f"W{layer}"] = rng.normal(
                0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)
            ).astype(np.float32)
            self.params[f"b{layer}"] = np.zeros(fan_out, dtype=np.float32)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        z1 = x @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        return z2, {"x": x, "z1": z1, "a1": a1}

    def loss_and_grads(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[float, dict[str, np.ndarray]]:
        logits, cache = self.forward(x)
        probs = softmax(logits)
        n = len(y)

        # Mean cross-entropy, with a tiny epsilon so log(0) cannot produce -inf.
        loss = float(-np.log(probs[np.arange(n), y] + 1e-12).mean())

        # d(loss)/d(logits) simplifies to (softmax - one_hot) / n.
        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n

        grads: dict[str, np.ndarray] = {}
        grads["W2"] = cache["a1"].T @ dlogits
        grads["b2"] = dlogits.sum(axis=0)

        # Push the error back through the second layer, then through ReLU.
        da1 = dlogits @ self.params["W2"].T
        dz1 = da1 * (cache["z1"] > 0.0)
        grads["W1"] = cache["x"].T @ dz1
        grads["b1"] = dz1.sum(axis=0)

        return loss, grads

    def predict(self, x: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(x)
        return logits.argmax(axis=1)


class Adam:
    """Adam optimiser, written out so the update rule is visible."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        correction1 = 1.0 - self.beta1**self.t
        correction2 = 1.0 - self.beta2**self.t
        for name, param in params.items():
            grad = grads[name]
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * grad
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * grad * grad
            m_hat = self.m[name] / correction1
            v_hat = self.v[name] / correction2
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
