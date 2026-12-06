"""Train the from-scratch MLP on MNIST and export weights for the browser demo.

    python train.py                 # default run, ~1 minute on a laptop CPU
    python train.py --epochs 12     # squeeze out a bit more accuracy
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from data import MEAN, STD, load_mnist
from model import Adam, MLP


def accuracy(model: MLP, x: np.ndarray, y: np.ndarray) -> float:
    return float((model.predict(x) == y).mean())


def export_for_browser(model: MLP, path: Path) -> None:
    """Flatten the weights into plain JSON so the demo needs no server or library."""
    payload: dict[str, object] = {"sizes": list(model.sizes), "mean": MEAN, "std": STD}
    for name, value in model.params.items():
        payload[name] = np.round(value, 4).ravel().tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"exported browser weights -> {path} ({path.stat().st_size / 1024:.0f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("model.npz"))
    parser.add_argument("--export-json", type=Path, default=Path("docs/weights.json"))
    args = parser.parse_args()

    (x_train, y_train), (x_test, y_test) = load_mnist()
    print(f"train {x_train.shape[0]} images, test {x_test.shape[0]} images")

    model = MLP((784, args.hidden, 10), seed=args.seed)
    optimiser = Adam(model.params, lr=args.lr)
    rng = np.random.default_rng(args.seed)

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        order = rng.permutation(len(x_train))
        running_loss = 0.0
        batches = 0

        for start in range(0, len(x_train), args.batch_size):
            idx = order[start : start + args.batch_size]
            loss, grads = model.loss_and_grads(x_train[idx], y_train[idx])
            optimiser.step(model.params, grads)
            running_loss += loss
            batches += 1

        print(
            f"epoch {epoch:2d}/{args.epochs}  "
            f"loss {running_loss / batches:.4f}  "
            f"train {accuracy(model, x_train, y_train):.4f}  "
            f"test {accuracy(model, x_test, y_test):.4f}  "
            f"({time.time() - started:.1f}s)"
        )

    final = accuracy(model, x_test, y_test)
    print(f"\nfinal test accuracy: {final:.4f}")

    np.savez(args.out, **model.params)
    print(f"saved numpy weights -> {args.out}")
    export_for_browser(model, args.export_json)


if __name__ == "__main__":
    main()
