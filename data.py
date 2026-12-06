"""Load MNIST without any ML framework: download the raw IDX files and parse them."""

from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

DATA_DIR = Path(__file__).resolve().parent / "data"

# MNIST's pixel mean and standard deviation. The demo applies the same numbers,
# so training and inference see inputs on the same scale.
MEAN = 0.1307
STD = 0.3081


def _download(name: str) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / FILES[name]
    if not path.exists():
        print(f"downloading {FILES[name]} ...")
        urllib.request.urlretrieve(BASE_URL + FILES[name], path)
    return path


def _read_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"{path} is not an IDX image file")
        buffer = f.read(count * rows * cols)
    return np.frombuffer(buffer, dtype=np.uint8).reshape(count, rows * cols)


def _read_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"{path} is not an IDX label file")
        buffer = f.read(count)
    return np.frombuffer(buffer, dtype=np.uint8)


def _normalise(images: np.ndarray) -> np.ndarray:
    return (images.astype(np.float32) / 255.0 - MEAN) / STD


def load_mnist() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return ((x_train, y_train), (x_test, y_test)) with x normalised to float32."""
    x_train = _normalise(_read_images(_download("train_images")))
    y_train = _read_labels(_download("train_labels")).astype(np.int64)
    x_test = _normalise(_read_images(_download("test_images")))
    y_test = _read_labels(_download("test_labels")).astype(np.int64)
    return (x_train, y_train), (x_test, y_test)
