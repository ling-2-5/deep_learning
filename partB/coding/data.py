"""CIFAR-100 loading utilities using only the standard library + NumPy.

The provided ``cifar-100-python`` folder contains Python pickles. We read them
directly (no torchvision needed for the from-scratch path) and expose NumPy arrays
normalised with the standard CIFAR-100 channel statistics.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np

Array = np.ndarray

# Standard CIFAR-100 channel mean/std (as used in Part A).
CIFAR_MEAN = np.array([0.5071, 0.4865, 0.4409], dtype=np.float32)
CIFAR_STD = np.array([0.2673, 0.2564, 0.2762], dtype=np.float32)


def default_data_root() -> Path:
    """Location of the unpacked ``cifar-100-python`` folder."""
    return Path(__file__).resolve().parent.parent / "cifar-100-python"


def _load_split(path: Path) -> Tuple[Array, Array]:
    with open(path, "rb") as f:
        entry = pickle.load(f, encoding="latin1")
    images = entry["data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    labels = np.asarray(entry["fine_labels"], dtype=np.int64)
    return images, labels


def load_cifar100(data_root: Path | str | None = None,
                  normalize: bool = True):
    """Return ``(x_train, y_train, x_test, y_test, class_names)`` as NumPy arrays.

    Images are ``float32`` with shape ``(N, 3, 32, 32)``. When ``normalize`` is
    true, per-channel standardisation is applied.
    """
    root = Path(data_root) if data_root is not None else default_data_root()
    x_train, y_train = _load_split(root / "train")
    x_test, y_test = _load_split(root / "test")

    if normalize:
        mean = CIFAR_MEAN.reshape(1, 3, 1, 1)
        std = CIFAR_STD.reshape(1, 3, 1, 1)
        x_train = (x_train - mean) / std
        x_test = (x_test - mean) / std

    try:
        with open(root / "meta", "rb") as f:
            meta = pickle.load(f, encoding="latin1")
        class_names = list(meta["fine_label_names"])
    except Exception:  # pragma: no cover - meta should always exist
        class_names = None

    return x_train, y_train, x_test, y_test, class_names


def iterate_minibatches(x: Array, y: Array, batch_size: int,
                        rng: np.random.Generator, shuffle: bool = True
                        ) -> Iterator[Tuple[Array, Array]]:
    """Yield ``(xb, yb)`` mini-batches; shuffles indices when requested."""
    n = x.shape[0]
    indices = np.arange(n)
    if shuffle:
        rng.shuffle(indices)
    for start in range(0, n, batch_size):
        batch = indices[start:start + batch_size]
        yield x[batch], y[batch]
