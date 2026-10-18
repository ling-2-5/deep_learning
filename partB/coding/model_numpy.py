"""A small CNN assembled from the from-scratch NumPy modules.

Architecture (compact, CPU-friendly, identical to the PyTorch counterpart):

    Conv2d(3,   32, 3, pad=1) -> SwitchNorm2d(32)  -> GELU -> MaxPool2d(2)
    Conv2d(32,  64, 3, pad=1) -> SwitchNorm2d(64)  -> GELU -> MaxPool2d(2)
    Conv2d(64, 128, 3, pad=1) -> SwitchNorm2d(128) -> GELU -> MaxPool2d(2)
    Flatten -> Linear(2048, 256) -> GELU -> Linear(256, 100)
"""

from __future__ import annotations

import numpy as np

import nn


def build_cnn(seed: int = 0) -> nn.Sequential:
    return nn.Sequential(
        # conv-switchnorm-gelu-maxpool blocks * 3 - flatten - linear-gelu-linear
        # channels expands from 3 -> 32 -> 64 -> 128, then flatten to 2048, then linear to 256, then linear to 100
        # space dimension shrinks from 32x32 -> 16x16 -> 8x8 -> 4x4, then flatten to 2048, then linear to 256, then linear to 100
        nn.Conv2d(3, 32, 3, stride=1, padding=1, seed=seed + 1),
        nn.SwitchNorm2d(32),
        nn.GELU(),
        nn.MaxPool2d(2, stride=2),
        nn.Conv2d(32, 64, 3, stride=1, padding=1, seed=seed + 2),
        nn.SwitchNorm2d(64),
        nn.GELU(),
        nn.MaxPool2d(2, stride=2),
        nn.Conv2d(64, 128, 3, stride=1, padding=1, seed=seed + 3),
        nn.SwitchNorm2d(128),
        nn.GELU(),
        nn.MaxPool2d(2, stride=2),
        nn.Flatten(),
        nn.Linear(128 * 4 * 4, 256, seed=seed + 4),
        nn.GELU(),
        nn.Linear(256, 100, seed=seed + 5),
    )

# Calculate the total number of parameters in the model
def num_parameters(model) -> int:
    return sum(int(np.prod(p.data.shape)) for p in model.parameters())

# predicted forward pass for the model, return the predicted class indices for the input x in chunks (no gradient computation)
def predict(model, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Return predicted class indices for ``x`` in chunks (no grad)."""
    preds = []
    for start in range(0, x.shape[0], batch_size):
        logits = model.forward(x[start:start + batch_size])
        preds.append(logits.argmax(axis=1))
    return np.concatenate(preds, axis=0)

# backward pass for the model, return the accuracy and mean loss over the given arrays x and y in chunks
def evaluate(model, x: np.ndarray, y: np.ndarray,
             batch_size: int = 256) -> tuple[float, float]:
    """Return ``(accuracy, mean_loss)`` over the given arrays."""
    loss_mod = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    for start in range(0, x.shape[0], batch_size):
        xb = x[start:start + batch_size]
        yb = y[start:start + batch_size]
        logits = model.forward(xb)
        total_loss += loss_mod.forward(logits, yb) * xb.shape[0]
        correct += int((logits.argmax(axis=1) == yb).sum())
    n = x.shape[0]
    return correct / n, total_loss / n
