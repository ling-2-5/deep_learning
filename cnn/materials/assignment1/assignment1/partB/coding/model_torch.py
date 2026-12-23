"""PyTorch counterpart of the from-scratch CNN.

This module is used ONLY as the external reference for the accuracy comparison
required by the assignment. It mirrors the NumPy architecture exactly, including
a PyTorch re-implementation of Switchable Normalization (``torch.nn`` has no
built-in ``SwitchNorm2d``). The from-scratch implementation does not import this.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwitchNorm2d(nn.Module):
    """Switchable Normalization (arXiv:1907.10473) matching the NumPy version."""

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.mean_weight = nn.Parameter(torch.ones(3))
        self.var_weight = nn.Parameter(torch.ones(3))

    # forward pass to calculate mean and variance for the input x, then normalize x using the calculated mean and variance, and finally apply the learned weight and bias parameters to the normalized output
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        m = h * w
        xc = x.reshape(n, c, m)
        mu_i = xc.mean(dim=2, keepdim=True).reshape(n, c, 1, 1)
        var_i = xc.var(dim=2, unbiased=False, keepdim=True).reshape(n, c, 1, 1)
        mu_l = x.mean(dim=(1, 2, 3), keepdim=True)
        var_l = x.var(dim=(1, 2, 3), unbiased=False, keepdim=True)
        mu_b = x.mean(dim=(0, 2, 3), keepdim=True)
        var_b = x.var(dim=(0, 2, 3), unbiased=False, keepdim=True)

        wm = F.softmax(self.mean_weight, dim=0)
        wv = F.softmax(self.var_weight, dim=0)
        mu = wm[0] * mu_i + wm[1] * mu_l + wm[2] * mu_b
        var = wv[0] * var_i + wv[1] * var_l + wv[2] * var_b
        inv = 1.0 / torch.sqrt(var + self.eps)
        xhat = (x - mu) * inv
        return self.weight.reshape(1, c, 1, 1) * xhat + self.bias.reshape(1, c, 1, 1)

# build a CNN model
class CNN(nn.Module):
    def __init__(self, num_classes: int = 100) -> None:
        super().__init__() # super().__init__() calls the constructor of the parent class pytorch.nn.Module to initialize the module and its attributes, allowing the CNN class to inherit the functionality of nn.Module, such as parameter management and forward/backward propagation
        self.features = nn.Sequential(
            # conv-switchnorm-gelu-maxpool blocks * 3 - flatten - linear-gelu-linear
            # channels expands from 3 -> 32 -> 64 -> 128, then flatten to 2048, then linear to 256, then linear to 100
            # space dimension shrinks from 32x32 -> 16x16 -> 8x8 -> 4x4, then flatten to 2048, then linear to 256, then linear to 100
            nn.Conv2d(3, 32, 3, stride=1, padding=1),
            SwitchNorm2d(32), nn.GELU(approximate="tanh"), nn.MaxPool2d(2, stride=2),
            nn.Conv2d(32, 64, 3, stride=1, padding=1),
            SwitchNorm2d(64), nn.GELU(approximate="tanh"), nn.MaxPool2d(2, stride=2),
            nn.Conv2d(64, 128, 3, stride=1, padding=1),
            SwitchNorm2d(128), nn.GELU(approximate="tanh"), nn.MaxPool2d(2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.GELU(approximate="tanh"),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

# construct a CNN model with the given seed and device, and return the model moved to the specified device
def build_cnn(seed: int = 0, device: str = "cpu") -> CNN:
    torch.manual_seed(seed)
    model = CNN()
    return model.to(device)


def num_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
