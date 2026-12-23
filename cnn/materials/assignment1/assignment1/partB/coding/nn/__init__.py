"""A tiny, from-scratch neural-network library built on NumPy only.

Every module implements a PyTorch-like interface:

    y = module.forward(x)          # forward pass
    dx = module.backward(dy)       # backward pass (given upstream grad)

Modules that own trainable tensors expose ``parameters()`` which returns a list of
:class:`Parameter` objects (a `.data` array and a matching `.grad` array).

"""

from .modules import (
    GELU,
    Linear,
    CrossEntropyLoss,
    Adam,
    Conv2d,
    SwitchNorm2d,
    MaxPool2d,
    Flatten,
    Sequential,
    Parameter,
)

__all__ = [
    "GELU",
    "Linear",
    "CrossEntropyLoss",
    "Adam",
    "Conv2d",
    "SwitchNorm2d",
    "MaxPool2d",
    "Flatten",
    "Sequential",
    "Parameter",
]
