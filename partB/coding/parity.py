"""Parity test: the from-scratch NumPy CNN vs the PyTorch counterpart.

Loads identical weights into both models, runs the same input through both, and
compares (a) forward activations and (b) gradients w.r.t. every parameter. This
validates that the hand-written forward/backward passes match PyTorch exactly.
"""

from __future__ import annotations

import numpy as np
import torch

import model_numpy
import model_torch


def _relative_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.maximum(1e-7, np.abs(a) + np.abs(b))
    return float(np.max(np.abs(a - b) / denom))


def run(seed: int = 0, dtype: str = "float32") -> dict:
    rng = np.random.default_rng(seed)
    # use same seed for both models
    np_model = model_numpy.build_cnn(seed=seed)
    torch_model = model_torch.build_cnn(seed=seed)
    np_dtype = np.float64 if dtype == "float64" else np.float32
    if dtype == "float64":
        for p in np_model.parameters():
            p.data = p.data.astype(np.float64)
        torch_model = torch_model.double()

    # Copy NumPy weights -> PyTorch (parameter order is identical by construction).
    np_params = np_model.parameters()
    torch_params = list(torch_model.parameters())
    assert len(np_params) == len(torch_params), (len(np_params), len(torch_params))
    with torch.no_grad():
        for p_np, p_torch in zip(np_params, torch_params):
            assert p_np.data.shape == tuple(p_torch.shape), (p_np.data.shape, p_torch.shape)
            p_torch.copy_(torch.from_numpy(p_np.data.astype(np_dtype)))
    # same random input x for forward, same random g for backward, and compare
    x = rng.standard_normal((16, 3, 32, 32)).astype(np_dtype)
    g = rng.standard_normal((16, 100)).astype(np_dtype)

    # Forward
    out_np = np_model.forward(x)
    out_torch = torch_model(torch.from_numpy(x))
    fwd_err = _relative_error(out_np, out_torch.detach().numpy().astype(np.float64))

    # Backward on the surrogate loss sum(out * g)
    np_model.backward(g)
    torch_model.zero_grad()
    (out_torch * torch.from_numpy(g)).sum().backward()

    grad_errs = []
    # iterate over parameters and compare gradients, save max erro
    for p_np, p_torch in zip(np_params, torch_params):
        grad_errs.append(_relative_error(
            p_np.grad.astype(np.float64), p_torch.grad.numpy().astype(np.float64)))
    max_grad_err = float(max(grad_errs))

    return {
        "forward_max_rel_err": fwd_err,
        "backward_max_rel_err": max_grad_err,
        "num_params": len(np_params),
    }


if __name__ == "__main__":  # pragma: no cover
    print("NumPy vs PyTorch parity")
    print("-" * 40)
    for dt in ("float32", "float64"):
        res = run(dtype=dt)
        print(f"[{dt}] forward max rel-err : {res['forward_max_rel_err']:.3e}")
        print(f"[{dt}] backward max rel-err: {res['backward_max_rel_err']:.3e}")
    print(f"parameter tensors         : {run()['num_params']}")
