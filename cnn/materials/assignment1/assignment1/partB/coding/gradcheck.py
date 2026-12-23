"""Numerical gradient checking for the from-scratch modules.

For every module we compare the analytic gradients returned by ``backward`` with
central finite differences of a scalar surrogate loss. This file only relies on
NumPy; the optional PyTorch parity test is used purely as an external reference.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np

import nn

# df/dx ≈ (f(x + eps) - f(x - eps)) / (2 * eps)
def _numeric_grad(f: Callable[[np.ndarray], float], x: np.ndarray,
                  eps: float = 1e-5) -> np.ndarray:
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"]) # create an iterator to iterate over all elements of the input array x, allowing us to compute the numerical gradient for each element independently
    # for one x, calculate df/dx numerically
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        f_plus = f(x)
        x[idx] = orig - eps
        f_minus = f(x)
        x[idx] = orig
        grad[idx] = (f_plus - f_minus) / (2.0 * eps)
        it.iternext()
    return grad

# relative max error between a and b, defined as max(|a - b| / max(1e-8, |a| + |b|)), which is a common metric for comparing the similarity of two arrays, especially when their magnitudes may vary significantly
# demoninator to avoid division by zero
def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.maximum(1e-8, np.abs(a) + np.abs(b))
    return float(np.max(np.abs(a - b) / denom))

# turn a module's parameters to float64 so finite differences are precise
def _to64(mod):
    """Move a module's parameters to float64 so finite differences are precise."""
    for p in mod.parameters():
        p.data = p.data.astype(np.float64)
        p.grad = p.grad.astype(np.float64)
    return mod

# compare the analytic gradients(backward) with the numerical gradients (finite differences) 
def check_gelu(seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((4, 6)).astype(np.float64)
    mod = nn.GELU()
    y = mod.forward(x)
    g = rng.standard_normal(y.shape).astype(np.float64)
    dx_analytic = mod.backward(g)

    def f(xx):
        return float(np.sum(nn.GELU().forward(xx) * g))

    dx_num = _numeric_grad(f, x.astype(np.float64))
    return _rel_err(dx_analytic, dx_num)


def check_linear(seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((4, 5)).astype(np.float64)
    mod = _to64(nn.Linear(5, 3, bias=True, seed=seed))
    y = mod.forward(x)
    g = rng.standard_normal(y.shape).astype(np.float64)
    dx_analytic = mod.backward(g)
    dw_analytic = mod.weight.grad
    db_analytic = mod.bias.grad

    def f(xx):
        m = nn.Linear(5, 3, bias=True)
        m.weight.data = mod.weight.data.copy()
        m.bias.data = mod.bias.data.copy()
        return float(np.sum(m.forward(xx) * g))

    dx_num = _numeric_grad(f, x.astype(np.float64))

    def fw(w):
        return float(np.sum((x @ w.T + mod.bias.data) * g))

    def fb(b):
        return float(np.sum((x @ mod.weight.data.T + b) * g))

    dw_num = _numeric_grad(fw, mod.weight.data.astype(np.float64))
    db_num = _numeric_grad(fb, mod.bias.data.astype(np.float64))
    return max(_rel_err(dx_analytic, dx_num),
               _rel_err(dw_analytic, dw_num),
               _rel_err(db_analytic, db_num))


def check_cross_entropy(seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    logits = rng.standard_normal((5, 4)).astype(np.float64)
    target = rng.integers(0, 4, size=5)
    loss_mod = nn.CrossEntropyLoss()
    loss_mod.forward(logits, target)
    dlogits = loss_mod.backward()

    def f(xx):
        return nn.CrossEntropyLoss().forward(xx, target)

    dlogits_num = _numeric_grad(f, logits.astype(np.float64))
    return _rel_err(dlogits, dlogits_num)


def check_conv2d(seed: int = 0, stride=1, padding=1, bias=True) -> float:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((2, 3, 7, 7)).astype(np.float64)
    mod = _to64(nn.Conv2d(3, 4, 3, stride=stride, padding=padding, bias=bias, seed=seed))
    y = mod.forward(x)
    g = rng.standard_normal(y.shape).astype(np.float64)
    dx_analytic = mod.backward(g)
    dw_analytic = mod.weight.grad
    db_analytic = None if mod.bias is None else mod.bias.grad

    def make():
        m = nn.Conv2d(3, 4, 3, stride=stride, padding=padding, bias=bias)
        m.weight.data = mod.weight.data.copy()
        if bias:
            m.bias.data = mod.bias.data.copy()
        return m

    def f(xx):
        return float(np.sum(make().forward(xx) * g))

    def fw(w):
        m = make()
        m.weight.data = w.astype(np.float64)
        return float(np.sum(m.forward(x) * g))

    dx_num = _numeric_grad(f, x.astype(np.float64))
    dw_num = _numeric_grad(fw, mod.weight.data.astype(np.float64))
    errs = [_rel_err(dx_analytic, dx_num), _rel_err(dw_analytic, dw_num)]
    if bias:
        def fb(b):
            m = make()
            m.bias.data = b.astype(np.float64)
            return float(np.sum(m.forward(x) * g))
        db_num = _numeric_grad(fb, mod.bias.data.astype(np.float64))
        errs.append(_rel_err(db_analytic, db_num))
    return max(errs)


def check_switch_norm(seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((3, 4, 5, 5)).astype(np.float64)
    mod = _to64(nn.SwitchNorm2d(4))
    mod.weight.data = rng.standard_normal(4).astype(np.float64)
    mod.bias.data = rng.standard_normal(4).astype(np.float64)
    mod.mean_weight.data = rng.standard_normal(3).astype(np.float64)
    mod.var_weight.data = rng.standard_normal(3).astype(np.float64)
    y = mod.forward(x)
    g = rng.standard_normal(y.shape).astype(np.float64)
    dx_analytic = mod.backward(g)
    gw = mod.weight.grad
    gb = mod.bias.grad
    gwm = mod.mean_weight.grad
    gwv = mod.var_weight.grad

    def make():
        m = nn.SwitchNorm2d(4)
        m.weight.data = mod.weight.data.copy()
        m.bias.data = mod.bias.data.copy()
        m.mean_weight.data = mod.mean_weight.data.copy()
        m.var_weight.data = mod.var_weight.data.copy()
        return m

    def f(xx):
        return float(np.sum(make().forward(xx) * g))

    def fw(w):
        m = make()
        m.weight.data = w.astype(np.float64)
        return float(np.sum(m.forward(x) * g))

    def fb(b):
        m = make()
        m.bias.data = b.astype(np.float64)
        return float(np.sum(m.forward(x) * g))

    def fwm(v):
        m = make()
        m.mean_weight.data = v.astype(np.float64)
        return float(np.sum(m.forward(x) * g))

    def fwv(v):
        m = make()
        m.var_weight.data = v.astype(np.float64)
        return float(np.sum(m.forward(x) * g))

    return max(
        _rel_err(dx_analytic, _numeric_grad(f, x.astype(np.float64))),
        _rel_err(gw, _numeric_grad(fw, mod.weight.data.astype(np.float64))),
        _rel_err(gb, _numeric_grad(fb, mod.bias.data.astype(np.float64))),
        _rel_err(gwm, _numeric_grad(fwm, mod.mean_weight.data.astype(np.float64))),
        _rel_err(gwv, _numeric_grad(fwv, mod.var_weight.data.astype(np.float64))),
    )


def check_maxpool(seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((2, 3, 6, 6)).astype(np.float64)
    mod = nn.MaxPool2d(2, stride=2)
    y = mod.forward(x)
    g = rng.standard_normal(y.shape).astype(np.float64)
    dx_analytic = mod.backward(g)

    def f(xx):
        return float(np.sum(nn.MaxPool2d(2, stride=2).forward(xx) * g))

    return _rel_err(dx_analytic, _numeric_grad(f, x.astype(np.float64)))


def run_all(verbose: bool = True) -> Dict[str, float]:
    results = {
        "GELU": check_gelu(),
        "Linear": check_linear(),
        "CrossEntropyLoss": check_cross_entropy(),
        "Conv2d(stride=1,pad=1)": check_conv2d(stride=1, padding=1),
        "Conv2d(stride=2,pad=1)": check_conv2d(stride=2, padding=1),
        "Conv2d(no bias)": check_conv2d(bias=False),
        "SwitchNorm2d": check_switch_norm(),
        "MaxPool2d": check_maxpool(),
    }
    if verbose:
        print(f"{'module':<26} {'max rel-err':>12}")
        print("-" * 40)
        for name, err in results.items():
            print(f"{name:<26} {err:>12.3e}")
    return results


if __name__ == "__main__":  # pragma: no cover
    run_all()
