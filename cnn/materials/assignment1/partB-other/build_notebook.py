"""Generate ``PartB.ipynb`` programmatically, then execute it to fill outputs."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

BASE = Path(__file__).resolve().parent

cells = []
def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))
def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))

md(r"""
# Assignment 1 — Part B: Building a Neural Network From Scratch

**Course:** MDS5122 / AIR5011 — Deep Learning and Applications (CUHK, Shenzhen)

This notebook implements and evaluates a small CNN on **CIFAR-100 using NumPy only**
(no PyTorch / TensorFlow / JAX / autograd / pre-existing convolution routines in the
from-scratch code). Each required module implements both the **forward** and
**backward** passes in a PyTorch-like class interface:

| Module | Config | File |
|---|---|---|
| `GELU` (tanh approx.) | — | `nn/modules.py` |
| `Linear` | `in_features, out_features, bias` | `nn/modules.py` |
| `CrossEntropyLoss` | — | `nn/modules.py` |
| `Adam` | `lr` | `nn/modules.py` |
| `Conv2d` | `in_channels, out_channels, kernel_size, stride, bias` | `nn/modules.py` |
| `SwitchNorm2d` | `num_features` | `nn/modules.py` |

A PyTorch **counterpart** with the identical architecture is trained for the accuracy
comparison. PyTorch is used *only* as the reference/oracle, never inside the
from-scratch implementation.
""")

md("## 0. Environment")
code(r"""
import sys, platform
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import HTML, display

%matplotlib inline
plt.rcParams["figure.dpi"] = 110

sys.path.insert(0, str(Path.cwd()))  # partB directory

def show_table(headers, rows, fmt=None):
    html = ["<table style='border-collapse:collapse'>",
            "<tr>" + "".join(
                f"<th style='border:1px solid #999;padding:4px 10px;background:#f0f0f0'>{h}</th>"
                for h in headers) + "</tr>"]
    for row in rows:
        html.append("<tr>" + "".join(
            f"<td style='border:1px solid #999;padding:4px 10px;text-align:center'>{c}</td>"
            for c in row) + "</tr>")
    html.append("</table>")
    display(HTML("".join(html)))

print("Python      :", sys.version.split()[0])
print("NumPy       :", np.__version__)
print("Platform    :", platform.platform())
try:
    import torch
    print("PyTorch     :", torch.__version__, "(reference only)")
except ImportError:
    print("PyTorch     : not installed")
""")

md(r"""
## 1. From-scratch modules

The library lives in `partB/nn/modules.py`. Highlights:

* **GELU** — exactly the assignment's tanh approximation
  $0.5x\,(1+\tanh(\sqrt{2/\pi}(x+0.044715x^3)))$ with analytic backward.
* **Conv2d** — vectorised **im2col/col2im**; no library convolution is used.
* **SwitchNorm2d** — fuses Instance-, Layer- and Batch-Normalization statistics with
  softmax-normalised learnable weights (arXiv:1907.10473), with full backward
  including gradients to the mixing weights.
* **Adam** — per-parameter moments with bias correction.

Every module exposes `forward(x)`, `backward(grad)` and (where relevant)
`parameters()`.
""")
code(r"""
import nn
from nn import GELU, Linear, CrossEntropyLoss, Adam, Conv2d, SwitchNorm2d

# Quick sanity demo of two modules.
x = np.array([[-1.0, 0.0, 1.0, 2.0]], dtype=np.float64)
print("GELU(-1,0,1,2)      :", GELU().forward(x))
lin = Linear(4, 2)
print("Linear output shape :", lin.forward(x).shape)
print("Conv2d output shape :", Conv2d(3, 8, 3, stride=1, padding=1).forward(np.zeros((2, 3, 32, 32))).shape)
print("SwitchNorm2d shape  :", SwitchNorm2d(8).forward(np.zeros((2, 8, 8, 8))).shape)
""")

md(r"""
## 2. Gradient check (finite differences)

For every module we compare the analytic gradient returned by `backward` with central
finite differences of a scalar surrogate loss. All computations are done in `float64`
so the numerical gradient is meaningful.
""")
code(r"""
import gradcheck as gc

grad_results = gc.run_all(verbose=False)
show_table(["Module", "max relative error"],
           [[k, f"{v:.2e}"] for k, v in grad_results.items()])
""")

md(r"""
## 3. Parity with PyTorch

We copy the *identical* weights into the PyTorch counterpart and compare (a) forward
outputs and (b) gradients w.r.t. every parameter. In `float64` the agreement is at the
level of machine precision, confirming the hand-written passes are correct; the
`float32` residual is ordinary rounding amplified through 14 layers.
""")
code(r"""
import parity as pa

rows = []
for dt in ("float32", "float64"):
    r = pa.run(dtype=dt)
    rows.append([dt, f"{r['forward_max_rel_err']:.2e}", f"{r['backward_max_rel_err']:.2e}"])
show_table(["precision", "forward max rel-err", "backward max rel-err"], rows)
""")

md(r"""
## 4. CIFAR-100 data

The provided `cifar-100-python` pickles are read directly with NumPy and normalised
with the standard CIFAR-100 channel statistics (`data.py`).
""")
code(r"""
from data import load_cifar100

x_train, y_train, x_test, y_test, class_names = load_cifar100()
print("train:", x_train.shape, x_train.dtype, "| test:", x_test.shape)
print("classes:", len(class_names))

fig, axes = plt.subplots(2, 6, figsize=(11, 4))
mean = np.array([0.5071, 0.4865, 0.4409]).reshape(3, 1, 1)
std = np.array([0.2673, 0.2564, 0.2762]).reshape(3, 1, 1)
rng = np.random.default_rng(0)
for ax, i in zip(axes.flat, rng.choice(len(x_test), 12, replace=False)):
    ax.imshow(np.clip((x_test[i] * std + mean).transpose(1, 2, 0), 0, 1))
    ax.set_title(class_names[y_test[i]], fontsize=8)
    ax.axis("off")
fig.suptitle("CIFAR-100 test images")
fig.tight_layout()
""")

md(r"""
## 5. Model architecture

A compact CNN: three `Conv → SwitchNorm → GELU → MaxPool` blocks followed by a small
classifier. Defined in `model_numpy.py` and mirrored in `model_torch.py`.
""")
code(r"""
from model_numpy import build_cnn, num_parameters

model = build_cnn(seed=0)
rows = []
for i, m in enumerate(model.modules):
    n = sum(int(np.prod(p.data.shape)) for p in m.parameters())
    if n:
        rows.append([i, type(m).__name__, f"{n:,}"])
rows.append(["", "TOTAL", f"{num_parameters(model):,}"])
show_table(["idx", "module", "#params"], rows)
""")

md(r"""
## 6. Training and comparison with the PyTorch counterpart

Both models are trained with **Adam (lr = 1e-3)**, batch size 128, for **15 epochs** on
the same data. The NumPy model trains entirely from scratch via the hand-written
backward passes (`train_numpy.py`); the PyTorch model uses the identical architecture
(`train_torch.py`). Histories were saved to `results/`.
""")
code(r"""
import json
from pathlib import Path

RES = Path("results")
hist_np = json.loads((RES / "numpy_history.json").read_text())
hist_torch = json.loads((RES / "torch_history.json").read_text())

best_np = max(hist_np["test_acc"]) * 100
best_torch = max(hist_torch["test_acc"]) * 100
final_np = hist_np["test_acc"][-1] * 100
final_torch = hist_torch["test_acc"][-1] * 100

rows = [
    ["NumPy (from scratch)", f"{hist_np['num_params']:,}", f"{best_np:.2f}",
     f"{final_np:.2f}", f"{sum(hist_np['epoch_time'])/60:.1f}"],
    ["PyTorch counterpart", f"{hist_torch['num_params']:,}", f"{best_torch:.2f}",
     f"{final_torch:.2f}", f"{sum(hist_torch['epoch_time'])/60:.1f}"],
]
show_table(["model", "params", "best test acc (%)", "final test acc (%)",
            "train time (min)"], rows)
""")

code(r"""
from IPython.display import Image, display
display(Image("figures/training_curves.png"))
""")

md(r"""
The two curves are almost indistinguishable: both peak near **49.5%** around epoch 10 and
then over-fit (training loss → ~0.2 while test loss rises). The NumPy model reaches
**49.52%** best / **47.25%** final vs the PyTorch counterpart's **49.62%** best /
**47.66%** final — a difference of only ~0.1–0.4 percentage points.
""")

md("### Example predictions (NumPy model)")
code(r"""
display(Image("figures/sample_predictions.png"))
""")

md(r"""
## 7. Verification figures

Gradient-check and parity tables, rendered to figures for the report.
""")
code(r"""
display(Image("figures/gradcheck_table.png"))
display(Image("figures/parity_table.png"))
""")

md(r"""
## 8. Reproducing the training

The long runs are scripted (not executed inside this notebook). From `partB/`:

```bash
python train_numpy.py --epochs 15 --batch-size 128 --lr 1e-3 --tag numpy
python train_torch.py --epochs 15 --batch-size 128 --lr 1e-3 --tag torch
python train_numpy.py --epochs 15 --resume    # resumable, checkpoints every epoch
python make_figures.py                        # regenerates all figures/tables
```

## 9. What I learned
""")
md(r"""
* Writing the backward passes by hand makes the chain rule concrete: every layer's
  gradient is a small derivation (e.g. `Conv2d` needs the transposed convolution
  `im2col`/`col2im`, and `SwitchNorm2d` needs gradients that flow through three
  different statistics *and* through the softmax mixing weights).
* **Batch statistics couple the samples in a mini-batch**, so a layer like
  `SwitchNorm2d`/BatchNorm is inherently different in `train` vs `eval` mode and its
  gradient has extra terms that a naive implementation misses.
* **Numerical stability matters**: a max-shifted log-sum-exp made cross-entropy behave
  far better than the raw formula.
* **Vectorisation is essential**: switching `Conv2d` from `einsum` to BLAS `matmul`
  roughly halved the NumPy training time, and re-checking gradients after every change
  caught mistakes immediately.
* **Parity testing against PyTorch is the strongest correctness signal** — matching
  gradients to ~1e-9 in `float64` gave confidence that the ~49.5% CIFAR-100 accuracy is
  limited by the architecture, not by a bug.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {
    "display_name": "deep-learning",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {"name": "python"}

out = BASE / "PartB.ipynb"
nbf.write(nb, str(out))
print("wrote", out)
