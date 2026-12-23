# Part B — Build a Neural Network From Scratch (NumPy only)

From-scratch implementation of the six required modules plus a small CNN trained on
CIFAR-100, compared against an identical PyTorch counterpart.

## Requirements
- Python 3.12 (`deep-learning` conda env): NumPy 2.5, Matplotlib 3.11.
- PyTorch 2.14 (CPU) is used **only** as the reference/oracle for the comparison and
  parity tests — never in the from-scratch code path.

## Layout
```
partB/
  nn/modules.py       # GELU, Linear, CrossEntropyLoss, Adam, Conv2d, SwitchNorm2d,
                      #   MaxPool2d, Flatten, Sequential  (forward + backward each)
  data.py             # CIFAR-100 pickle loader -> NumPy, normalisation, mini-batches
  model_numpy.py      # CNN built from the from-scratch modules
  model_torch.py      # identical CNN in PyTorch (incl. torch SwitchNorm2d)
  train_numpy.py      # training/eval driver (resumable, per-epoch checkpoints)
  train_torch.py      # PyTorch counterpart driver
  gradcheck.py        # finite-difference gradient checks for every module
  parity.py           # NumPy vs PyTorch forward/backward parity on identical weights
  make_figures.py     # regenerates all figures and results_summary.json
  PartB.ipynb         # narrative notebook (executed)
  build_notebook.py   # regenerates PartB.ipynb
  report/report.tex   # LaTeX report (compiled to report/report.pdf)
  figures/            # training_curves, sample_predictions, gradcheck_table, parity_table
  results/            # histories, checkpoints, results_summary.json
```

## Modules (PyTorch-like API)
Each class exposes `forward(x)`, `backward(grad)` and `parameters()`:

| Module | Config |
|---|---|
| `GELU` | tanh approximation (as specified) |
| `Linear` | `in_features, out_features, bias` |
| `CrossEntropyLoss` | mean reduction, stable log-sum-exp |
| `Adam` | `lr`, betas, eps, weight_decay |
| `Conv2d` | `in_channels, out_channels, kernel_size, stride, bias` (im2col/col2im, no library conv) |
| `SwitchNorm2d` | `num_features` (arXiv:1907.10473) |

## Verify
```bash
python gradcheck.py     # finite-difference gradients (float64)
python parity.py        # NumPy vs PyTorch parity (identical weights)
```

## Reproduce training / figures
```bash
python train_numpy.py --epochs 15 --batch-size 128 --lr 1e-3 --tag numpy
python train_torch.py --epochs 15 --batch-size 128 --lr 1e-3 --tag torch
python train_numpy.py --epochs 15 --resume          # resumable
python make_figures.py
```

## Results (CIFAR-100, 15 epochs, Adam lr=1e-3)
| Model | Params | Best test acc | Final test acc | Time |
|---|---|---|---|---|
| NumPy (from scratch) | 643,958 | **49.52%** | 47.25% | 84.9 min |
| PyTorch counterpart | 643,958 | **49.62%** | 47.66% | 15.7 min |

- Gradient checks: max relative error ≤ 9.8e-8 (float64).
- Parity with PyTorch: forward 8.1e-12, backward 1.4e-9 (float64).

