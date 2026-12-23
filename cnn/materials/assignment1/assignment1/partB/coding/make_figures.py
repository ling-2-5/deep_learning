"""Generate all Part B figures and the results comparison table.

Outputs (into ``figures/`` and ``results/``):

* training_curves.png     - NumPy vs PyTorch accuracy/loss curves
* gradcheck_table.png     - finite-difference gradient errors (rendered table)
* parity_table.png        - NumPy vs PyTorch forward/backward parity
* sample_predictions.png  - example CIFAR-100 test images with predicted labels
* results_summary.json/csv - machine-readable comparison
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import nn
from data import load_cifar100
from model_numpy import build_cnn, evaluate
import gradcheck as gc
import parity as pa

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
RES = BASE / "results"
FIG.mkdir(exist_ok=True)


def load_history(tag: str) -> dict:
    with open(RES / f"{tag}_history.json") as f:
        return json.load(f)


def load_numpy_model(tag: str = "numpy"):
    model = build_cnn(seed=0)
    ckpt = np.load(RES / f"{tag}_params.npz")
    for i, p in enumerate(model.parameters()):
        p.data[...] = ckpt[f"param_{i}"]
    return model


def plot_curves(hist_np: dict, hist_torch: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ep = hist_np["epoch"]

    axes[0].plot(ep, np.array(hist_np["test_acc"]) * 100, "-o", label="NumPy (from scratch)", color="#1f77b4")
    axes[0].plot(ep, np.array(hist_torch["test_acc"]) * 100, "-s", label="PyTorch counterpart", color="#d62728")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("CIFAR-100 test accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(ep, hist_np["test_loss"], "-o", label="NumPy test", color="#1f77b4")
    axes[1].plot(ep, hist_torch["test_loss"], "-s", label="PyTorch test", color="#d62728")
    axes[1].plot(ep, hist_np["train_loss"], "--o", alpha=0.6, label="NumPy train", color="#1f77b4")
    axes[1].plot(ep, hist_torch["train_loss"], "--s", alpha=0.6, label="PyTorch train", color="#d62728")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-entropy loss")
    axes[1].set_title("Loss curves")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", dpi=150)
    plt.close(fig)


def _render_table(ax, data, col_labels, title):
    ax.axis("off")
    tbl = ax.table(cellText=data, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 1.35)
    ax.set_title(title, fontsize=11, pad=8)


def plot_gradcheck() -> dict:
    import gradcheck as gc
    results = gc.run_all(verbose=False)
    rows = [[k, f"{v:.2e}"] for k, v in results.items()]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    _render_table(ax, rows, ["Module", "max relative error"], "Gradient check (finite differences, float64)")
    fig.tight_layout()
    fig.savefig(FIG / "gradcheck_table.png", dpi=150)
    plt.close(fig)
    return results


def plot_parity() -> dict:
    res32 = pa.run(dtype="float32")
    res64 = pa.run(dtype="float64")
    rows = [
        ["float32", f"{res32['forward_max_rel_err']:.2e}", f"{res32['backward_max_rel_err']:.2e}"],
        ["float64", f"{res64['forward_max_rel_err']:.2e}", f"{res64['backward_max_rel_err']:.2e}"],
    ]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    _render_table(ax, rows, ["Precision", "forward rel-err", "backward rel-err"],
                  "NumPy vs PyTorch parity (identical weights)")
    fig.tight_layout()
    fig.savefig(FIG / "parity_table.png", dpi=150)
    plt.close(fig)
    return {"float32": res32, "float64": res64}


def plot_samples(model, n: int = 24) -> float:
    x_train, y_train, x_test, y_test, names = load_cifar100()
    rng = np.random.default_rng(1)
    idx = rng.choice(len(x_test), size=n, replace=False)
    xb, yb = x_test[idx], y_test[idx]
    logits = model.forward(xb)
    preds = logits.argmax(axis=1)

    mean = np.array([0.5071, 0.4865, 0.4409]).reshape(3, 1, 1)
    std = np.array([0.2673, 0.2564, 0.2762]).reshape(3, 1, 1)
    rows, cols = 3, 8
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.7))
    for a, i in zip(axes.flat, range(n)):
        img = xb[i] * std + mean
        img = np.clip(img.transpose(1, 2, 0), 0, 1)
        a.imshow(img)
        correct = preds[i] == yb[i]
        color = "green" if correct else "red"
        a.set_title(f"pred: {names[preds[i]]}\n(gt: {names[yb[i]]})",
                    fontsize=6.5, color=color)
        a.axis("off")
    fig.suptitle("NumPy CNN predictions on CIFAR-100 test images", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "sample_predictions.png", dpi=150)
    plt.close(fig)
    return float((preds == yb).mean())


def main() -> None:
    hist_np = load_history("numpy")
    hist_torch = load_history("torch")
    plot_curves(hist_np, hist_torch)
    grad_results = plot_gradcheck()
    parity_results = plot_parity()

    model = load_numpy_model("numpy")
    _, _, x_test, y_test, _ = load_cifar100()
    test_acc, test_loss = evaluate(model, x_test, y_test)
    sample_acc = plot_samples(model)

    summary = {
        "numpy": {
            "best_test_acc": max(hist_np["test_acc"]),
            "final_test_acc": hist_np["test_acc"][-1],
            "final_test_loss": hist_np["test_loss"][-1],
            "params": hist_np["num_params"],
            "epochs": hist_np["epochs"],
            "total_time_s": sum(hist_np["epoch_time"]),
            "reloaded_test_acc": test_acc,
            "sample_grid_acc": sample_acc,
        },
        "torch": {
            "best_test_acc": max(hist_torch["test_acc"]),
            "final_test_acc": hist_torch["test_acc"][-1],
            "final_test_loss": hist_torch["test_loss"][-1],
            "params": hist_torch["num_params"],
            "epochs": hist_torch["epochs"],
            "total_time_s": sum(hist_torch["epoch_time"]),
        },
        "gradcheck": grad_results,
        "parity": parity_results,
    }
    with open(RES / "results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "numpy_best_test_acc": summary["numpy"]["best_test_acc"],
        "torch_best_test_acc": summary["torch"]["best_test_acc"],
        "numpy_final_test_acc": summary["numpy"]["final_test_acc"],
        "torch_final_test_acc": summary["torch"]["final_test_acc"],
        "parity_f64_backward": summary["parity"]["float64"]["backward_max_rel_err"],
        "gradcheck_max": max(grad_results.values()),
    }, indent=2))


if __name__ == "__main__":
    main()
