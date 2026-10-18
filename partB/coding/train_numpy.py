"""Training / evaluation driver for the from-scratch NumPy CNN.

Usage
-----
    python train_numpy.py --epochs 15 --batch-size 128 --lr 1e-3
"""

from __future__ import annotations

import argparse # for parsing command-line arguments
import json
import time
from pathlib import Path

import numpy as np

import nn
from data import load_cifar100, iterate_minibatches
from model_numpy import build_cnn, num_parameters, evaluate

RESULTS = Path(__file__).resolve().parent / "results"
FIGURES = Path(__file__).resolve().parent / "figures"


def train(epochs: int = 15, batch_size: int = 128, lr: float = 1e-3,
          seed: int = 0, limit_train: int | None = None,
          limit_test: int | None = None, tag: str = "numpy",
          verbose: bool = True, save_every_epoch: bool = True,
          resume: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    x_train, y_train, x_test, y_test, _ = load_cifar100()
    # optional subsample for quick smoke tests
    if limit_train:
        x_train, y_train = x_train[:limit_train], y_train[:limit_train]
    if limit_test:
        x_test, y_test = x_test[:limit_test], y_test[:limit_test]

    model = build_cnn(seed=seed)
    n_params = num_parameters(model)
    optimizer = nn.Adam(lr=lr, params=model.parameters())
    loss_mod = nn.CrossEntropyLoss()

    history = {"epoch": [], "train_loss": [], "test_loss": [],
               "test_acc": [], "epoch_time": []}
    start_epoch = 1
    
    # if interrupted, and exist para file then continue from checkpoint
    # tag  = 'numpy'
    if resume and (RESULTS / f"{tag}_params.npz").exists():
        ckpt = np.load(RESULTS / f"{tag}_params.npz")
        for i, p in enumerate(model.parameters()):
            p.data[...] = ckpt[f"param_{i}"] # copy the checkpoint parameters into the model parameters
        # check if optimizer and history files exist, then load them
        if (RESULTS / f"{tag}_optim.npz").exists():
            optim = np.load(RESULTS / f"{tag}_optim.npz")
            optimizer.t = int(optim["t"])
            for idx in range(len(optimizer.params)):
                optimizer._m[idx] = optim[f"m_{idx}"].copy()
                optimizer._v[idx] = optim[f"v_{idx}"].copy()
        if (RESULTS / f"{tag}_history.json").exists():
            with open(RESULTS / f"{tag}_history.json") as f:
                history = json.load(f)
            start_epoch = (max(history["epoch"]) + 1) if history["epoch"] else 1
        # verbose control whether to print the resume message
        if verbose:
            print(f"[{tag}] resumed from epoch {start_epoch - 1}")
    if verbose:
        print(f"[{tag}] params={n_params:,}  train={len(x_train):,}  "
              f"test={len(x_test):,}  epochs={epochs}  batch={batch_size}  lr={lr}")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        epoch_loss, seen = 0.0, 0
        # train loop: zero grad, forward, loss, backward, update
        # iterate over the training data in minibatches, use rng to shuffle the data, and for each minibatch, perform the forward pass, compute the loss, perform the backward pass, and update the model parameters using the optimizer
        for xb, yb in iterate_minibatches(x_train, y_train, batch_size, rng):
            optimizer.zero_grad()
            logits = model.forward(xb)
            loss = loss_mod.forward(logits, yb)
            model.backward(loss_mod.backward())
            optimizer.step()
            epoch_loss += loss * xb.shape[0]
            seen += xb.shape[0]
        train_loss = epoch_loss / seen
        test_acc, test_loss = evaluate(model, x_test, y_test, batch_size=256)
        dt = time.time() - t0
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        history["epoch_time"].append(dt)
        history["num_params"] = n_params
        history["epochs"] = epochs
        history["batch_size"] = batch_size
        history["lr"] = lr
        history["seed"] = seed
        if verbose:
            print(f"[{tag}] epoch {epoch:2d}/{epochs} | train_loss {train_loss:.4f} "
                  f"| test_loss {test_loss:.4f} | test_acc {test_acc*100:5.2f}% "
                  f"| {dt:5.1f}s", flush=True)
        if save_every_epoch:
            save_outputs({"model": model, "history": history}, tag,
                         optimizer=optimizer, quiet=True)

    return {"model": model, "history": history}

# save as results/{tag}_history.json and results/{tag}_params.npz, and optionally results/{tag}_optim.npz if optimizer is provided
def save_outputs(result: dict, tag: str, optimizer=None, quiet: bool = False) -> None:
    RESULTS.mkdir(exist_ok=True)
    hist = result["history"]
    with open(RESULTS / f"{tag}_history.json", "w") as f:
        json.dump(hist, f, indent=2)
    ckpt = {f"param_{i}": p.data for i, p in enumerate(result["model"].parameters())}
    np.savez(RESULTS / f"{tag}_params.npz", **ckpt)
    if optimizer is not None:
        optim = {"t": np.array(optimizer.t)}
        for idx in range(len(optimizer.params)):
            optim[f"m_{idx}"] = optimizer._m.get(idx, np.zeros_like(optimizer.params[idx].data))
            optim[f"v_{idx}"] = optimizer._v.get(idx, np.zeros_like(optimizer.params[idx].data))
        np.savez(RESULTS / f"{tag}_optim.npz", **optim)
    if not quiet:
        print(f"Saved results/{tag}_history.json and results/{tag}_params.npz")

# argparse command line arguments and call train() with the parsed arguments, then save the outputs
def main() -> None:
    # some default values for the command line arguments, such as epochs, batch size, learning rate, seed, limit train/test, tag, and resume
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-test", type=int, default=None)
    ap.add_argument("--tag", type=str, default="numpy")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    result = train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                   seed=args.seed, limit_train=args.limit_train,
                   limit_test=args.limit_test, tag=args.tag, resume=args.resume)
    save_outputs(result, args.tag, optimizer=None)


if __name__ == "__main__":
    main()
