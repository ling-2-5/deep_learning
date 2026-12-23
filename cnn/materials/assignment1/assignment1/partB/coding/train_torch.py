"""Training driver for the PyTorch counterpart CNN (reference for Part B).

Uses the same data pipeline, architecture, optimiser and hyper-parameters as the
from-scratch NumPy implementation so that the reported accuracies are comparable.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data import load_cifar100
from model_torch import build_cnn, num_parameters

RESULTS = Path(__file__).resolve().parent / "results"

# in test mode, evaluate the model on the test set and return the accuracy and mean loss
# without computing gradients, using the given device (CPU or GPU)
def evaluate(model, loader, device="cpu"):
    model.eval() # convert the model to evaluation mode, which disables dropout and batch normalization layers, and sets the model to use the running statistics instead of the batch statistics
    # to solve inconsistency by dropout and batch normalization layers, pytorch expands the batch size to 2x when evaluating, to keep the same expected value of the output, but this is not necessary for our model since we don't use dropout or batch normalization layers, so we can just set the model to evaluation mode and use the running statistics
    correct = total = 0
    loss_sum = 0.0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad(): # disable gradient computation, which reduces memory usage and speeds up computations during evaluation
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss_sum += loss_fn(logits, yb).item()
            correct += (logits.argmax(1) == yb).sum().item()
            total += yb.numel()
    return correct / total, loss_sum / total


def train(epochs: int = 15, batch_size: int = 128, lr: float = 1e-3,
          seed: int = 0, limit_train: int | None = None,
          limit_test: int | None = None, tag: str = "torch",
          verbose: bool = True, save_every_epoch: bool = True) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # limit the training and test sets if specified, for quick smoke tests
    x_train, y_train, x_test, y_test, _ = load_cifar100()
    if limit_train:
        x_train, y_train = x_train[:limit_train], y_train[:limit_train]
    if limit_test:
        x_test, y_test = x_test[:limit_test], y_test[:limit_test]

    xtr = torch.from_numpy(x_train)
    ytr = torch.from_numpy(y_train).long()
    xte = torch.from_numpy(x_test)
    yte = torch.from_numpy(y_test).long()

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xtr, ytr),
        batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xte, yte),
        batch_size=256, shuffle=False, num_workers=0)
    # build the CNN model, count the number of parameters, create the optimizer and loss function
    model = build_cnn(seed=seed, device=device)
    n_params = num_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    history = {"epoch": [], "train_loss": [], "test_loss": [],
               "test_acc": [], "epoch_time": []}
    # if verbose, print the training configuration, including the number of parameters, training and test set sizes, number of epochs, batch size, and learning rate
    if verbose:
        print(f"[{tag}] params={n_params:,}  train={len(x_train):,}  "
              f"test={len(x_test):,}  epochs={epochs}  batch={batch_size}  lr={lr}")

    # training loop for the specified number of epochs, where for each epoch, the model is trained on the training set and evaluated on the test set, and the results are recorded in the history dictionary
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        epoch_loss, seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * yb.numel()
            seen += yb.numel()
        train_loss = epoch_loss / seen
        test_acc, test_loss = evaluate(model, test_loader, device)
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
            save_outputs(model, history, tag, quiet=True)

    return {"model": model, "history": history}


def save_outputs(model, history: dict, tag: str, quiet: bool = False) -> None:
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{tag}_history.json", "w") as f:
        json.dump(history, f, indent=2)
    torch.save(model.state_dict(), RESULTS / f"{tag}_params.pt")
    if not quiet:
        print(f"Saved results/{tag}_history.json and results/{tag}_params.pt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-test", type=int, default=None)
    ap.add_argument("--tag", type=str, default="torch")
    args = ap.parse_args()

    result = train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                   seed=args.seed, limit_train=args.limit_train,
                   limit_test=args.limit_test, tag=args.tag)
    save_outputs(result["model"], result["history"], args.tag)


if __name__ == "__main__":
    main()
