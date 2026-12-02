"""PyTorch linear-regression training loop.

This is the ONLY place model code lives. It is pulled in by the FastAPI service
on Render.com; it is never imported by Streamlit. Given a dataset's (xs, ys) and
hyperparameters, it fits ``y = slope*x + intercept`` with mini-batch SGD and
returns held-out metrics, the fitted weights, and the per-epoch loss curve.

Divergence is reported honestly. If the loss, the weights or the held-out
metrics stop being finite (or training ends with a larger loss than it began
with) the run is flagged ``diverged`` and its metrics are ``None``. We never
substitute a made-up number: an R² of 1,000,000 would look like a result.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

CONVERGED = "converged"
DIVERGED = "diverged"

MAX_LR = 10.0
MAX_EPOCHS = 5000


def _finite(value: float) -> bool:
    return math.isfinite(value)


def validate_hyperparameters(
    lr: float, batch_size: int, epochs: int, test_size: float, n_points: int
) -> None:
    """Raise ``ValueError`` for settings the loop cannot honour.

    The API layer also validates with Pydantic; this guard keeps the training
    function safe when it is called directly (tests, scripts, notebooks).
    """
    if not (_finite(lr) and 0.0 < lr <= MAX_LR):
        raise ValueError(f"lr must be in (0, {MAX_LR}], got {lr!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if not (1 <= epochs <= MAX_EPOCHS):
        raise ValueError(f"epochs must be in [1, {MAX_EPOCHS}], got {epochs!r}")
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size!r}")
    n_test = int(n_points * test_size)
    if n_test < 1 or n_points - n_test < 2:
        raise ValueError(
            f"{n_points} points with test_size={test_size} leaves too few "
            "points to train or to evaluate"
        )


def _train_test_split(
    xs: np.ndarray, ys: np.ndarray, test_size: float, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic shuffle-and-split (seed 0) so runs are comparable."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(xs))
    n_test = int(len(xs) * test_size)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return xs[train_idx], xs[test_idx], ys[train_idx], ys[test_idx]


def _metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> Dict[str, Optional[float]]:
    """MSE / MAE / R² on the given tensors; ``None`` for any non-finite value."""
    err = y_pred - y_true
    mse = torch.mean(err**2).item()
    mae = torch.mean(torch.abs(err)).item()
    ss_res = torch.sum(err**2)
    ss_tot = torch.sum((y_true - y_true.mean()) ** 2)
    r2 = (1.0 - ss_res / ss_tot).item() if ss_tot > 0 else 0.0

    return {
        "mse": mse if _finite(mse) else None,
        "mae": mae if _finite(mae) else None,
        "r2": r2 if _finite(r2) else None,
    }


_DIVERGED_METRICS: Dict[str, Optional[float]] = {"mse": None, "mae": None, "r2": None}


def train_linear_regression(
    xs: List[float],
    ys: List[float],
    lr: float,
    batch_size: int,
    epochs: int,
    test_size: float = 0.2,
) -> Tuple[Dict[str, Optional[float]], Dict[str, float], List[float], str]:
    """Fit a 1-D linear regression with mini-batch SGD.

    Returns ``(metrics, weights, loss_history, status)`` where:
        metrics       -> {'mse','mae','r2'} on the held-out test split
                         (all ``None`` if the run diverged)
        weights       -> {'slope','intercept'} of the fitted line
                         (empty dict if the run diverged)
        loss_history  -> per-epoch training MSE (for the live loss curve);
                         stops at the last finite epoch if the run diverged
        status        -> 'converged' or 'diverged'
    """
    validate_hyperparameters(lr, batch_size, epochs, test_size, len(xs))

    x_arr = np.asarray(xs, dtype=np.float32)
    y_arr = np.asarray(ys, dtype=np.float32)

    x_train, x_test, y_train, y_test = _train_test_split(x_arr, y_arr, test_size)

    x_train_t = torch.from_numpy(x_train).unsqueeze(1)
    y_train_t = torch.from_numpy(y_train).unsqueeze(1)
    x_test_t = torch.from_numpy(x_test).unsqueeze(1)
    y_test_t = torch.from_numpy(y_test).unsqueeze(1)

    torch.manual_seed(0)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    n = x_train_t.shape[0]
    loss_history: List[float] = []
    diverged = False

    for _ in range(epochs):
        perm = torch.randperm(n)
        epoch_loss = 0.0

        for start in range(0, n, batch_size):
            batch_idx = perm[start : start + batch_size]
            xb, yb = x_train_t[batch_idx], y_train_t[batch_idx]

            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * xb.shape[0]

        mean_loss = epoch_loss / n
        if not _finite(mean_loss):
            diverged = True  # stop: every further step would be NaN/inf
            break
        loss_history.append(mean_loss)

    slope, intercept = model.weight.item(), model.bias.item()
    if not (_finite(slope) and _finite(intercept)):
        diverged = True
    # Training that ends worse than it started is divergence, even when the
    # numbers are still finite (a learning rate just above the stability limit).
    if len(loss_history) > 1 and loss_history[-1] > loss_history[0]:
        diverged = True
    if not loss_history:
        diverged = True

    if diverged:
        return dict(_DIVERGED_METRICS), {}, loss_history, DIVERGED

    model.eval()
    with torch.no_grad():
        test_pred = model(x_test_t)
        metrics = _metrics(y_test_t, test_pred)

    if any(v is None for v in metrics.values()):
        return dict(_DIVERGED_METRICS), {}, loss_history, DIVERGED

    weights = {"slope": slope, "intercept": intercept}
    return metrics, weights, loss_history, CONVERGED


def predict(weights: Dict[str, float], x: float) -> float:
    """Apply fitted weights to a single feature value."""
    return weights["slope"] * x + weights["intercept"]
