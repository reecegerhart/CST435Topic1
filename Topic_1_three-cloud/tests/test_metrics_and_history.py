"""Held-out metric correctness, the 20% split, and loss-history reporting."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from api.training import _metrics, _train_test_split, train_linear_regression
from shared.data import generate_linear


def test_metrics_match_hand_computation():
    y_true = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    y_pred = torch.tensor([[1.0], [2.0], [3.0], [6.0]])  # one miss of 2
    m = _metrics(y_true, y_pred)
    assert m["mse"] == pytest.approx(4.0 / 4)  # (0+0+0+4)/4
    assert m["mae"] == pytest.approx(2.0 / 4)  # (0+0+0+2)/4
    ss_tot = 5.0  # variance sum of [1,2,3,4] about its mean 2.5
    assert m["r2"] == pytest.approx(1.0 - 4.0 / ss_tot)


def test_perfect_predictions_give_r2_of_one():
    y = torch.tensor([[1.0], [3.0], [5.0]])
    m = _metrics(y, y.clone())
    assert m == {"mse": 0.0, "mae": 0.0, "r2": 1.0}


def test_split_is_twenty_percent_and_disjoint():
    xs = np.arange(500, dtype=np.float32)
    ys = xs * 2
    x_tr, x_te, y_tr, y_te = _train_test_split(xs, ys, 0.2)
    assert len(x_te) == 100 and len(x_tr) == 400
    assert set(x_tr.tolist()).isdisjoint(set(x_te.tolist()))
    # the split is deterministic, so runs are comparable
    x_tr2, x_te2, _, _ = _train_test_split(xs, ys, 0.2)
    assert np.array_equal(x_te, x_te2)


def test_converged_run_returns_loss_curve_one_value_per_epoch():
    xs, ys = generate_linear(2.5, 1.0, 2.0, 500)
    metrics, weights, loss, status = train_linear_regression(
        xs, ys, lr=0.01, batch_size=32, epochs=40
    )
    assert status == "converged"
    assert len(loss) == 40
    assert loss[-1] < loss[0]
    assert all(v is not None for v in metrics.values())
    # With Gaussian noise sigma=2 the held-out MSE should sit near sigma^2.
    assert 2.0 < metrics["mse"] < 8.0


def test_train_endpoint_returns_status_and_curve(client):
    ds = client.post(
        "/datasets",
        json={"name": "curve", "slope": 2.0, "intercept": 1.0, "noise": 1.0,
              "n_points": 300},
    ).json()
    body = client.post(
        "/train", json={"dataset_id": ds["id"], "lr": 0.01, "epochs": 25}
    ).json()
    assert body["status"] == "converged"
    assert len(body["loss_history"]) == 25
    assert body["metrics"]["r2"] > 0.9
