"""Failure-path tests: bad input, missing rows, and honest divergence handling."""
from __future__ import annotations

import math

import pytest

from api.training import train_linear_regression, validate_hyperparameters
from shared.data import generate_linear


def _make_dataset(client, n_points=500):
    return client.post(
        "/datasets",
        json={"name": "fp", "slope": 2.5, "intercept": 1.0, "noise": 2.0,
              "n_points": n_points},
    ).json()


# --- missing rows ----------------------------------------------------------
def test_train_unknown_dataset_is_404(client):
    resp = client.post("/train", json={"dataset_id": 9999})
    assert resp.status_code == 404


def test_get_unknown_run_is_404(client):
    assert client.get("/runs/9999").status_code == 404


def test_predict_unknown_run_is_404(client):
    resp = client.post("/predict", json={"run_id": 9999, "x": 1.0})
    assert resp.status_code == 404


# --- hyperparameter validation (API layer) ---------------------------------
@pytest.mark.parametrize(
    "bad",
    [
        {"lr": 0},
        {"lr": -0.1},
        {"lr": 11},
        {"batch_size": 0},
        {"epochs": 0},
        {"epochs": 5001},
        {"test_size": 0.0},
        {"test_size": 0.9},
    ],
)
def test_train_rejects_invalid_hyperparameters(client, bad):
    ds = _make_dataset(client)
    resp = client.post("/train", json={"dataset_id": ds["id"], **bad})
    assert resp.status_code == 422


# --- hyperparameter validation (training function) -------------------------
def test_training_function_validates_directly():
    xs, ys = generate_linear(2.0, 1.0, 1.0, 100)
    with pytest.raises(ValueError):
        train_linear_regression(xs, ys, lr=0.0, batch_size=32, epochs=10)
    with pytest.raises(ValueError):
        train_linear_regression(xs, ys, lr=0.01, batch_size=0, epochs=10)
    with pytest.raises(ValueError):
        train_linear_regression(xs, ys, lr=0.01, batch_size=32, epochs=0)


def test_too_few_points_to_split_is_rejected():
    with pytest.raises(ValueError):
        validate_hyperparameters(
            lr=0.01, batch_size=4, epochs=10, test_size=0.2, n_points=3
        )


# --- divergence ------------------------------------------------------------
def test_divergent_lr_reports_diverged_not_a_fake_number():
    xs, ys = generate_linear(2.5, 1.0, 2.0, 500)
    metrics, weights, loss, status = train_linear_regression(
        xs, ys, lr=1.5, batch_size=32, epochs=100
    )
    assert status == "diverged"
    assert metrics == {"mse": None, "mae": None, "r2": None}
    assert weights == {}
    # No sentinel anywhere: every recorded loss is a real, finite measurement
    # (and none is the old 1,000,000 stand-in value).
    assert all(math.isfinite(v) and v != 1_000_000.0 for v in loss)


def test_divergent_run_is_persisted_and_flagged(client):
    ds = _make_dataset(client)
    resp = client.post("/train", json={"dataset_id": ds["id"], "lr": 1.5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "diverged"
    assert body["metrics"] == {"mse": None, "mae": None, "r2": None}

    stored = client.get(f"/runs/{body['run_id']}").json()
    assert stored["status"] == "diverged"
    assert stored["r2"] is None
    assert stored["r2"] != 1_000_000

    listed = client.get("/runs").json()
    assert any(r["id"] == body["run_id"] and r["status"] == "diverged" for r in listed)


def test_predict_on_diverged_run_is_409(client):
    ds = _make_dataset(client)
    run_id = client.post("/train", json={"dataset_id": ds["id"], "lr": 1.5}).json()[
        "run_id"
    ]
    resp = client.post("/predict", json={"run_id": run_id, "x": 1.0})
    assert resp.status_code == 409
