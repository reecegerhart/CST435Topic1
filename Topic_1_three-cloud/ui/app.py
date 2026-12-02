"""Streamlit UI -- Cloud #1 (deployed on Streamlit Community Cloud).

This is a THIN client:
  * every training job and every prediction is an HTTPS call to the FastAPI
    service (no model code, no torch import here),
  * the ONLY database access is a read-only anon-key query against the `runs`
    table for the 'Run History' tab (no writes, no service-role key).

Configuration comes from st.secrets (see .streamlit/secrets.toml.example):
    API_URL              -> your Render.com base URL
    SUPABASE_URL         -> https://<ref>.supabase.co
    SUPABASE_ANON_KEY    -> the public anon key (safe to ship to the browser)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from supabase import create_client

API_URL = st.secrets["API_URL"].rstrip("/")

st.set_page_config(page_title="Regress-It", page_icon="📈", layout="wide")
st.title("📈 Regress-It — A Live Linear-Regression Service")
st.caption("Streamlit (this UI) → FastAPI (model) → Supabase (data). Three clouds.")


@st.cache_resource
def supabase_anon():
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_ANON_KEY"])


def _error_detail(resp: requests.Response) -> str:
    try:
        return str(resp.json().get("detail", resp.text))
    except Exception:  # noqa: BLE001
        return resp.text


def api_get(path: str):
    r = requests.get(f"{API_URL}{path}", timeout=60)
    r.raise_for_status()
    return r.json()


def api_post(path: str, payload: dict):
    """POST to the API. Raises ``RuntimeError`` with the API's own message."""
    r = requests.post(f"{API_URL}{path}", json=payload, timeout=120)
    if not r.ok:
        raise RuntimeError(f"{r.status_code}: {_error_detail(r)}")
    return r.json()


def fmt(value, digits: int = 3) -> str:
    """Format a metric; diverged runs have no metric (None)."""
    return "—" if value is None else f"{value:.{digits}f}"


concepts, train_tab, predict_tab, history_tab, card_tab = st.tabs(
    ["Concepts", "Train", "Predict", "Run History", "Model Card"]
)

# ---------------------------------------------------------------------------
# Concepts
# ---------------------------------------------------------------------------
with concepts:
    st.header("Gradient Descent & the Chain Rule")

    st.subheader("1. The model and the loss")
    st.markdown(
        r"We fit $\hat y = w x + b$ to $n$ training points $(x_i, y_i)$. Write "
        r"the **residual** of point $i$ as $r_i = \hat y_i - y_i = w x_i + b - y_i$ "
        r"and measure the fit with the mean squared error:"
    )
    st.latex(r"\mathcal{L}(w,b) = \frac{1}{n}\sum_{i=1}^{n} r_i^{2}, \qquad "
             r"r_i = \hat y_i - y_i, \quad \hat y_i = w x_i + b")

    st.subheader("2. Chain-rule derivation of the gradient")
    st.markdown(
        r"$\mathcal{L}$ depends on $w$ only *through* $\hat y_i$ and then $r_i$. "
        r"So the chain rule splits each derivative into three small, easy factors:"
    )
    st.latex(
        r"\frac{\partial \mathcal{L}}{\partial w}"
        r"= \sum_{i=1}^{n}"
        r"\underbrace{\frac{\partial \mathcal{L}}{\partial r_i}}_{2r_i/n}\;"
        r"\underbrace{\frac{\partial r_i}{\partial \hat y_i}}_{1}\;"
        r"\underbrace{\frac{\partial \hat y_i}{\partial w}}_{x_i}"
        r"= \frac{2}{n}\sum_{i=1}^{n} x_i\,r_i"
    )
    st.latex(
        r"\frac{\partial \mathcal{L}}{\partial b}"
        r"= \sum_{i=1}^{n}"
        r"\underbrace{\frac{\partial \mathcal{L}}{\partial r_i}}_{2r_i/n}\;"
        r"\underbrace{\frac{\partial r_i}{\partial \hat y_i}}_{1}\;"
        r"\underbrace{\frac{\partial \hat y_i}{\partial b}}_{1}"
        r"= \frac{2}{n}\sum_{i=1}^{n} r_i"
    )
    st.markdown(
        "This is backpropagation in miniature: the error signal "
        r"$\partial\mathcal{L}/\partial r_i$ starts at the output, is passed "
        "backwards through each operation, and is multiplied by that operation's "
        "local derivative. PyTorch's `loss.backward()` performs exactly these "
        "multiplications automatically."
    )

    st.subheader("3. The update rule")
    st.latex(r"w \leftarrow w - \eta\,\frac{\partial \mathcal{L}}{\partial w}, \qquad "
             r"b \leftarrow b - \eta\,\frac{\partial \mathcal{L}}{\partial b}")
    st.markdown(
        r"Here $\eta$ is the learning rate. The gradient points uphill, so "
        r"stepping against it lowers $\mathcal{L}$ — as long as the step is not "
        "too long. With mini-batch SGD the sums run over a batch of "
        "`batch_size` points instead of all $n$, which gives a noisier but much "
        "cheaper estimate of the same gradient."
    )

    st.subheader("4. Worked example (one update, by hand)")
    st.markdown(
        r"Take two points $(1,3)$ and $(2,5)$, start at $w=0,\ b=0$ and use "
        r"$\eta = 0.1$."
    )
    st.latex(
        r"r_1 = 0-3 = -3,\quad r_2 = 0-5 = -5,\quad "
        r"\mathcal{L} = \tfrac{(-3)^2 + (-5)^2}{2} = 17"
    )
    st.latex(
        r"\frac{\partial \mathcal{L}}{\partial w}"
        r"= \tfrac{2}{2}\big(1\cdot(-3) + 2\cdot(-5)\big) = -13, \qquad "
        r"\frac{\partial \mathcal{L}}{\partial b}"
        r"= \tfrac{2}{2}\big((-3) + (-5)\big) = -8"
    )
    st.latex(
        r"w \leftarrow 0 - 0.1(-13) = 1.3, \qquad b \leftarrow 0 - 0.1(-8) = 0.8"
    )
    st.latex(
        r"r_1 = 2.1-3 = -0.9,\ \ r_2 = 3.4-5 = -1.6 \;\Rightarrow\; "
        r"\mathcal{L} = \tfrac{0.81+2.56}{2} = 1.685"
    )
    st.markdown("One step cut the loss from 17 to 1.685.")

    st.subheader("5. Why the learning rate decides convergence")
    st.markdown(
        r"$\mathcal{L}$ is a quadratic bowl. Its curvature along $w$ is "
        r"$\partial^2\mathcal{L}/\partial w^2 = 2\,\overline{x^2}$ and along $b$ "
        r"is $2$, where $\overline{x^2}=\frac1n\sum x_i^2$. A gradient step "
        r"therefore multiplies the remaining error in each parameter by a "
        r"constant factor each step:"
    )
    st.latex(r"e_w \leftarrow \left(1 - 2\eta\,\overline{x^2}\right) e_w, \qquad "
             r"e_b \leftarrow \left(1 - 2\eta\right) e_b")
    st.markdown(
        r"Convergence needs both factors to have magnitude below 1, i.e. "
        r"$0 < \eta < 1/\overline{x^2}$. For the default data "
        r"($x \sim U(-10,10)$, so $\overline{x^2}\approx 33$) the limit is "
        r"$\eta \lesssim 0.03$:"
    )
    st.table(
        pd.DataFrame(
            {
                "Learning rate η": ["0.01", "0.0001", "1.5"],
                "Slope factor 1−2η·mean(x²)": ["≈ 0.34", "≈ 0.993", "≈ −98"],
                "What happens": [
                    "Converges: error shrinks every step",
                    "Converges, but very slowly — the intercept barely moves "
                    "in a 100-epoch run",
                    "Diverges: error is multiplied by ~−98 each step "
                    "and overflows to NaN/inf",
                ],
            }
        )
    )
    st.caption(
        "Factors assume the default dataset (x uniform on [−10, 10]). "
        "Mini-batch noise perturbs the path but not this stability limit."
    )

    st.subheader("6. Reading the held-out metrics")
    st.markdown(
        r"""
All three are computed on the **20% of points the model never trained on**.

* **MSE** $=\frac1m\sum r_i^2$ — squares each miss, so a few large errors
  dominate. It is the quantity the model minimizes, and its gradient
  ($2r_i$) grows with the error, which is why gradient descent takes big
  steps when far away and small steps near the optimum. Units are y².
  Prefer it when large errors are disproportionately costly.
* **MAE** $=\frac1m\sum |r_i|$ — the average miss, in the units of y, and
  far less swayed by outliers. Prefer it when you need to explain error to a
  non-technical reader or the data has outliers. Trained directly, its gradient
  has constant size ($\pm1$), so steps do not shrink near the optimum.
* **R²** $=1-\frac{\sum r_i^2}{\sum (y_i-\bar y)^2}$ — the share of variance
  explained versus always predicting the mean. It is unitless, so it
  compares across datasets, but it says nothing about the size of the error
  in real units and can be negative on held-out data.
* **Sanity check:** with Gaussian noise of standard deviation σ, a perfect
  line has MSE ≈ σ² and MAE ≈ 0.8σ. With the default σ = 2 that is
  MSE ≈ 4 and MAE ≈ 1.6. If MSE is far above MAE², suspect outliers or a
  badly fit model.
"""
    )

# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
with train_tab:
    st.header("Train a model")

    with st.expander("1) Create a synthetic dataset", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        name = c1.text_input("Name", value="demo")
        slope = c2.number_input("True slope", value=2.5)
        intercept = c3.number_input("True intercept", value=1.0)
        noise = c4.number_input("Noise (std)", value=2.0, min_value=0.0)
        n_points = st.slider("Number of points", 100, 5000, 500, step=100)
        if st.button("Create dataset"):
            try:
                ds = api_post(
                    "/datasets",
                    {
                        "name": name,
                        "slope": slope,
                        "intercept": intercept,
                        "noise": noise,
                        "n_points": n_points,
                    },
                )
                st.session_state["dataset_id"] = ds["id"]
                st.success(f"Created dataset id={ds['id']}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not create dataset: {exc}")

    st.subheader("2) Train")
    dataset_id = st.number_input(
        "dataset_id", value=int(st.session_state.get("dataset_id", 1)), step=1
    )
    c1, c2, c3 = st.columns(3)
    lr = c1.number_input(
        "Learning rate (0 < η ≤ 10)",
        value=0.01,
        min_value=0.000001,
        max_value=10.0,
        format="%.6f",
        help="Try 0.01 (converges), 0.0001 (slow) and 1.5 (diverges).",
    )
    batch_size = c2.number_input("Batch size", value=32, min_value=1, step=1)
    epochs = c3.number_input("Epochs", value=100, min_value=1, max_value=5000, step=10)

    if st.button("Run training", type="primary"):
        try:
            with st.spinner("Training on the FastAPI service..."):
                resp = api_post(
                    "/train",
                    {
                        "dataset_id": int(dataset_id),
                        "lr": float(lr),
                        "batch_size": int(batch_size),
                        "epochs": int(epochs),
                    },
                )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Training request failed: {exc}")
        else:
            st.session_state["last_run_id"] = resp["run_id"]
            m = resp["metrics"]
            if resp["status"] == "diverged":
                st.error(
                    f"Run {resp['run_id']} **diverged**: the loss stopped being a "
                    "finite number, so there are no held-out metrics to report. "
                    "The learning rate is too large — try a smaller value. "
                    "The run was still saved to Run History."
                )
            else:
                st.success(f"Run {resp['run_id']} converged.")
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Held-out MSE", fmt(m["mse"]), help="Mean squared error (y² units).")
            mc2.metric("Held-out MAE", fmt(m["mae"]), help="Mean absolute error (y units).")
            mc3.metric("Held-out R²", fmt(m["r2"]), help="Share of variance explained.")

            if resp["loss_history"]:
                st.markdown("**Training loss per epoch**")
                st.line_chart(
                    pd.DataFrame(
                        {"Training MSE": resp["loss_history"]},
                        index=pd.RangeIndex(1, len(resp["loss_history"]) + 1, name="Epoch"),
                    )
                )
            if resp["weights"]:
                w = resp["weights"]
                st.markdown(
                    f"Fitted line: **y = {w['slope']:.3f}·x + {w['intercept']:.3f}**"
                )

# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
with predict_tab:
    st.header("Predict")
    run_id = st.number_input(
        "run_id", value=int(st.session_state.get("last_run_id", 1)), step=1
    )
    x = st.number_input("x", value=3.0)
    if st.button("Predict"):
        try:
            resp = api_post("/predict", {"run_id": int(run_id), "x": float(x)})
            st.metric(f"ŷ for x={resp['x']}", f"{resp['yhat']:.4f}")
            st.caption("This prediction was logged to Supabase by the API.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")

# ---------------------------------------------------------------------------
# Run History  (read-only anon-key query against Supabase)
# ---------------------------------------------------------------------------
HISTORY_COLUMNS = {
    "id": "Run ID",
    "dataset_id": "Dataset ID",
    "lr": "Learning rate",
    "batch_size": "Batch size",
    "epochs": "Epochs",
    "status": "Status",
    "mse": "Held-out MSE",
    "mae": "Held-out MAE",
    "r2": "Held-out R²",
    "created_at": "Created at",
}

with history_tab:
    st.header("Run History")
    st.caption(
        "Read directly from Supabase with the read-only anon key — no API call. "
        "Diverged runs have no metrics (shown blank)."
    )
    try:
        rows = (
            supabase_anon()
            .table("runs")
            .select(",".join(HISTORY_COLUMNS))
            .order("created_at", desc=True)
            .limit(200)
            .execute()
            .data
        )
    except Exception as exc:  # noqa: BLE001
        rows = None
        st.error(f"Could not read runs: {exc}")

    if rows is not None:
        if not rows:
            st.info("No runs yet. Train a model on the Train tab.")
        else:
            df = pd.DataFrame(rows).rename(columns=HISTORY_COLUMNS)
            f1, f2, f3, f4 = st.columns([2, 2, 2, 1])
            statuses = f1.multiselect(
                "Filter by status",
                sorted(df["Status"].dropna().unique()),
                default=sorted(df["Status"].dropna().unique()),
            )
            lr_choices = sorted(df["Learning rate"].unique())
            lrs = f2.multiselect("Filter by learning rate", lr_choices, default=lr_choices)
            sort_col = f3.selectbox(
                "Sort by", list(HISTORY_COLUMNS.values()), index=len(HISTORY_COLUMNS) - 1
            )
            ascending = f4.checkbox("Ascending", value=False)

            view = df[df["Status"].isin(statuses) & df["Learning rate"].isin(lrs)]
            view = view.sort_values(sort_col, ascending=ascending, na_position="last")
            st.dataframe(view, use_container_width=True, hide_index=True)
            st.caption(f"Showing {len(view)} of {len(df)} most recent runs.")

# ---------------------------------------------------------------------------
# Model Card  (rendered from a markdown file in the repo)
# ---------------------------------------------------------------------------
with card_tab:
    st.header("Model Card")

    MODEL_CARD = Path(__file__).resolve().parent.parent / "MODEL_CARD.md"

    try:
        with open(MODEL_CARD, "r", encoding="utf-8") as fh:
            st.markdown(fh.read())
    except FileNotFoundError:
        st.warning("MODEL_CARD.md not found.")
