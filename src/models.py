"""Model training helpers for timeout and Q-value policy learning."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import POLICY_CFG

# Supervised targets / metadata — never pass these as model inputs (legacy regression table).
DROP_FROM_X = frozenset(
    {
        "target_incremental_revenue",
        "optimal_wait_ms",
        "best_revenue_at_optimal_wait",
        "gain_horizon_ms",
    }
)

# Policy Q dataset: labels and bookkeeping.
POLICY_Q_LABEL_COLUMNS = frozenset(
    {"reward", "revenue", "total_wait_ms", "oracle_max_revenue", "bid_opportunity_loss"}
)


def features_from_training_table(df: pd.DataFrame) -> pd.DataFrame:
    """Remove label columns and training-table metadata from the feature matrix."""
    cols = [c for c in DROP_FROM_X if c in df.columns]
    return df.drop(columns=cols)


def features_from_policy_q_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in POLICY_Q_LABEL_COLUMNS if c in df.columns]
    return df.drop(columns=cols)


def build_model_pipeline(categorical_features: List[str], numeric_features: List[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )
    model = RandomForestRegressor(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def train_incremental_revenue_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Regress incremental revenue over a fixed horizon (legacy baseline)."""
    categorical = ["device", "geo"]
    numeric = [c for c in X_train.columns if c not in categorical]
    pipeline = build_model_pipeline(categorical, numeric)
    pipeline.fit(X_train, y_train)
    return pipeline


def train_wait_time_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Backward-compatible alias; prefer `train_incremental_revenue_model`."""
    return train_incremental_revenue_model(X_train, y_train)


def train_q_value_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """
    Q(s, a): regress reward with action as a categorical input (single model, action one-hot inside pipeline).

    Optimizing MSE on reward approximates conditional mean E[R | s, a], which supports greedy argmax_a Q(s,a).
    """
    categorical = ["device", "geo", "action"]
    numeric = [c for c in X_train.columns if c not in categorical]
    pipeline = build_model_pipeline(categorical, numeric)
    pipeline.fit(X_train, y_train)
    return pipeline


def predict_greedy_wait_from_q_model(
    model: Pipeline,
    state_df: pd.DataFrame,
    action_order: Sequence[Tuple[str, int]] | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    For each row in state_df (one auction), predict Q for every discrete action and pick argmax reward.

    Returns (chosen_wait_ms, chosen_q_pred, chosen_action_names).
    """
    if action_order is None:
        action_order = POLICY_CFG.actions

    action_names = [a[0] for a in action_order]
    n_states = len(state_df)
    n_actions = len(action_names)
    base = state_df.reset_index(drop=True)
    blocks = []
    for aname in action_names:
        chunk = base.copy()
        chunk["action"] = aname
        blocks.append(chunk)
    X_all = pd.concat(blocks, axis=0, ignore_index=True)
    q_flat = model.predict(X_all)
    q_mat = q_flat.reshape(n_states, n_actions)
    idx = np.argmax(q_mat, axis=1)
    chosen_actions = [action_names[i] for i in idx]
    deltas = np.array([action_order[i][1] for i in idx], dtype=int)
    decision_ms = base["time_elapsed_ms"].to_numpy(dtype=int)
    caps = base["auction_max_latency_ms"].to_numpy(dtype=int)
    chosen_wait_ms = np.minimum(decision_ms + deltas, caps)
    return chosen_wait_ms.astype(int), q_mat[np.arange(n_states), idx], chosen_actions


def evaluate_regression(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Tuple[float, float]:
    preds = model.predict(X_test)
    mae = float(np.mean(np.abs(preds - y_test)))
    rmse = float(np.sqrt(np.mean((preds - y_test) ** 2)))
    return mae, rmse
