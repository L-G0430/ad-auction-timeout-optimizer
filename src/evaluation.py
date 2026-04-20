"""Policy simulation and baseline comparisons."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .config import EVAL_CFG, OBJECTIVE_CFG, SIM_CFG
from .features import compute_net_policy_score
from .policy import clip_wait_time


def realized_revenue_at_wait(auction: pd.DataFrame, wait_ms: int) -> float:
    visible = auction[auction["bid_arrival_time"] <= wait_ms]
    if visible.empty:
        return 0.0
    return float(visible["bid_amount"].max())


def evaluate_policies(
    bids: pd.DataFrame,
    features_df: pd.DataFrame,
    learned_strategies: Dict[str, np.ndarray],
    fixed_timeout_ms: int | None = None,
    max_latency_ms: int | None = None,
    latency_penalty_per_sec: float | None = None,
    bid_opportunity_loss_weight: float | None = None,
) -> pd.DataFrame:
    """
    Compare multiple policies on the same auctions. Each array in learned_strategies must align row-for-row
    with features_df (same length, same order).
    """
    if latency_penalty_per_sec is None:
        latency_penalty_per_sec = OBJECTIVE_CFG.latency_penalty_per_sec
    if bid_opportunity_loss_weight is None:
        bid_opportunity_loss_weight = OBJECTIVE_CFG.bid_opportunity_loss_weight
    if fixed_timeout_ms is None:
        fixed_timeout_ms = EVAL_CFG.fixed_timeout_ms
    if max_latency_ms is None:
        max_latency_ms = SIM_CFG.max_latency_ms

    n = len(features_df)
    rid = features_df["request_id"].to_numpy()
    caps = features_df["auction_max_latency_ms"].to_numpy(dtype=int)

    strategies: Dict[str, np.ndarray] = {**learned_strategies}
    strategies["stop_at_snapshot"] = features_df["time_elapsed_ms"].to_numpy(dtype=int)
    strategies["fixed_timeout_2s"] = np.minimum(np.full(n, fixed_timeout_ms, dtype=int), caps)
    strategies["wait_for_all"] = caps.copy()

    rows = []
    for strat_name, waits in strategies.items():
        pred_map = {int(r): int(w) for r, w in zip(rid, waits)}
        for request_id, auction in bids.groupby("request_id"):
            if int(request_id) not in pred_map:
                continue
            cap = int(auction["max_latency_ms"].iloc[0]) if "max_latency_ms" in auction.columns else max_latency_ms
            oracle_max = realized_revenue_at_wait(auction, cap)
            w_raw = pred_map[int(request_id)]
            w_global = clip_wait_time(float(w_raw), max_latency_ms=max_latency_ms)
            w = int(max(0, min(w_global, cap)))
            rev = realized_revenue_at_wait(auction, w)
            bid_loss = max(0.0, oracle_max - rev)
            reward = compute_net_policy_score(
                rev, w, oracle_max, latency_penalty_per_sec, bid_opportunity_loss_weight
            )
            rows.append(
                {
                    "request_id": int(request_id),
                    "strategy": strat_name,
                    "wait_ms": w,
                    "revenue": rev,
                    "oracle_max_revenue": oracle_max,
                    "bid_opportunity_loss": bid_loss,
                    "reward": reward,
                }
            )

    return pd.DataFrame(rows)


def evaluate_policy(
    bids: pd.DataFrame,
    features_df: pd.DataFrame,
    predicted_waits: np.ndarray,
    fixed_timeout_ms: int | None = None,
    immediate_timeout_ms: int = 300,
    max_latency_ms: int | None = None,
) -> pd.DataFrame:
    """Backward-compatible single-strategy evaluation (name: model_policy). immediate_timeout_ms ignored; use evaluate_policies."""
    _ = immediate_timeout_ms
    return evaluate_policies(
        bids=bids,
        features_df=features_df,
        learned_strategies={"model_policy": predicted_waits},
        fixed_timeout_ms=fixed_timeout_ms,
        max_latency_ms=max_latency_ms,
    )


def summarize_policy_results(results: pd.DataFrame) -> pd.DataFrame:
    gb = results.groupby("strategy", as_index=False)
    if "bid_opportunity_loss" in results.columns:
        summary = gb.agg(
            total_revenue=("revenue", "sum"),
            avg_revenue=("revenue", "mean"),
            total_reward=("reward", "sum"),
            avg_reward=("reward", "mean"),
            avg_latency_ms=("wait_ms", "mean"),
            total_bid_opportunity_loss=("bid_opportunity_loss", "sum"),
            avg_bid_opportunity_loss=("bid_opportunity_loss", "mean"),
        )
    else:
        summary = gb.agg(
            total_revenue=("revenue", "sum"),
            avg_revenue=("revenue", "mean"),
            total_reward=("reward", "sum"),
            avg_reward=("reward", "mean"),
            avg_latency_ms=("wait_ms", "mean"),
        )
    return summary.sort_values("total_reward", ascending=False)
