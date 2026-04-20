"""Feature and target generation for timeout optimization."""

from __future__ import annotations

from typing import Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd

from .config import OBJECTIVE_CFG, POLICY_CFG, SIM_CFG


def compute_dsp_historical_aggressiveness(bids: pd.DataFrame) -> pd.DataFrame:
    return (
        bids.groupby("DSP_id", as_index=False)["bid_amount"]
        .mean()
        .rename(columns={"bid_amount": "dsp_hist_mean_bid"})
    )


def compute_dsp_avg_arrival_time(bids: pd.DataFrame) -> pd.DataFrame:
    """Per-DSP mean arrival time over the full bid stream (offline aggregate, not future within auction)."""
    return (
        bids.groupby("DSP_id", as_index=False)["bid_arrival_time"]
        .mean()
        .rename(columns={"bid_arrival_time": "dsp_avg_arrival_time"})
    )


def _best_bid_by_wait(auction: pd.DataFrame, wait_ms: int) -> float:
    visible = auction[auction["bid_arrival_time"] <= wait_ms]
    if visible.empty:
        return 0.0
    return float(visible["bid_amount"].max())


def compute_net_policy_score(
    revenue: float,
    wait_ms: int,
    oracle_max_revenue: float,
    latency_penalty_per_sec: float,
    bid_loss_weight: float,
) -> float:
    """
    Scalar objective for offline policy learning: revenue minus time cost minus weighted bid opportunity loss.

    bid_opportunity_loss = max(0, oracle_max_revenue - revenue) is revenue left on the table by closing too early
    relative to what was achievable before the auction's latency cap (all bids with arrival <= cap).
    """
    latency_cost = latency_penalty_per_sec * (float(wait_ms) / 1000.0)
    bid_loss = max(0.0, float(oracle_max_revenue) - float(revenue))
    return float(float(revenue) - latency_cost - float(bid_loss_weight) * bid_loss)


def compute_reward_for_wait(
    revenue: float,
    wait_ms: int,
    latency_penalty_per_sec: float,
    oracle_max_revenue: float | None = None,
    bid_loss_weight: float | None = None,
) -> float:
    """Backward-compatible name; includes bid opportunity loss when oracle and weight are provided."""
    if oracle_max_revenue is None:
        oracle_max_revenue = revenue
    if bid_loss_weight is None:
        bid_loss_weight = 0.0
    return compute_net_policy_score(
        revenue, wait_ms, oracle_max_revenue, latency_penalty_per_sec, bid_loss_weight
    )


def compute_optimal_wait_for_auction(auction: pd.DataFrame, step_ms: int, max_latency_ms: int) -> Dict[str, float]:
    waits = np.arange(0, max_latency_ms + step_ms, step_ms)
    best_score = -1e18
    best_wait = 0
    best_revenue = 0.0

    latency_penalty_per_sec = OBJECTIVE_CFG.latency_penalty_per_sec
    bid_w = OBJECTIVE_CFG.bid_opportunity_loss_weight
    oracle_max = _best_bid_by_wait(auction, int(max_latency_ms))

    for w in waits:
        revenue = _best_bid_by_wait(auction, int(w))
        score = compute_net_policy_score(
            revenue, int(w), oracle_max, latency_penalty_per_sec, bid_w
        )
        if score > best_score:
            best_score = score
            best_wait = int(w)
            best_revenue = revenue

    return {
        "optimal_wait_ms": best_wait,
        "objective_score": best_score,
        "best_revenue_at_optimal_wait": best_revenue,
    }


def _simple_causal_features(
    visible: pd.DataFrame,
    decision_time_ms: int,
    auction_max_latency_ms: float,
) -> Dict[str, float]:
    """Small causal feature set from bids with bid_arrival_time <= decision_time_ms only."""
    t = visible["bid_arrival_time"].to_numpy(dtype=np.float64)
    b = visible["bid_amount"].to_numpy(dtype=np.float64)
    n = int(t.shape[0])
    if n == 0:
        raise ValueError("visible must be non-empty")

    order = np.argsort(t, kind="mergesort")
    t = t[order]
    b = b[order]

    ml = max(float(auction_max_latency_ms), 1.0)
    current_max_bid = float(np.max(b))
    mean_bid = float(np.mean(b))
    std_bid = float(np.std(b, ddof=0)) if n > 1 else 0.0
    time_since_last_bid_ms = float(max(decision_time_ms - t[-1], 0.0))
    remaining_ms_to_cap = float(ml - float(decision_time_ms))
    bids_per_ms = n / max(float(decision_time_ms), 1.0)
    bid_headroom_vs_mean = max(0.0, current_max_bid - mean_bid)
    normalized_time_in_auction = float(decision_time_ms) / ml
    return {
        "time_since_last_bid_ms": time_since_last_bid_ms,
        "remaining_ms_to_cap": remaining_ms_to_cap,
        "bids_per_ms": float(bids_per_ms),
        "bid_headroom_vs_mean": float(bid_headroom_vs_mean),
        "bid_std_so_far": float(std_bid),
        "normalized_time_in_auction": float(normalized_time_in_auction),
    }


def _dsp_behavior_features(
    top_dsp_hist_mean_bid: float,
    top_dsp_speed_preference: float,
    hist_min: float,
    hist_max: float,
) -> Dict[str, float]:
    denom = hist_max - hist_min + 1e-9
    if not np.isfinite(top_dsp_hist_mean_bid) or np.isnan(top_dsp_hist_mean_bid):
        aggressiveness = 0.5
    else:
        aggressiveness = float(np.clip((top_dsp_hist_mean_bid - hist_min) / denom, 0.0, 1.0))
    if not np.isfinite(top_dsp_speed_preference) or np.isnan(top_dsp_speed_preference):
        speed_proxy = 0.5
    else:
        speed_proxy = float(np.clip(1.0 - top_dsp_speed_preference, 0.0, 1.0))
    return {
        "dsp_bid_aggressiveness_index": aggressiveness,
        "dsp_response_speed_proxy": speed_proxy,
    }


def _prepare_dsp_profile(bids: pd.DataFrame, dsp_profiles: pd.DataFrame) -> Tuple[pd.DataFrame, float, float, float]:
    hist = compute_dsp_historical_aggressiveness(bids)
    arr = compute_dsp_avg_arrival_time(bids)
    dsp_profile = dsp_profiles.merge(hist, on="DSP_id", how="left").merge(arr, on="DSP_id", how="left")
    arr_med = dsp_profile["dsp_avg_arrival_time"].median()
    dsp_profile["dsp_avg_arrival_time"] = dsp_profile["dsp_avg_arrival_time"].fillna(
        arr_med if np.isfinite(arr_med) else 0.0
    )
    hist_series = dsp_profile["dsp_hist_mean_bid"].replace([np.inf, -np.inf], np.nan).dropna()
    hist_min = float(hist_series.min()) if len(hist_series) else 0.0
    hist_max = float(hist_series.max()) if len(hist_series) else 1.0
    hist_fallback = float(hist_series.mean()) if len(hist_series) else 0.0
    return dsp_profile, hist_min, hist_max, hist_fallback


def iter_auction_snapshots(
    bids: pd.DataFrame,
    dsp_profiles: pd.DataFrame,
    decision_time_ms: int = 300,
    max_latency_ms: int | None = None,
) -> Iterator[Tuple[int, Dict, pd.DataFrame, int]]:
    """
    Yield (request_id, state_dict, full_auction_df, auction_cap_ms) for each auction with visible bids at decision_time_ms.

    state_dict is causal (only information available at decision_time_ms). Full auction is yielded only for label simulation.
    """
    if max_latency_ms is None:
        max_latency_ms = SIM_CFG.max_latency_ms

    dsp_profile, hist_min, hist_max, hist_fallback = _prepare_dsp_profile(bids, dsp_profiles)

    for request_id, auction in bids.groupby("request_id"):
        auction = auction.sort_values("bid_arrival_time")
        visible = auction[auction["bid_arrival_time"] <= decision_time_ms]
        if visible.empty:
            continue

        max_row = visible.loc[visible["bid_amount"].idxmax()]
        n_bids_so_far = int(visible.shape[0])
        current_max_bid = float(visible["bid_amount"].max())
        mean_early_bid = float(visible["bid_amount"].mean())
        std_early_bid = float(visible["bid_amount"].std(ddof=0))
        if np.isnan(std_early_bid):
            std_early_bid = 0.0
        top_dsp_id = int(max_row["DSP_id"])
        row_prof = dsp_profile.loc[dsp_profile["DSP_id"] == top_dsp_id].iloc[0]
        top_dsp_hist = row_prof["dsp_hist_mean_bid"]
        top_dsp_speed = row_prof["dsp_speed_preference"]
        try:
            top_dsp_hist = float(top_dsp_hist)
        except (TypeError, ValueError):
            top_dsp_hist = float("nan")
        try:
            top_dsp_speed = float(top_dsp_speed)
        except (TypeError, ValueError):
            top_dsp_speed = float("nan")

        if not np.isfinite(top_dsp_hist):
            top_dsp_hist = hist_fallback
        if not np.isfinite(top_dsp_speed):
            spd = dsp_profile["dsp_speed_preference"].median()
            top_dsp_speed = float(spd) if np.isfinite(spd) else 0.5

        auction_cap = int(visible["max_latency_ms"].iloc[0]) if "max_latency_ms" in visible.columns else int(
            max_latency_ms
        )
        simple = _simple_causal_features(visible, decision_time_ms, float(auction_cap))
        dsp_beh = _dsp_behavior_features(top_dsp_hist, top_dsp_speed, hist_min, hist_max)

        state = {
            "request_id": int(request_id),
            "device": visible["device"].iloc[0],
            "geo": visible["geo"].iloc[0],
            "hour_of_day": int(visible["hour_of_day"].iloc[0]),
            "time_elapsed_ms": int(decision_time_ms),
            "auction_max_latency_ms": int(auction_cap),
            "n_bids_so_far": n_bids_so_far,
            "current_max_bid": current_max_bid,
            "mean_early_bid": mean_early_bid,
            "std_early_bid": std_early_bid,
            "top_dsp_id": top_dsp_id,
            "top_dsp_hist_mean_bid": top_dsp_hist,
            "top_dsp_speed_preference": top_dsp_speed,
            **simple,
            **dsp_beh,
        }
        yield int(request_id), state, auction, auction_cap


def build_auction_state_table(
    bids: pd.DataFrame,
    dsp_profiles: pd.DataFrame,
    decision_time_ms: int = 300,
    max_latency_ms: int | None = None,
) -> pd.DataFrame:
    """One causal state row per auction (for Q(s,a) inference)."""
    rows = [dict(s) for _, s, _, _ in iter_auction_snapshots(bids, dsp_profiles, decision_time_ms, max_latency_ms)]
    return pd.DataFrame(rows)


def build_policy_q_dataset(
    bids: pd.DataFrame,
    dsp_profiles: pd.DataFrame,
    decision_time_ms: int = 300,
    max_latency_ms: int | None = None,
    latency_penalty_per_sec: float | None = None,
    bid_opportunity_loss_weight: float | None = None,
) -> pd.DataFrame:
    """
    Build (state, action) -> reward dataset. Labels use full auction to simulate revenue at each action's wait time;
    state features remain causal at decision_time_ms.
    """
    if latency_penalty_per_sec is None:
        latency_penalty_per_sec = OBJECTIVE_CFG.latency_penalty_per_sec
    if bid_opportunity_loss_weight is None:
        bid_opportunity_loss_weight = OBJECTIVE_CFG.bid_opportunity_loss_weight
    if max_latency_ms is None:
        max_latency_ms = SIM_CFG.max_latency_ms

    rows: List[Dict] = []
    for request_id, state, auction, auction_cap in iter_auction_snapshots(
        bids, dsp_profiles, decision_time_ms, max_latency_ms
    ):
        oracle_max_revenue = _best_bid_by_wait(auction, int(auction_cap))
        base_ms = int(state["time_elapsed_ms"])
        for action_name, delta_ms in POLICY_CFG.actions:
            total_wait_ms = int(min(base_ms + int(delta_ms), int(auction_cap)))
            revenue = _best_bid_by_wait(auction, total_wait_ms)
            bid_opportunity_loss = max(0.0, float(oracle_max_revenue) - float(revenue))
            reward = compute_net_policy_score(
                revenue,
                total_wait_ms,
                oracle_max_revenue,
                latency_penalty_per_sec,
                bid_opportunity_loss_weight,
            )
            rows.append(
                {
                    **state,
                    "action": action_name,
                    "reward": reward,
                    "revenue": revenue,
                    "total_wait_ms": total_wait_ms,
                    "oracle_max_revenue": float(oracle_max_revenue),
                    "bid_opportunity_loss": float(bid_opportunity_loss),
                }
            )
    return pd.DataFrame(rows)


def build_training_table(
    bids: pd.DataFrame,
    dsp_profiles: pd.DataFrame,
    decision_time_ms: int = 300,
    step_ms: int | None = None,
    max_latency_ms: int | None = None,
    gain_horizon_ms: int | None = None,
) -> pd.DataFrame:
    if gain_horizon_ms is None:
        gain_horizon_ms = OBJECTIVE_CFG.gain_horizon_ms
    if max_latency_ms is None:
        max_latency_ms = SIM_CFG.max_latency_ms
    if step_ms is None:
        step_ms = SIM_CFG.decision_step_ms

    feature_rows: List[Dict] = []

    for request_id, state, auction, auction_cap in iter_auction_snapshots(
        bids, dsp_profiles, decision_time_ms, max_latency_ms
    ):
        optimal = compute_optimal_wait_for_auction(auction, step_ms=step_ms, max_latency_ms=int(auction_cap))
        current_max_bid = float(state["current_max_bid"])
        wait_until = int(min(decision_time_ms + gain_horizon_ms, auction_cap))
        revenue_after_horizon = _best_bid_by_wait(auction, wait_until)
        target_incremental_revenue = float(revenue_after_horizon - current_max_bid)

        feature_rows.append(
            {
                **state,
                "target_incremental_revenue": target_incremental_revenue,
                "gain_horizon_ms": int(gain_horizon_ms),
                "optimal_wait_ms": int(optimal["optimal_wait_ms"]),
                "best_revenue_at_optimal_wait": float(optimal["best_revenue_at_optimal_wait"]),
            }
        )

    return pd.DataFrame(feature_rows)
