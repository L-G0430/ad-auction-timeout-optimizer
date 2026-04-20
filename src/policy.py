"""Policy translation from model outputs to wait times."""

from __future__ import annotations

from typing import Dict, Literal, Tuple

import numpy as np

from .config import POLICY_CFG

Action = Literal["STOP", "WAIT"]

# Discrete policy actions: additional milliseconds after snapshot `time_elapsed_ms` (clipped per auction).
ACTION_DELTA_MS: Dict[str, int] = dict(POLICY_CFG.actions)


def total_wait_for_discrete_action(
    decision_time_ms: int, action_name: str, auction_max_latency_ms: int
) -> int:
    delta = ACTION_DELTA_MS[action_name]
    return int(min(int(decision_time_ms) + int(delta), int(auction_max_latency_ms)))


def clip_wait_time(predicted_wait_ms: float, max_latency_ms: int) -> int:
    return int(max(0, min(max_latency_ms, round(predicted_wait_ms))))


def stop_or_wait(predicted_wait_ms: float, current_elapsed_ms: int) -> Tuple[Action, int]:
    if predicted_wait_ms <= current_elapsed_ms:
        return "STOP", current_elapsed_ms
    return "WAIT", int(round(predicted_wait_ms))


def gains_to_recommended_wait(
    pred_incremental_revenue: np.ndarray,
    decision_time_ms: int,
    gain_horizon_ms: int,
    max_latency_ms: int,
    latency_penalty_per_sec: float,
) -> np.ndarray:
    """
    Map predicted incremental revenue over a fixed horizon to a concrete wait time.

    Wait an additional gain_horizon_ms only if expected revenue gain covers the latency penalty
    for that extra delay (same lambda as in offline optimal-wait simulation).
    """
    extra_s = gain_horizon_ms / 1000.0
    threshold = latency_penalty_per_sec * extra_s
    wait_more = pred_incremental_revenue >= threshold
    extended = np.minimum(decision_time_ms + gain_horizon_ms, max_latency_ms)
    return np.where(wait_more, extended, decision_time_ms).astype(int)
