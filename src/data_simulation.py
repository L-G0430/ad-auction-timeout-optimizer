"""Synthetic simulation of streaming DSP bids in ad auctions.

Distributions match the technical specification:
- Arrival times: Log-normal (faster DSPs arrive earlier; heavier tail for slow DSPs).
- Bid amounts:   Pareto (power-law, fat-tailed — reflects real DSP bidding skew).
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import SIM_CFG, SimulationConfig


def _sample_context(rng: np.random.Generator) -> Dict[str, str | int]:
    device = rng.choice(["mobile", "desktop", "tablet"], p=[0.65, 0.3, 0.05])
    geo = rng.choice(["NA", "EU", "APAC", "LATAM"], p=[0.45, 0.22, 0.25, 0.08])
    hour_of_day = int(rng.integers(0, 24))
    return {"device": device, "geo": geo, "hour_of_day": hour_of_day}


def _context_multiplier(device: str, geo: str, hour_of_day: int) -> float:
    device_mult = {"mobile": 0.95, "desktop": 1.1, "tablet": 0.9}[device]
    geo_mult = {"NA": 1.15, "EU": 1.05, "APAC": 0.9, "LATAM": 0.8}[geo]
    hour_mult = 1.15 if 18 <= hour_of_day <= 22 else (0.9 if 1 <= hour_of_day <= 6 else 1.0)
    return device_mult * geo_mult * hour_mult


def _generate_dsp_profiles(max_dsps: int, rng: np.random.Generator) -> pd.DataFrame:
    dsp_ids = np.arange(1, max_dsps + 1)
    aggressiveness = rng.uniform(0.7, 1.3, size=max_dsps)
    speed_preference = rng.uniform(0.0, 1.0, size=max_dsps)
    return pd.DataFrame(
        {
            "DSP_id": dsp_ids,
            "dsp_aggressiveness": aggressiveness,
            "dsp_speed_preference": speed_preference,
        }
    )


def _sample_arrival_time_ms(rng: np.random.Generator, speed: float, max_latency_ms: int) -> float:
    """
    Log-normal arrival time.

    Median ~ max_latency_ms / 3 for a fast DSP (speed=0) and shifts right toward
    max_latency_ms for a slow DSP (speed=1).  sigma=0.8 gives the heavy tail that
    realistic bid-stream data shows.
    """
    median_ms = max_latency_ms * (0.20 + 0.55 * speed)   # 20%–75% of window
    mu = np.log(max(median_ms, 1.0))
    raw = rng.lognormal(mean=mu, sigma=0.8)
    return float(np.clip(raw, 0.0, float(max_latency_ms)))


def _sample_bid_amount(rng: np.random.Generator, aggressiveness: float, context_mult: float) -> float:
    """
    Pareto bid amount (shape α=2.5, finite mean and variance).

    numpy's pareto(a) samples from Lomax / Pareto II starting at 0.
    bid = bid_min + pareto_sample * bid_scale, then scaled by DSP aggressiveness
    and request context.  The resulting distribution is power-law with a fat
    upper tail — matching observed high-value outlier bids in RTB systems.
    """
    pareto_shape = 2.5
    bid_min = 0.30
    bid_scale = 0.50
    base = bid_min + rng.pareto(pareto_shape) * bid_scale
    return float(base * aggressiveness * context_mult)


def generate_auction_data(config: SimulationConfig = SIM_CFG) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return bid stream (log-normal latency, Pareto bids) and DSP profile tables."""
    rng = np.random.default_rng(config.seed)
    dsp_profiles = _generate_dsp_profiles(config.max_dsps, rng)
    rows: List[Dict] = []
    base_timestamp = pd.Timestamp("2026-01-01")

    for request_id in range(1, config.n_requests + 1):
        context = _sample_context(rng)
        context_mult = _context_multiplier(context["device"], context["geo"], context["hour_of_day"])
        timestamp = base_timestamp + pd.Timedelta(seconds=int(request_id))

        n_bidders = int(rng.integers(8, config.max_dsps + 1))
        bidder_ids = rng.choice(np.arange(1, config.max_dsps + 1), size=n_bidders, replace=False)

        for dsp_id in bidder_ids:
            prof = dsp_profiles.iloc[dsp_id - 1]
            speed = float(prof["dsp_speed_preference"])
            aggressiveness = float(prof["dsp_aggressiveness"])

            bid_arrival_time = _sample_arrival_time_ms(rng, speed, config.max_latency_ms)
            bid_amount = _sample_bid_amount(rng, aggressiveness, context_mult)

            rows.append(
                {
                    "request_id": request_id,
                    "timestamp": timestamp,
                    "DSP_id": int(dsp_id),
                    "bid_amount": bid_amount,
                    "bid_arrival_time": bid_arrival_time,
                    "max_latency_ms": config.max_latency_ms,
                    "device": context["device"],
                    "geo": context["geo"],
                    "hour_of_day": context["hour_of_day"],
                }
            )

    bids = pd.DataFrame(rows).sort_values(["request_id", "bid_arrival_time"]).reset_index(drop=True)
    return bids, dsp_profiles


def dataset_metadata(config: SimulationConfig = SIM_CFG) -> Dict[str, int]:
    return asdict(config)
