"""Gymnasium environment for Ad Auction timeout optimization.

At every discrete time step the agent decides:
    - 0 = WAIT     → advance one step, reward = 0
    - 1 = CONCLUDE → close the auction, collect reward

Reward at conclusion:
    revenue = winning_bid − time_penalty_per_ms × time_elapsed_ms

This directly implements the spec:
    Revenue = Winning Bid − (Time_Penalty × Total_Time)

The bid opportunity loss from the feedback is encoded naturally:
closing early (action=1 when high bids are still incoming) yields
lower winning_bid, hence lower reward — the agent learns the
revenue-vs-latency balance without an explicit penalty term.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import RL_CFG, RLConfig


class AdAuctionEnv(gym.Env):
    """
    Single-auction Gymnasium environment.

    One episode = one auction with 30 DSPs (configurable).
    Each step covers `step_ms` milliseconds of wall-clock auction time.

    Observation (8 floats, all in [0, 1]):
        0  time_elapsed_norm       time_elapsed_ms / max_latency_ms
        1  n_bids_norm             bids arrived so far / n_dsps
        2  max_bid_norm            current max bid / bid_norm_scale
        3  mean_bid_norm           mean bid so far / bid_norm_scale
        4  bid_std_norm            bid std so far / bid_norm_scale
        5  time_remaining_norm     (max_latency - time_elapsed) / max_latency
        6  arrival_rate_norm       bids arrived THIS step / n_dsps
        7  fill_rate               n_bids so far / max possible (n_dsps)

    Action space:
        Discrete(2)  —  0=WAIT, 1=CONCLUDE

    Reward:
        0.0 at every WAIT step.
        revenue = max_bid − time_penalty_per_ms × time_elapsed_ms  at CONCLUDE.
        (Negative if time_penalty exceeds max bid — very rare with default params.)
    """

    metadata: Dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        cfg: RLConfig = RL_CFG,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_dsps = cfg.n_dsps
        self.max_latency_ms = cfg.max_latency_ms
        self.step_ms = cfg.step_ms
        self.time_penalty_per_ms = cfg.time_penalty_per_ms

        # Normalisation scale for bid features (95th-pct Pareto estimate)
        self._bid_norm_scale: float = (
            cfg.bid_min + (cfg.bid_scale * 10.0)
        )

        # Pre-compute log-normal median for arrival times
        self._ln_median_base = np.log(max(cfg.max_latency_ms * 0.20, 1.0))
        self._ln_median_slow = np.log(max(cfg.max_latency_ms * 0.75, 1.0))

        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(8,), dtype=np.float32
        )

        self._rng = np.random.default_rng(seed)

        # Episode state (populated in reset)
        self._arrival_times_ms: np.ndarray = np.empty(0)
        self._bid_amounts: np.ndarray = np.empty(0)
        self._current_time_ms: int = 0
        self._n_bids_prev_step: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sample_auction(self) -> None:
        """Generate one auction using Pareto bids + log-normal arrivals."""
        cfg = self.cfg

        # Pareto bid amounts: bid = bid_min + Pareto(shape) * bid_scale
        pareto = self._rng.pareto(cfg.bid_pareto_shape, size=self.n_dsps)
        self._bid_amounts = cfg.bid_min + pareto * cfg.bid_scale

        # Log-normal arrival times: fast DSPs ≈ 20% into window, slow ≈ 75%
        speed = self._rng.uniform(0.0, 1.0, size=self.n_dsps)
        ln_median = self._ln_median_base + speed * (
            self._ln_median_slow - self._ln_median_base
        )
        raw = self._rng.lognormal(mean=ln_median, sigma=cfg.arrival_lognormal_sigma)
        self._arrival_times_ms = np.clip(raw, 0.0, float(self.max_latency_ms))

    def _visible_mask(self) -> np.ndarray:
        return self._arrival_times_ms <= self._current_time_ms

    def _observation(self) -> np.ndarray:
        mask = self._visible_mask()
        n_arrived = int(mask.sum())
        bids = self._bid_amounts[mask]

        max_bid = float(bids.max()) if n_arrived > 0 else 0.0
        mean_bid = float(bids.mean()) if n_arrived > 0 else 0.0
        bid_std = float(bids.std()) if n_arrived > 1 else 0.0

        bids_this_step = max(n_arrived - self._n_bids_prev_step, 0)
        ml = float(self.max_latency_ms)
        s = self._bid_norm_scale

        return np.array(
            [
                self._current_time_ms / ml,
                n_arrived / self.n_dsps,
                min(max_bid / s, 1.0),
                min(mean_bid / s, 1.0),
                min(bid_std / s, 1.0),
                (ml - self._current_time_ms) / ml,
                bids_this_step / self.n_dsps,
                n_arrived / self.n_dsps,
            ],
            dtype=np.float32,
        )

    def _conclude_reward(self) -> Tuple[float, float]:
        """Return (reward, winning_bid)."""
        mask = self._visible_mask()
        winning_bid = float(self._bid_amounts[mask].max()) if mask.any() else 0.0
        revenue = winning_bid - self.time_penalty_per_ms * self._current_time_ms
        return revenue, winning_bid

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._sample_auction()
        self._current_time_ms = 0
        self._n_bids_prev_step = 0
        obs = self._observation()
        return obs, {}

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        # Auto-conclude if already at cap
        at_cap = self._current_time_ms >= self.max_latency_ms

        if bool(action == 1) or at_cap:
            # CONCLUDE (forced or chosen)
            reward, winning_bid = self._conclude_reward()
            obs = self._observation()
            info = {
                "winning_bid": winning_bid,
                "revenue": reward,
                "time_elapsed_ms": self._current_time_ms,
                "n_bids": int(self._visible_mask().sum()),
                "forced": at_cap,
            }
            return obs, float(reward), True, False, info

        # WAIT: advance time
        self._n_bids_prev_step = int(self._visible_mask().sum())
        self._current_time_ms = min(
            self._current_time_ms + self.step_ms, self.max_latency_ms
        )

        # Check if we hit cap after advancing
        if self._current_time_ms >= self.max_latency_ms:
            reward, winning_bid = self._conclude_reward()
            obs = self._observation()
            return obs, float(reward), True, False, {
                "winning_bid": winning_bid,
                "revenue": reward,
                "time_elapsed_ms": self._current_time_ms,
                "n_bids": int(self._visible_mask().sum()),
                "forced": True,
            }

        obs = self._observation()
        return obs, 0.0, False, False, {}

    def render(self) -> None:  # type: ignore[override]
        mask = self._visible_mask()
        winning = float(self._bid_amounts[mask].max()) if mask.any() else 0.0
        print(
            f"t={self._current_time_ms:4d}ms | bids={mask.sum():2d}/{self.n_dsps} "
            f"| max_bid={winning:.3f} | revenue_if_stop="
            f"{winning - self.time_penalty_per_ms * self._current_time_ms:.3f}"
        )
