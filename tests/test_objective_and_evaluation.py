import unittest

import numpy as np
import pandas as pd

from src.config import OBJECTIVE_CFG, RL_CFG
from src.environment import AdAuctionEnv
from src.evaluation import evaluate_policies
from src.features import build_policy_q_dataset, compute_net_policy_score


class TestObjectiveAndEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        # One auction with a higher late bid before cap.
        self.bids = pd.DataFrame(
            [
                {
                    "request_id": 1,
                    "DSP_id": 1,
                    "bid_amount": 1.0,
                    "bid_arrival_time": 50.0,
                    "max_latency_ms": 700,
                    "device": "mobile",
                    "geo": "NA",
                    "hour_of_day": 12,
                },
                {
                    "request_id": 1,
                    "DSP_id": 2,
                    "bid_amount": 2.0,
                    "bid_arrival_time": 650.0,
                    "max_latency_ms": 700,
                    "device": "mobile",
                    "geo": "NA",
                    "hour_of_day": 12,
                },
            ]
        )
        self.dsp_profiles = pd.DataFrame(
            [
                {"DSP_id": 1, "dsp_aggressiveness": 1.0, "dsp_speed_preference": 0.2},
                {"DSP_id": 2, "dsp_aggressiveness": 1.1, "dsp_speed_preference": 0.8},
            ]
        )

    def test_compute_net_policy_score_penalizes_bid_opportunity_loss(self) -> None:
        # Close early: miss late bid (bid loss = 1.0).
        early = compute_net_policy_score(
            revenue=1.0,
            wait_ms=300,
            oracle_max_revenue=2.0,
            latency_penalty_per_sec=0.12,
            bid_loss_weight=0.35,
        )
        # Wait until cap: no bid loss.
        late = compute_net_policy_score(
            revenue=2.0,
            wait_ms=700,
            oracle_max_revenue=2.0,
            latency_penalty_per_sec=0.12,
            bid_loss_weight=0.35,
        )
        self.assertAlmostEqual(early, 0.614, places=6)
        self.assertAlmostEqual(late, 1.916, places=6)
        self.assertGreater(late, early)

    def test_policy_q_dataset_contains_new_loss_columns_and_reward(self) -> None:
        policy_df = build_policy_q_dataset(
            self.bids,
            self.dsp_profiles,
            decision_time_ms=300,
        )
        self.assertIn("oracle_max_revenue", policy_df.columns)
        self.assertIn("bid_opportunity_loss", policy_df.columns)
        self.assertIn("reward", policy_df.columns)

        stop = policy_df[policy_df["action"] == "STOP_NOW"].iloc[0]
        self.assertAlmostEqual(stop["oracle_max_revenue"], 2.0, places=6)
        self.assertAlmostEqual(stop["revenue"], 1.0, places=6)
        self.assertAlmostEqual(stop["bid_opportunity_loss"], 1.0, places=6)

        expected = compute_net_policy_score(
            revenue=float(stop["revenue"]),
            wait_ms=int(stop["total_wait_ms"]),
            oracle_max_revenue=float(stop["oracle_max_revenue"]),
            latency_penalty_per_sec=OBJECTIVE_CFG.latency_penalty_per_sec,
            bid_loss_weight=OBJECTIVE_CFG.bid_opportunity_loss_weight,
        )
        self.assertAlmostEqual(stop["reward"], expected, places=9)

    def test_evaluate_policies_respects_per_auction_cap(self) -> None:
        features_df = pd.DataFrame(
            [
                {
                    "request_id": 1,
                    "time_elapsed_ms": 300,
                    "auction_max_latency_ms": 700,
                }
            ]
        )
        learned = {"custom_policy": np.array([1200], dtype=int)}
        results = evaluate_policies(
            bids=self.bids,
            features_df=features_df,
            learned_strategies=learned,
            fixed_timeout_ms=2000,
            max_latency_ms=2500,
        )
        by_strategy = {r["strategy"]: r for _, r in results.iterrows()}

        self.assertEqual(int(by_strategy["custom_policy"]["wait_ms"]), 700)
        self.assertEqual(int(by_strategy["fixed_timeout_2s"]["wait_ms"]), 700)
        self.assertEqual(int(by_strategy["wait_for_all"]["wait_ms"]), 700)
        self.assertEqual(int(by_strategy["stop_at_snapshot"]["wait_ms"]), 300)


class TestAdAuctionEnv(unittest.TestCase):
    def setUp(self) -> None:
        self.env = AdAuctionEnv(cfg=RL_CFG, seed=0)

    def test_observation_shape_and_range(self) -> None:
        obs, _ = self.env.reset()
        self.assertEqual(obs.shape, (8,))
        self.assertTrue(np.all(obs >= 0.0), "All obs must be >= 0")
        self.assertTrue(np.all(obs <= 1.0), "All obs must be <= 1")

    def test_action_space_is_binary(self) -> None:
        self.assertEqual(self.env.action_space.n, 2)

    def test_wait_gives_zero_reward(self) -> None:
        self.env.reset()
        _, reward, terminated, _, _ = self.env.step(0)  # WAIT
        self.assertEqual(reward, 0.0)
        self.assertFalse(terminated)

    def test_conclude_ends_episode(self) -> None:
        self.env.reset()
        for _ in range(3):                    # advance a few steps
            self.env.step(0)
        _, reward, terminated, _, info = self.env.step(1)  # CONCLUDE
        self.assertTrue(terminated)
        self.assertIn("revenue", info)

    def test_auto_conclude_at_cap(self) -> None:
        self.env.reset()
        steps = RL_CFG.max_latency_ms // RL_CFG.step_ms
        terminated = False
        for _ in range(steps + 5):           # keep WAITing past the cap
            if terminated:
                break
            _, _, terminated, _, _ = self.env.step(0)
        self.assertTrue(terminated)
        self.assertLessEqual(self.env._current_time_ms, RL_CFG.max_latency_ms)

    def test_revenue_formula(self) -> None:
        """revenue = winning_bid - time_penalty_per_ms * time_elapsed_ms"""
        self.env.reset()
        for _ in range(5):                   # wait so bids arrive
            self.env.step(0)
        _, reward, terminated, _, info = self.env.step(1)
        if info.get("winning_bid", 0) > 0:
            expected = info["winning_bid"] - RL_CFG.time_penalty_per_ms * info["time_elapsed_ms"]
            self.assertAlmostEqual(reward, expected, places=9)

    def test_pareto_bid_distribution_is_heavy_tailed(self) -> None:
        revenues = []
        for seed in range(200):
            env = AdAuctionEnv(cfg=RL_CFG, seed=seed)
            env.reset()
            revenues.append(float(env._bid_amounts.max()))
        arr = np.array(revenues)
        # Pareto: 99th-pct should be meaningfully above the median
        self.assertGreater(np.percentile(arr, 99), np.median(arr) * 3)

    def test_lognormal_arrivals_spread_through_window(self) -> None:
        env = AdAuctionEnv(cfg=RL_CFG, seed=1)
        env.reset()
        arrivals = env._arrival_times_ms
        # Some arrivals should be early and some late
        self.assertLess(arrivals.min(), RL_CFG.max_latency_ms * 0.3)
        self.assertGreater(arrivals.max(), RL_CFG.max_latency_ms * 0.5)

    def test_rl_penalty_creates_early_stop_incentive(self) -> None:
        """Revenue at max_latency should be <= revenue at some earlier time for typical auctions."""
        n_better = 0
        for seed in range(100):
            env = AdAuctionEnv(cfg=RL_CFG, seed=seed)
            env.reset()
            bid_at_2s = env._bid_amounts[env._arrival_times_ms <= 2000].max() if (env._arrival_times_ms <= 2000).any() else 0.0
            bid_at_cap = env._bid_amounts[env._arrival_times_ms <= RL_CFG.max_latency_ms].max()
            rev_2s = bid_at_2s - RL_CFG.time_penalty_per_ms * 2000
            rev_cap = bid_at_cap - RL_CFG.time_penalty_per_ms * RL_CFG.max_latency_ms
            if rev_2s > rev_cap:
                n_better += 1
        # At least some auctions should prefer stopping at 2s over the cap
        self.assertGreater(n_better, 20)


if __name__ == "__main__":
    unittest.main()
