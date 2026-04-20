"""RL agent training and evaluation using Stable Baselines3 (DQN or PPO).

Primary workflow:
    1. train_agent()  → saves model to outputs/models/<algo>_agent.zip
    2. evaluate_agent() → compare RL vs baselines on N held-out auctions
    3. rollout_episode()  → step through one auction for inspection / rendering
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from .config import RL_CFG, RLConfig
from .environment import AdAuctionEnv


_ALGOS = {"DQN": DQN, "PPO": PPO}


# --------------------------------------------------------------------------- #
# Environment factory
# --------------------------------------------------------------------------- #

def make_env(cfg: RLConfig = RL_CFG, seed: int = 0) -> Monitor:
    """Return a Monitor-wrapped AdAuctionEnv (required by SB3 callbacks)."""
    env = AdAuctionEnv(cfg=cfg, seed=seed)
    return Monitor(env)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def train_agent(
    cfg: RLConfig = RL_CFG,
    total_timesteps: Optional[int] = None,
    algo: Optional[str] = None,
    save_path: Optional[Path] = None,
    seed: int = 42,
    verbose: int = 1,
) -> Tuple[DQN | PPO, AdAuctionEnv]:
    """
    Train a DQN or PPO agent on AdAuctionEnv.

    Returns (trained_model, training_env).
    """
    total_timesteps = total_timesteps or cfg.total_train_timesteps
    algo = (algo or cfg.algo).upper()

    if algo not in _ALGOS:
        raise ValueError(f"algo must be one of {list(_ALGOS)}; got '{algo}'")

    env = make_env(cfg=cfg, seed=seed)
    check_env(env, warn=True)

    AlgoClass = _ALGOS[algo]

    if algo == "DQN":
        model = AlgoClass(
            "MlpPolicy",
            env,
            learning_rate=cfg.dqn_learning_rate,
            buffer_size=cfg.dqn_buffer_size,
            learning_starts=cfg.dqn_learning_starts,
            batch_size=cfg.dqn_batch_size,
            exploration_fraction=cfg.dqn_exploration_fraction,
            exploration_final_eps=cfg.dqn_exploration_final_eps,
            target_update_interval=cfg.dqn_target_update_interval,
            device=cfg.device,
            verbose=verbose,
            seed=seed,
        )
    else:  # PPO
        model = AlgoClass(
            "MlpPolicy",
            env,
            learning_rate=cfg.ppo_learning_rate,
            n_steps=cfg.ppo_n_steps,
            batch_size=cfg.ppo_batch_size,
            n_epochs=cfg.ppo_n_epochs,
            device=cfg.device,
            verbose=verbose,
            seed=seed,
        )

    model.learn(total_timesteps=total_timesteps)

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_path))
        if verbose:
            print(f"Saved model → {save_path}")

    return model, env  # type: ignore[return-value]


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #

def evaluate_agent(
    model: DQN | PPO,
    cfg: RLConfig = RL_CFG,
    n_episodes: Optional[int] = None,
    seed: int = 99,
) -> Dict[str, float]:
    """Return mean / std reward over n_episodes deterministic rollouts."""
    n_episodes = n_episodes or cfg.n_eval_episodes
    env = make_env(cfg=cfg, seed=seed)
    mean_r, std_r = evaluate_policy(
        model, env, n_eval_episodes=n_episodes, deterministic=True
    )
    return {"mean_reward": float(mean_r), "std_reward": float(std_r)}


def rollout_episode(
    model: DQN | PPO,
    cfg: RLConfig = RL_CFG,
    seed: int = 0,
    render: bool = False,
) -> Dict[str, Any]:
    """Step through a single auction and return the outcome."""
    env = AdAuctionEnv(cfg=cfg, seed=seed)
    obs, _ = env.reset()
    done = False
    steps: List[Dict[str, Any]] = []

    while not done:
        if render:
            env.render()
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated
        steps.append(
            {
                "time_ms": env._current_time_ms,
                "action": int(action),
                "reward": float(reward),
                "done": done,
            }
        )

    return {
        "steps": steps,
        "revenue": float(info.get("revenue", reward)),
        "winning_bid": float(info.get("winning_bid", 0.0)),
        "time_elapsed_ms": int(info.get("time_elapsed_ms", env._current_time_ms)),
        "n_bids": int(info.get("n_bids", 0)),
        "n_steps": len(steps),
    }


# --------------------------------------------------------------------------- #
# Baseline comparison
# --------------------------------------------------------------------------- #

def compare_baselines(
    cfg: RLConfig = RL_CFG,
    model: Optional[DQN | PPO] = None,
    n_episodes: int = 500,
    seed: int = 99,
) -> pd.DataFrame:
    """
    Compare RL agent against three deterministic baselines across n_episodes.

    Baselines
    ---------
    stop_immediately   Always CONCLUDE on step 1.
    fixed_timeout_2s   CONCLUDE when time_elapsed >= 2000 ms.
    wait_for_all       WAIT until the auction cap (max_latency_ms).
    """
    rng = np.random.default_rng(seed)

    records: List[Dict[str, Any]] = []
    for ep_seed in rng.integers(0, 2**31, size=n_episodes):
        env = AdAuctionEnv(cfg=cfg, seed=int(ep_seed))

        # RL agent
        if model is not None:
            obs, _ = env.reset(seed=int(ep_seed))
            done = False
            ep_reward = 0.0
            ep_info: Dict[str, Any] = {}
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, ep_info = env.step(int(action))
                done = term or trunc
                ep_reward = r if done else ep_reward
            records.append({
                "strategy": "rl_agent",
                "revenue": ep_info.get("revenue", ep_reward),
                "time_elapsed_ms": ep_info.get("time_elapsed_ms", env._current_time_ms),
                "n_bids": ep_info.get("n_bids", 0),
            })

        # Baselines
        for strategy in ("stop_immediately", "fixed_timeout_2s", "wait_for_all"):
            obs, _ = env.reset(seed=int(ep_seed))
            done = False
            ep_reward = 0.0
            ep_info = {}
            while not done:
                t = env._current_time_ms
                if strategy == "stop_immediately":
                    action = 1
                elif strategy == "fixed_timeout_2s":
                    action = 1 if t >= 2000 else 0
                else:  # wait_for_all
                    action = 0
                obs, r, term, trunc, ep_info = env.step(action)
                done = term or trunc
                ep_reward = r if done else ep_reward
            records.append({
                "strategy": strategy,
                "revenue": ep_info.get("revenue", ep_reward),
                "time_elapsed_ms": ep_info.get("time_elapsed_ms", env._current_time_ms),
                "n_bids": ep_info.get("n_bids", 0),
            })

    df = pd.DataFrame(records)
    summary = (
        df.groupby("strategy")
        .agg(
            mean_revenue=("revenue", "mean"),
            std_revenue=("revenue", "std"),
            mean_latency_ms=("time_elapsed_ms", "mean"),
            mean_n_bids=("n_bids", "mean"),
        )
        .reset_index()
        .sort_values("mean_revenue", ascending=False)
        .reset_index(drop=True)
    )
    return summary
