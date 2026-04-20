"""Project-wide constants and reproducibility settings."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class SimulationConfig:
    n_requests: int = 4000
    max_dsps: int = 30
    max_latency_ms: int = 2500
    decision_step_ms: int = 100
    seed: int = 42


@dataclass(frozen=True)
class SplitConfig:
    test_size: float = 0.2
    random_state: int = 42


@dataclass(frozen=True)
class ObjectiveConfig:
    """
    Net score for a chosen close time w (see features.compute_net_policy_score):

    revenue(w) − λ·(w in seconds) − μ·forgone_revenue(w)

    forgone_revenue(w) = max(0, R* − revenue(w)) with R* = best bid observable by the auction time limit.
    That term makes the “lost bids / left money on the table” tradeoff explicit next to latency cost.
    """

    latency_penalty_per_sec: float = 0.12
    #: Weight on bid opportunity loss (dollars foregone vs waiting until max_latency).
    bid_opportunity_loss_weight: float = 0.35
    gain_horizon_ms: int = 500


@dataclass(frozen=True)
class PolicyConfig:
    """
    Discrete action = stop at decision_time_ms + delta_ms (clipped per-row auction_max_latency_ms).
    Coarser grid keeps the assessment straightforward; deltas must stay within typical caps.
    """

    actions: Tuple[Tuple[str, int], ...] = (
        ("STOP_NOW", 0),
        ("WAIT_300MS", 300),
        ("WAIT_800MS", 800),
        ("WAIT_1500MS", 1500),
    )


@dataclass(frozen=True)
class EvaluationConfig:
    """Baselines must respect the same per-auction latency ceiling as simulation."""

    fixed_timeout_ms: int = 2000


@dataclass(frozen=True)
class RLConfig:
    """
    Configuration for the Gymnasium + Stable Baselines3 RL agent.

    The RL environment takes a single action each discrete time step:
      - 0 = WAIT  (advance one step, reward = 0)
      - 1 = CONCLUDE  (close auction, collect revenue − time_penalty)

    Revenue = winning_bid − time_penalty_per_ms * time_elapsed_ms
    which mirrors the objective: Revenue = Winning Bid − (Time_Penalty * Total_Time).
    """

    # Environment
    step_ms: int = 100
    time_penalty_per_ms: float = 0.00080   # 0.80 / 1000 — creates real early-stop tradeoff
    n_dsps: int = 30
    max_latency_ms: int = 2500

    # Bid distribution (Pareto)
    bid_pareto_shape: float = 2.5
    bid_min: float = 0.30
    bid_scale: float = 0.50

    # Arrival-time distribution (Log-normal)
    arrival_lognormal_sigma: float = 0.8

    # Training
    algo: str = "PPO"          # "PPO" (recommended) or "DQN"
    total_train_timesteps: int = 100_000
    n_eval_episodes: int = 500
    device: str = "cpu"        # "cpu" or "cuda"

    # DQN-specific
    dqn_learning_rate: float = 1e-4
    dqn_buffer_size: int = 20_000
    dqn_learning_starts: int = 500
    dqn_batch_size: int = 32
    dqn_exploration_fraction: float = 0.25
    dqn_exploration_final_eps: float = 0.05
    dqn_target_update_interval: int = 500

    # PPO-specific
    ppo_learning_rate: float = 3e-4
    ppo_n_steps: int = 256
    ppo_batch_size: int = 64
    ppo_n_epochs: int = 5


SIM_CFG = SimulationConfig()
SPLIT_CFG = SplitConfig()
OBJECTIVE_CFG = ObjectiveConfig()
POLICY_CFG = PolicyConfig()
EVAL_CFG = EvaluationConfig()
RL_CFG = RLConfig()
