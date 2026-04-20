# Ad Auction Timeout Optimizer

When a real-time ad request arrives, up to **30 DSPs** stream bids over a bounded time window.  
The system must choose **how long to wait** before closing the auction and taking the best bid.

**Core tension**

- **Wait longer** → more bids arrive → higher winning bid.
- **Stop earlier** → lower latency penalty → higher net revenue.

**This project implements two complementary approaches to the same problem:**

| Approach | Method | Notebook |
|----------|--------|----------|
| Offline Q-learning | RandomForest on (state, action) → reward | 01–05 |
| Online RL | PPO / DQN agent on a live Gymnasium env | **06** |

---

## Objective

Revenue (and the RL reward) at close time \(w\):

\[
\text{Revenue}(w) = \text{Winning Bid}(w) \;-\; \text{Time\_Penalty} \times w
\]

The **bid opportunity loss** (closing before a better bid arrives) is implicit in the RL reward: the agent receives lower revenue when it misses high late bids, so it learns the tradeoff naturally without an extra penalty term.

For the offline Q-model the objective also includes an explicit forgone-bid term:
\[
\text{reward}(w) = \text{revenue}(w) - \lambda \cdot \tfrac{w}{1000} - \mu \cdot \max(0,\, R^* - \text{revenue}(w))
\]
where \(R^*\) is the best bid available before the auction cap.

---

## Bid and arrival distributions

| Variable | Distribution | Why |
|----------|-------------|-----|
| Bid amounts | **Pareto** (α = 2.5) | Power-law / fat tail — matches observed high-value outlier bids in RTB |
| Arrival times | **Log-normal** (σ = 0.8) | Right-skewed — fast DSPs arrive early, slow DSPs drift toward the cap |

---

## Repository layout

```text
ad-auction-timeout-optimizer/
├── README.md
├── requirements.txt          # numpy, pandas, scikit-learn, gymnasium, stable-baselines3, torch
├── src/
│   ├── config.py             # SIM_CFG, OBJECTIVE_CFG, POLICY_CFG, RL_CFG, …
│   ├── data_simulation.py    # Pareto bids + log-normal arrivals (30 DSPs)
│   ├── environment.py        # AdAuctionEnv — Gymnasium env (WAIT / CONCLUDE)
│   ├── agent.py              # train_agent(), compare_baselines() via SB3 PPO/DQN
│   ├── features.py           # Causal state features; policy_q_dataset builder
│   ├── models.py             # Q(s,a) RandomForest pipeline
│   ├── evaluation.py         # Offline replay with bid-opportunity-loss metric
│   └── policy.py             # Discrete action helpers
├── notebooks/
│   ├── 01_problem_formulation.ipynb
│   ├── 02_data_simulation.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_evaluation_and_policy.ipynb
│   └── 06_rl_agent.ipynb     ← NEW: Gymnasium + SB3 RL agent
├── tests/
│   └── test_objective_and_evaluation.py   # 12 unit tests
├── data/
│   ├── raw/        # bids_stream.csv, dsp_profiles.csv
│   └── processed/  # training_table.csv, policy_q_dataset.csv
└── outputs/
    ├── models/     # q_value_model.pkl, ppo_agent.zip, …
    └── figures/    # plots
```

---

## Environment setup

```bash
cd path/to/ad-auction-timeout-optimizer
python3 -m venv venv && source venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
# verify
python -c "from src.config import RL_CFG; print(RL_CFG.algo)"
```

---

## Notebook pipeline (run in order)

| Step | Notebook | What it does | Outputs |
|------|----------|-------------|---------|
| 1 | `01_problem_formulation` | Business framing, notation | — |
| 2 | `02_data_simulation` | Generate Pareto bids + log-normal arrivals | `data/raw/` |
| 3 | `03_feature_engineering` | Causal state features; build Q dataset with bid-loss column | `data/processed/` |
| 4 | `04_model_training` | Train Q(s,a) RandomForest | `outputs/models/q_value_model.pkl` |
| 5 | `05_evaluation_and_policy` | Offline replay vs baselines; revenue + bid-opportunity-loss table | `outputs/figures/` |
| **6** | **`06_rl_agent`** | **Gymnasium env + PPO/DQN training + baseline comparison** | **`outputs/models/ppo_agent.zip`** |

---

## RL agent quick-start (notebook 06)

```python
from src.agent import train_agent, compare_baselines
from src.config import RL_CFG

# Train PPO for 100k steps (~2 min on CPU)
model, _ = train_agent(cfg=RL_CFG, total_timesteps=100_000, algo="PPO",
                       save_path="outputs/models/ppo_agent", seed=42)

# Compare against baselines on 500 auctions
print(compare_baselines(cfg=RL_CFG, model=model, n_episodes=500).to_string(index=False))
```

**Sample results (500 auctions, seed=99):**

| Strategy | Mean Revenue | Mean Latency |
|----------|-------------|-------------|
| **rl_agent** | **1.44** | **677 ms** |
| fixed_timeout_2s | 0.99 | 2000 ms |
| wait_for_all | 0.83 | 2500 ms |
| stop_immediately | 0.00 | 0 ms |

The PPO agent learned to stop at ~677 ms on average — earlier than the 2 s fixed baseline and far earlier than waiting for all bids — yielding **+45% revenue** vs `fixed_timeout_2s`.

---

## Configuration knobs (`src/config.py`)

| Config | Key fields |
|--------|-----------|
| `SIM_CFG` | `n_requests`, `max_dsps=30`, `max_latency_ms=2500`, `seed` |
| `OBJECTIVE_CFG` | `latency_penalty_per_sec`, `bid_opportunity_loss_weight` (offline Q) |
| `POLICY_CFG` | Discrete action grid for offline Q-model |
| `EVAL_CFG` | `fixed_timeout_ms` for the 2 s baseline |
| `RL_CFG` | `algo` (`PPO`/`DQN`), `time_penalty_per_ms`, `total_train_timesteps`, `n_dsps`, bid/arrival distribution params |

---

## Running unit tests

```bash
python -m unittest tests.test_objective_and_evaluation -v
# Ran 12 tests in ~0.04s — OK
```

Tests cover: net policy score, bid-loss columns, per-auction cap enforcement, Gymnasium env shape/range, WAIT/CONCLUDE rewards, auto-conclude at cap, revenue formula, Pareto tail, log-normal spread, and the early-stop incentive.

---

## Key design choices

1. **Revenue = Winning Bid − Time_Penalty × Total_Time** — the RL reward is directly the business metric; no auxiliary objective needed.
2. **Pareto bids + log-normal arrivals** — realistic heavy tails and partial observability at decision time.
3. **Bid opportunity loss explicit in offline Q-model** — closing early and missing a high late bid is penalised in the label, not just implied.
4. **Per-auction latency cap** — all policies (RL, baselines, offline) are clipped to each auction's `max_latency_ms`.
5. **Two-track approach** — offline Q-model (notebooks 01–05) is interpretable and fast to train; RL agent (notebook 06) models the sequential decision directly.

---

## Suggested presentation flow (10–15 minutes)

1. **Problem** — 30 DSPs, streaming bids, Revenue = Winning Bid − Penalty × Time.
2. **Data** — Pareto bids, log-normal arrivals, 30 DSPs, partial observability.
3. **Offline Q-model** — Q(s,a) trained on (state + action → net reward incl. bid-loss); greedy policy.
4. **RL agent** — Gymnasium env, PPO, live sequential decisions, natural early-stop learning.
5. **Evaluation** — Table: RL agent vs fixed baselines; RL wins on revenue AND latency.
6. **Tradeoffs** — λ / μ calibration; offline vs online; snapshot vs per-step.
