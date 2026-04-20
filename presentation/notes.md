# Interview Talking Points

## Problem
- Real-time decision under uncertainty: stop now or wait for potentially higher bids.
- Objective balances revenue uplift and latency cost.

## Modeling Approach
- Synthetic event stream simulation to bootstrap development.
- Supervised regression predicts optimal timeout (`optimal_wait_ms`).
- Policy layer maps prediction to STOP/WAIT action.

## Evaluation
- Compare learned policy to practical baselines:
  - immediate stop
  - fixed timeout
  - full wait
- Report total revenue and average latency.

## Production Readiness
- Low-latency model serving with strict timeout guardrails.
- Feature parity between training and serving paths.
- A/B testing and drift monitoring before full rollout.
