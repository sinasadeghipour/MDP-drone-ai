# Autonomous Drone Navigation (MDP Solver)

An Artificial Intelligence course project implementing an autonomous drone path-planning and decision-making agent modeled as a **Markov Decision Process (MDP)**. The agent computes optimal policies over a stochastic grid environment featuring damage levels, intermediate rewards, and portals, connected to an interactive browser-based simulator via a local Python server.

## Key Algorithmic Features

- **Multi-Stage Value Iteration:** Solves the Bellman optimality equations using the environment's discount factor (`gamma`) with convergence threshold $\theta = 10^{-4}$ (up to 500 iterations).
- **Auxiliary Compass Value Function (`V_compass`):** Computes a high-discount ($\gamma = 0.99$) guiding value function used as a deterministic tie-breaker and safe fallback across states.
- **Episode-Aware Adaptive Strategy:**
  - **Phase 1 (Anti-Portal Exploration / Reward Sweeping):** Runs a two-stage Value Iteration (`V_base` + `V_final`) with portal jump penalties and an asymptotic action-tolerance window to safely gather intermediate rewards before exiting.
  - **Phase 2 (Optimized Goal-Seeking):** Transitions to a streamlined Value Iteration policy with progressive damage-cost reward shaping (`DMG_COST`) to maximize expected return.
- **Policy Cycle Detection & Resolution:** Post-processes the extracted policy by tracing most-probable transitions from every state; whenever a non-terminal loop is detected, the cycle is broken by redirecting its highest-value state toward the safest action guided by `V_compass`.
- **Convergence Tracking & Visualization:** Logs value maps (`_V`) and Bellman residual histories (`_delta_history`) for offline analysis and visualization.
- **Technical Report:** Full mathematical modeling, experimental analysis, and results are documented in [`AI.pdf`](./AI.pdf).

## Project Structure

- `Policy.py` — Core MDP solver implementing multi-stage Value Iteration, reward shaping, adaptive phase switching, and cycle-breaking logic.
- `Server.py` — Local Python server interfacing `Policy.py` with the browser-based simulator.
- `drone_mdp_v2.html` — Interactive web frontend for simulating and watching the drone execute the computed policy.
- `local_env.py` — Local environment wrapper for offline testing and evaluation.
- `visualize.py` — Visualization utilities for plotting state values and Value Iteration convergence curves.
- `doc.html` — Course problem specification and environment reference.
- `AI.pdf` — Final project analysis report.

## Team Project & Contributions

Developed collaboratively in a 2-person team using a pair-programming workflow (jointly responsible for MDP formulation, Value Iteration tuning, reward shaping, cycle-breaking logic, testing, and authoring the final technical report).

## Usage

Requires **Python 3**.

1. Start the local policy server:

```bash
python Server.py
```

2. Open `drone_mdp_v2.html` in a web browser to connect to the local server and run the drone simulation.
3. *(Optional)* Use `local_env.py` and `visualize.py` for offline testing and convergence visualization.
