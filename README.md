# Drone MDP Challenge — Autonomous Navigation Solver

An Artificial Intelligence course project (*Fundamentals and Applications of Artificial Intelligence*, University of Isfahan) modeling autonomous drone navigation as a **Markov Decision Process (MDP)** and solving for optimal policies using **Value Iteration**. The drone operates in a randomly generated stochastic grid-world (`9×9` to `15×15`) containing storms, walls, single-use repair stations, portals, and a target goal, connected to an interactive browser simulator via a local Flask server.

## MDP Formulation

- **State Space:** `(row, col, damage)` where `damage ∈ {0, 1, 2, 3, 4}` (`damage = 5` represents a crash and terminates the episode).
- **Action Space:** `North`, `South`, `East`, `West` with stochastic transition probabilities.
- **Environment Features:**

| Cell Type | Effect |
| :--- | :--- |
| **Goal** | Terminal state, `+300` reward |
| **First Aid** | `+25` reward, `damage -1` (single use) |
| **Portal** | Teleports to paired portal, `-5` reward |
| **Storm Level 1** | `-50` reward, `damage +1` |
| **Storm Level 2** | `-100` reward, `damage +1` |
| **Storm Level 3** | `-125` reward, `damage +2` |
| **Storm Region** | Additional expected penalty |
| **Wall** | Impassable obstacle |

## Key Algorithmic Features

- **Multi-Stage Value Iteration:** Solves the Bellman optimality equations using the environment's discount factor (`gamma`) with convergence threshold $\theta = 10^{-4}$ (up to 500 iterations).
- **Auxiliary Compass Value Function (`V_compass`):** Computes a high-discount ($\gamma = 0.99$) guiding value function used as a deterministic tie-breaker and safe fallback across states.
- **5-Episode Adaptive Strategy:** Designed around the 5-episode evaluation protocol (scored on Goal Reach Rate, Total Reward, Crash Avoidance, and Policy Coverage):
  - **Phase 1 (Anti-Portal Reward Sweeping):** Runs a two-stage Value Iteration (`V_base` + `V_final`) with portal jump penalties and an asymptotic action-tolerance window to safely collect rewards before exiting.
  - **Phase 2 (Optimized Goal-Seeking):** Transitions to a streamlined Value Iteration policy with progressive damage-cost reward shaping (`DMG_COST`) to maximize expected cumulative return while avoiding crashes.
- **Policy Cycle Detection & Resolution:** Post-processes the extracted policy by tracing most-probable transitions; whenever a non-terminal loop is detected, the cycle is broken by redirecting its highest-value state toward the safest action guided by `V_compass`.
- **Visualizations & Technical Report:** Generates per-damage-level **Value Function Heatmaps**, **Value Iteration Convergence Curves**, and **Directional Policy Arrows** (`visualize.py`), alongside a complete mathematical and experimental analysis in [`AI.pdf`](./AI.pdf).

## Project Structure

- `Policy.py` — Core MDP solver implementing multi-stage Value Iteration, reward shaping, adaptive phase switching, and policy cycle-breaking.
- `Server.py` — Local Flask API server interfacing `Policy.py` with the browser simulator.
- `drone_mdp_v2.html` — Interactive web interface for running and observing the 5 evaluation episodes.
- `local_env.py` — Local environment wrapper for offline testing and policy evaluation.
- `visualize.py` — Plotting script for value heatmaps, convergence curves, and policy arrow maps across damage levels.
- `doc.html` — Course problem specification and environment reference.
- `AI.pdf` — Final technical report covering MDP modeling, implementation details, and experimental results.

## Team Project & Contributions

Developed collaboratively in a 2-person team using a pair-programming workflow (jointly responsible for MDP formulation, Value Iteration tuning, reward shaping, cycle-breaking logic, visualization/testing, and authoring the final technical report).

## Usage

Requires **Python 3**.

1. Install dependencies:

```bash
pip install flask flask-cors
```

2. Start the local policy server:

```bash
python Server.py
```

3. Open `drone_mdp_v2.html` in your browser to connect to the server and observe the 5 evaluation episodes.
4. *(Optional)* Run `visualize.py` or `local_env.py` for offline testing and generating heatmaps, convergence curves, and policy visualizations.
