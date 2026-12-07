# Design — Grid World RL Studio

## Environment Mechanics (`GridWorld` & `GridWorldEnv`)

- **Coordinate & Action Convention:** 0-based `(row, col)` cells; actions `0 = UP (-1, 0)`, `1 = DOWN (1, 0)`, `2 = RIGHT (0, 1)`, `3 = LEFT (0, -1)`.
- **Transition Precedence (`step`):**
  1. Already at `goal` → `(state, 0.0, True)`.
  2. Stochastic slip: with probability `slip_prob`, substitute a random perpendicular action.
  3. Out of bounds or `obstacle` → remain in place with `step_reward`.
  4. Portal source `from` → teleport to `to` with portal reward (`done` if `to == goal`).
  5. Hazard cell → receive `hazard_reward` (default `-20.0`) with `done = hazard_terminal` (default `True`).
  6. Goal cell → receive `goal_reward` (default `+10.0`) and `done = True`.
  7. Otherwise → receive `step_reward` (`-1.0`) and `done = False`.
- **BFS Reachability:** Blocks training whenever `start`/`goal` are obstructed or terminal hazards seal off all paths from `start` to `goal`.

## Algorithm Design

- **Q-Learning:** Off-policy target $r + \gamma \max_{a'} Q(s', a')$.
- **SARSA:** On-policy target $r + \gamma Q(s', a')$ using the actual next $\varepsilon$-greedy action $a'$, making it risk-aware near hazards and stochastic cliffs.
- **Double Q-Learning:** Maintains `Q1` and `Q2`; updates one estimator using the greedy action chosen by that estimator and evaluated by the other estimator. `Q` exposes `(Q1 + Q2) / 2`.

## Python ↔ Web Map Interoperability

- Both Python (`GridWorld.from_dict`) and TypeScript (`parseMapJson` / `exportMapJson`) use the exact same JSON schema (`rows`, `cols`, `start`, `goal`, `obstacles`, `hazards`, `hazard_reward`, `hazard_terminal`, `portals`, `step_reward`, `goal_reward`, `slip_prob`, `episodes`), allowing maps edited in the browser to run directly in `run_experiments.py`.
