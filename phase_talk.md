# Phase Talk & Roadmap — Grid World RL Studio

## Phase History

- **Phase 1 — Modular Q-Learning Core (Done)**
  - Built `gridworld/` package with JSON map definitions (`open_5x5`, `default_6x6`, `maze_8x8`), BFS validation, dual visualizations, CLI runner, and initial `pytest` suite.

- **Phase 2 — Multi-Algorithm Suite & Interactive Web Lab (Done)**
  - Added **SARSA** (`SarsaAgent`) and **Double Q-Learning** (`DoubleQLearningAgent`) alongside `QLearningAgent`.
  - Extended `GridWorld` with penalty/terminal **hazards**, stochastic **`slip_prob`**, and `maps/cliff_5x10.json`.
  - Added `--algo compare` side-by-side policy and learning-curve benchmarking in `run_experiments.py`, plus `pyproject.toml`.
  - Integrated Figma's dark scientific UI into `web/` wired to a real deterministic TypeScript RL engine with 100% Python JSON map import/export and Vercel config (`vercel.json`).

## Upcoming Phases

- **Phase 3 — Deep RL & Continuous Grids (Next)**
  - Add a **PyTorch DQN** solver for larger grid sizes and continuous-coordinate state spaces.
  - Add stochastic reward / moving-goal environment variants.

## Open Discussion Topics

- Adding an **Expected SARSA** baseline and live hyperparameter sweep grid to the Python CLI and web `Compare` view.
