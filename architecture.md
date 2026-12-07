# Architecture — Grid World RL Studio

`rl-gridworld-qlearning` combines a reproducible Python RL experimentation package (`gridworld/`) with an interactive client-side React + TypeScript + Vite laboratory (`web/`) sharing a 1:1 JSON map format.

```mermaid
flowchart LR
    Maps["JSON Maps (maps/*.json)"] --> PyEnv["Python GridWorld (gridworld/env.py)"]
    Maps <-->|"Import / Export JSON"| WebEnv["TS GridWorldEnv (web/src/rl/engine.ts)"]
    PyEnv <--> PyAgents["QLearningAgent / SarsaAgent / DoubleQLearningAgent"]
    PyAgents --> PyCLI["run_experiments.py (--algo compare)"]
    PyCLI --> Artifacts["results/ (.npy, .csv, .json, .png)"]
    WebEnv <--> WebAgents["TS Agents (Q-Learning, SARSA, Double Q)"]
    WebAgents --> WebUI["React Lab UI (Playground / Compare / Q-Table)"]
```

## Python Package (`gridworld/`)

- **`gridworld/env.py` (`GridWorld`)**: 0-based 2D grid supporting walls, hazards (`hazard_reward`, `hazard_terminal`), portals, stochastic perpendicular `slip_prob`, and BFS reachability validation (`validate()`).
- **`gridworld/agent.py` (`BaseAgent`, `QLearningAgent`, `SarsaAgent`, `DoubleQLearningAgent`, `build_agent`)**: Deterministic seeded agents with shared epsilon-greedy selection and decay.
- **`gridworld/train.py` (`train`, `TrainingResult`, `greedy_rollout`)**: Unified training loop handling both off-policy (`Q-Learning`, `Double Q`) and on-policy (`SARSA`) updates, hazard-hit tracking, early stopping, and deterministic greedy rollouts.
- **`gridworld/visualize.py` (`plot_policy`, `plot_comparison_policies`, `plot_learning_curves`)**: Renders Unicode text and quiver policy heatmaps, hazard tiles, portal vectors, greedy paths, and smoothed reward curves.
- **`gridworld/io.py` (`save_run`)**: Exports `.npy`, `.csv`, and `.json` run summaries.
- **`run_experiments.py`**: CLI runner supporting `--algo qlearning|sarsa|double_q|compare`, `--slip`, and `--alphas` sweeps.

## Web Lab (`web/src/`)

- **`web/src/rl/engine.ts`**: Seeded Mulberry32 RNG, `GridWorldEnv`, `createAgent`, `greedyRollout`, `runBenchmark`, and `parseMapJson`/`exportMapJson`.
- **`web/src/data/presets.ts`**: Presets mirroring `maps/open_5x5.json`, `default_6x6.json`, `maze_8x8.json`, and `cliff_5x10.json`.
- **`web/src/App.tsx`, `CompareView.tsx`, `TableView.tsx`**: Three-tab studio (`Playground`, `Compare`, `Q-Table & Math`) built with React 19, TypeScript, Tailwind CSS v4, and Lucide icons.
