# Configurable Grid World RL Studio

A modular tabular Reinforcement Learning suite (**Q-Learning**, **SARSA**, and **Double Q-Learning**) for configurable 2D Grid World environments with obstacles, hazards, portals, and stochastic slip noise — paired with a live **React + TypeScript + Vite** interactive web lab deployable directly to Vercel.

## Features

- **Three Tabular RL Algorithms:**
  - **Q-Learning:** Off-policy TD control bootstrapping toward $\max_{a'} Q(s', a')$.
  - **SARSA:** On-policy TD control updating toward the actual next action $Q(s', a')$.
  - **Double Q-Learning:** Dual decoupled estimators ($Q_1, Q_2$) to mitigate maximization bias.
- **Configurable JSON Environments:** Supports grid dimensions, walls/obstacles, penalty/terminal **hazards** (e.g., `maps/cliff_5x10.json`), **portal** shortcuts, and **stochastic perpendicular slip** (`slip_prob`), validated via BFS reachability.
- **Interactive Web RL Lab (`web/`):** Browser-based studio allowing visitors to paint maps live, step or fast-train agents, watch animated optimal rollouts, inspect per-cell Q-values, export/import Python-compatible JSON maps, and run side-by-side benchmarks.
- **CLI & Visualizations (`run_experiments.py`):** Sweeps learning rates or runs `--algo compare` benchmarks, saving `.npy`, `.csv`, `.json`, Unicode/quiver policy heatmaps, and comparison plots.

## Quick Start (Python CLI)

```bash
pip install -r requirements.txt
# or editable install via pyproject.toml:
pip install -e .[dev]

pytest -q
python run_experiments.py --seed 42
python run_experiments.py --map maps/cliff_5x10.json --algo compare --seed 42
```

### CLI Flags (`run_experiments.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--map` | `maps/default_6x6.json` | Path to a JSON map definition |
| `--algo` | `qlearning` | `qlearning`, `sarsa`, `double_q`, or `compare` |
| `--alphas` | `1.0 0.8 0.5 0.1` (`0.5` in `compare`) | Learning rates to evaluate |
| `--episodes` | Map default or `300` | Training episodes per run |
| `--gamma` | `0.95` | Discount factor |
| `--slip` | Map default or `0.0` | Perpendicular slip probability `[0.0, 1.0)` |
| `--seed` | `42` | RNG seed for reproducibility |
| `--style` | `text` | Policy arrow style (`text` or `quiver`) |
| `--out` | `results` | Root output directory |
| `--verbose` | `false` | Print learned Q-tables to stdout |

## Sample Results

### Portal Arena (`default_6x6`, Q-Learning)

![Learning curves across alpha values](docs/images/learning_curves.png)

| Text Arrow Policy (`alpha=0.5`) | Quiver Policy (`alpha=0.5`) |
| --- | --- |
| ![Text policy](docs/images/policy_text_alpha0.5.png) | ![Quiver policy](docs/images/policy_quiver_alpha0.5.png) |

### Cliff Walk Comparison (`cliff_5x10`: Q-Learning vs SARSA vs Double Q)

![Side-by-side cliff policy comparison](docs/images/comparison_policies.png)
![Algorithm comparison learning curves](docs/images/comparison_curves.png)

## Interactive Web Lab (`web/`) & Vercel Deploy

```bash
cd web
npm install
npm run dev
```

To deploy to **Vercel**, import this repository directly — [vercel.json](vercel.json) automatically builds `web/` (`cd web && npm run build`) and serves `web/dist` with zero backend required.

## Docs & Architecture

- [architecture.md](architecture.md) — Python + TypeScript dual-stack architecture
- [design.md](design.md) — Environment mechanics, agent updates, and JSON interop
- [rule.md](rule.md) — Engineering and verification rules
- [phase_talk.md](phase_talk.md) — Phase history and roadmap
- [memory.md](memory.md) — Verified baseline and quick commands
