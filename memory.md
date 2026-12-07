# Project Memory — Grid World RL Studio

## Current State

- **Standalone Repository:** Initialized on branch `main` (ready for initial commit after web build verification).
- **Verified Baseline (Python):**
  - `python -m pytest -q` → `21 passed` (`tests/test_env.py`, `tests/test_agent.py`, `tests/test_train.py`).
  - `python run_experiments.py --seed 42 --style text` and `--style quiver` verified on `default_6x6`.
  - `python run_experiments.py --map maps/cliff_5x10.json --algo compare --seed 42` verified (`Q-Learning` 11 greedy steps / 278 hazard hits vs `SARSA` 15 greedy steps / 161 hazard hits vs `Double Q-Learning` 13 steps / 206 hits).
  - Curated plots in `docs/images/`: `learning_curves.png`, `policy_text_alpha0.5.png`, `policy_quiver_alpha0.5.png`, `comparison_policies.png`, `comparison_curves.png`.
- **Interactive Web Lab (`web/`):**
  - React 19 + TypeScript + Vite UI migrated from Figma export into `web/`, wired to deterministic TypeScript RL engine (`web/src/rl/engine.ts`) with Vercel config (`vercel.json`).

## Quick Commands

```bash
# Python tests & experiments
python -m pytest -q
python run_experiments.py --seed 42
python run_experiments.py --map maps/cliff_5x10.json --algo compare --seed 42

# Interactive Web Lab
cd web
npm run dev
```
