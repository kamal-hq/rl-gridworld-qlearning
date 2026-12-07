# Rules — Grid World RL Studio

1. **De-Identification & Originality:** Never introduce course codes, academic prompt text, IDE-specific instructions, or external map layouts.
2. **Deterministic Randomness:** Both Python (`np.random.default_rng(seed)`) and TypeScript (`SeededRng`) must stay deterministic per seed so runs and benchmarks are reproducible.
3. **Python ↔ Web Schema Parity:** Keep action indices (`0=UP, 1=DOWN, 2=RIGHT, 3=LEFT`), step transition precedence, and `maps/*.json` field names identical across `gridworld/` and `web/src/rl/`.
4. **Headless CLI Support:** Keep `matplotlib.use("Agg")` before `pyplot` imports in `run_experiments.py`.
5. **Repository Hygiene:** Keep `results/`, `__pycache__/`, `.pytest_cache/`, `web/node_modules/`, and `web/dist/` gitignored. Commit curated sample plots only in `docs/images/`.
6. **Verification Gate:** Before committing, verify:
   - `python -m pytest -q` passes all tests.
   - `cd web && npm run build` passes `tsc --noEmit` and Vite bundling cleanly.
