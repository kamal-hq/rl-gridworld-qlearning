"""CLI runner for Grid World Q-learning, SARSA, and Double Q-Learning experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gridworld.agent import build_agent
from gridworld.env import GridWorld
from gridworld.io import save_run
from gridworld.train import greedy_rollout, train
from gridworld.visualize import plot_comparison_policies, plot_learning_curves, plot_policy

ALGO_LABELS = {
    "qlearning": "Q-Learning",
    "sarsa": "SARSA",
    "double_q": "Double Q-Learning",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tabular RL GridWorld experiments.")
    parser.add_argument("--map", default="maps/default_6x6.json", help="Path to map JSON file.")
    parser.add_argument(
        "--algo",
        choices=["qlearning", "sarsa", "double_q", "compare"],
        default="qlearning",
        help="RL algorithm to run, or 'compare' for side-by-side benchmark.",
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=None,
        help="Learning rates to evaluate (default: 1.0 0.8 0.5 0.1; 0.5 in compare mode).",
    )
    parser.add_argument("--episodes", type=int, default=None, help="Training episodes per run.")
    parser.add_argument("--gamma", type=float, default=0.95, help="Discount factor.")
    parser.add_argument("--slip", type=float, default=None, help="Perpendicular slip probability [0, 1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--style",
        choices=["text", "quiver"],
        default="text",
        help="Policy arrow rendering style.",
    )
    parser.add_argument("--out", default="results", help="Output root directory.")
    parser.add_argument("--verbose", action="store_true", help="Print learned Q-tables.")
    return parser.parse_args()


def _run_compare(
    map_data: dict,
    map_name: str,
    alpha: float,
    episodes: int,
    gamma: float,
    slip: float,
    seed: int,
    style: str,
    out_dir: Path,
    verbose: bool,
) -> None:
    curves: dict[str, list[float]] = {}
    q_tables: dict[str, np.ndarray] = {}
    trajectories: dict[str, list[tuple[int, int]]] = {}
    rows: list[tuple[str, int, float, float, int, int]] = []

    map_cfg = dict(map_data, slip_prob=slip)
    env = GridWorld.from_dict(map_cfg)

    for algo_key, display_name in ALGO_LABELS.items():
        env.seed_rng(seed)
        agent = build_agent(
            algo_key,
            n_states=env.n_states,
            n_actions=env.n_actions,
            alpha=alpha,
            gamma=gamma,
            seed=seed,
        )
        result = train(env, agent, episodes=episodes)
        path, reached, greedy_steps = greedy_rollout(env, agent)

        curves[display_name] = result.rewards
        q_tables[display_name] = agent.Q
        if reached:
            trajectories[display_name] = path
        save_run(out_dir, algo_key, agent.Q, result)

        if verbose:
            print(f"\n=== Q-table ({display_name}) ===")
            print(np.round(agent.Q, 2))

        tail = result.rewards[-20:] if result.rewards else [0.0]
        rows.append((
            display_name,
            len(result.rewards),
            float(np.mean(tail)),
            float(max(result.rewards)),
            greedy_steps if reached else -1,
            result.hazard_hits,
        ))

    comp_fig = plot_comparison_policies(env, q_tables, trajectories=trajectories, style=style)
    comp_fig.savefig(out_dir / "comparison_policies.png", dpi=150)
    plt.close(comp_fig)

    curves_fig = plot_learning_curves(curves, moving_avg=20)
    curves_fig.savefig(out_dir / "comparison_curves.png", dpi=150)
    plt.close(curves_fig)

    print(f"\nBenchmark Map: {map_name} (alpha={alpha}, slip={slip}) | Results saved to: {out_dir}")
    print(f"{'algorithm':<18} | {'episodes':>8} | {'mean last 20':>12} | {'best':>8} | {'greedy steps':>12} | {'hazard hits':>11}")
    print("-" * 82)
    for name, ep_count, mean_20, best, steps, hits in rows:
        steps_str = str(steps) if steps >= 0 else "unreached"
        print(f"{name:<18} | {ep_count:>8d} | {mean_20:>12.2f} | {best:>8.2f} | {steps_str:>12} | {hits:>11d}")


def main() -> None:
    args = parse_args()
    map_path = Path(args.map)
    with map_path.open("r", encoding="utf-8") as f:
        map_data = json.load(f)

    map_name = map_data.get("name") or map_path.stem
    episodes = args.episodes if args.episodes is not None else int(map_data.get("episodes", 300))
    slip = float(args.slip if args.slip is not None else map_data.get("slip_prob", 0.0))
    out_dir = Path(args.out) / map_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.algo == "compare":
        alpha = args.alphas[0] if args.alphas else 0.5
        _run_compare(map_data, map_name, alpha, episodes, args.gamma, slip, args.seed, args.style, out_dir, args.verbose)
        return

    alphas = args.alphas if args.alphas else [1.0, 0.8, 0.5, 0.1]
    env = GridWorld.from_dict(dict(map_data, slip_prob=slip))
    early_stop = map_data.get("early_stop_reward")

    curves: dict[str, list[float]] = {}
    rows: list[tuple[float, int, float, float]] = []

    for alpha in alphas:
        env.seed_rng(args.seed)
        agent = build_agent(
            args.algo,
            n_states=env.n_states,
            n_actions=env.n_actions,
            alpha=alpha,
            gamma=args.gamma,
            seed=args.seed,
        )
        result = train(env, agent, episodes=episodes, early_stop_reward=early_stop)
        label = f"alpha{alpha}"
        curves[f"alpha={alpha}"] = result.rewards
        save_run(out_dir, label, agent.Q, result)

        path, reached, _ = greedy_rollout(env, agent)
        fig = plot_policy(
            env,
            agent.Q,
            style=args.style,
            title=f"{map_name} — {ALGO_LABELS[args.algo]} (alpha={alpha})",
            trajectory=path if reached else None,
        )
        fig.savefig(out_dir / f"policy_{label}.png", dpi=150)
        plt.close(fig)

        if args.verbose:
            print(f"\n=== Q-table ({args.algo}, alpha={alpha}) ===")
            print(np.round(agent.Q, 2))

        tail = result.rewards[-10:] if result.rewards else [0.0]
        rows.append((alpha, len(result.rewards), float(np.mean(tail)), float(max(result.rewards))))

    curves_fig = plot_learning_curves(curves)
    curves_fig.savefig(out_dir / "learning_curves.png", dpi=150)
    plt.close(curves_fig)

    print(f"\nMap: {map_name} ({ALGO_LABELS[args.algo]}) | Results saved to: {out_dir}")
    print(f"{'alpha':>8} | {'episodes':>8} | {'mean last 10':>12} | {'best':>8}")
    print("-" * 45)
    for alpha, ep_count, mean_10, best in rows:
        print(f"{alpha:>8.2f} | {ep_count:>8d} | {mean_10:>12.2f} | {best:>8.2f}")


if __name__ == "__main__":
    main()
