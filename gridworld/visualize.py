"""Visualization utilities for learned policies, algorithm comparisons, and learning curves."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .env import Coord, GridWorld

_UNICODE_ARROWS = {0: "\u2191", 1: "\u2193", 2: "\u2192", 3: "\u2190"}
_QUIVER_VECTORS = {0: (-0.3, 0.0), 1: (0.3, 0.0), 2: (0.0, 0.3), 3: (0.0, -0.3)}


def _format_reward(val: float) -> str:
    return f"{int(val)}" if float(val).is_integer() else f"{val:.1f}"


def _draw_policy_on_ax(
    ax: Axes,
    fig: Figure,
    env: GridWorld,
    Q: np.ndarray,
    style: str = "text",
    title: str | None = None,
    trajectory: list[Coord] | None = None,
) -> None:
    if style not in ("text", "quiver"):
        raise ValueError(f"Unsupported plot style: {style!r}. Use 'text' or 'quiver'.")

    values = np.max(Q, axis=1).reshape((env.rows, env.cols))
    policy = np.argmax(Q, axis=1).reshape((env.rows, env.cols))
    cmap = "viridis" if style == "text" else "plasma"

    im = ax.imshow(values, interpolation="nearest", cmap=cmap, origin="upper")

    for r in range(env.rows):
        for c in range(env.cols):
            coord = (r, c)
            if coord in env.obstacles:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, color="black"))
                ax.text(c, r, "X", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
            elif coord in env.hazards:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, color="#991b1b"))
                lbl = f"!\n{_format_reward(env.hazard_reward)}"
                ax.text(c, r, lbl, ha="center", va="center", color="#fecaca", fontsize=9, fontweight="bold")
            elif coord == env.start:
                ax.text(c, r, "S", ha="center", va="center", color="red", fontsize=12, fontweight="bold")
            elif coord == env.goal:
                lbl = f"G\n+{_format_reward(env.goal_reward)}"
                ax.text(c, r, lbl, ha="center", va="center", color="cyan", fontsize=10, fontweight="bold")
            elif coord in env.portals:
                dst, p_reward = env.portals[coord]
                sign = "+" if p_reward >= 0 else ""
                ax.text(
                    c, r, f"{sign}{_format_reward(p_reward)}",
                    ha="center", va="center", color="yellow", fontsize=10, fontweight="bold",
                )
                ax.annotate(
                    "",
                    xy=(dst[1], dst[0]),
                    xycoords="data",
                    xytext=(c, r),
                    textcoords="data",
                    arrowprops=dict(arrowstyle="->", color="yellow", lw=2),
                )
            else:
                action = int(policy[r, c])
                if style == "text":
                    ax.text(
                        c, r, _UNICODE_ARROWS[action],
                        ha="center", va="center", color="white", fontsize=13,
                    )
                else:
                    dr, dc = _QUIVER_VECTORS[action]
                    ax.quiver(c, r, dc, dr, angles="xy", scale_units="xy", scale=1, color="white")

    if trajectory and len(trajectory) > 1:
        xs = [c for _, c in trajectory]
        ys = [r for r, _ in trajectory]
        ax.plot(xs, ys, color="#fde047", linewidth=2.2, alpha=0.85)

    ax.set_xticks(np.arange(env.cols))
    ax.set_yticks(np.arange(env.rows))
    ax.set_xticklabels(np.arange(env.cols))
    ax.set_yticklabels(np.arange(env.rows))
    ax.xaxis.tick_top()

    ax.set_title(title or f"State Values & Policy ({style})", pad=14)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_policy(
    env: GridWorld,
    Q: np.ndarray,
    style: str = "text",
    title: str | None = None,
    trajectory: list[Coord] | None = None,
) -> Figure:
    """Render state values V(s) as a heatmap with optimal policy arrows."""
    fig, ax = plt.subplots(figsize=(max(6.0, env.cols * 0.75), max(5.2, env.rows * 0.75)))
    _draw_policy_on_ax(ax, fig, env, Q, style=style, title=title, trajectory=trajectory)
    fig.tight_layout()
    return fig


def plot_comparison_policies(
    env: GridWorld,
    q_tables: dict[str, np.ndarray],
    trajectories: dict[str, list[Coord]] | None = None,
    style: str = "text",
) -> Figure:
    """Render side-by-side policy heatmaps across multiple algorithms."""
    count = len(q_tables)
    fig, axes = plt.subplots(
        1,
        count,
        figsize=(max(5.2, env.cols * 0.62) * count, max(4.6, env.rows * 0.75)),
    )
    if count == 1:
        axes = [axes]
    for ax, (name, q_table) in zip(axes, q_tables.items()):
        traj = trajectories.get(name) if trajectories else None
        _draw_policy_on_ax(ax, fig, env, q_table, style=style, title=name, trajectory=traj)
    fig.tight_layout()
    return fig


def plot_learning_curves(results: dict[str, list[float]], moving_avg: int = 10) -> Figure:
    """Plot raw episode rewards (faint) and smoothed moving averages across runs."""
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for label, rewards in results.items():
        episodes = np.arange(1, len(rewards) + 1)
        arr = np.asarray(rewards, dtype=np.float64)
        line = ax.plot(episodes, arr, alpha=0.25, linewidth=1.0)[0]
        color = line.get_color()
        if len(arr) >= moving_avg and moving_avg > 1:
            kernel = np.ones(moving_avg) / moving_avg
            smoothed = np.convolve(arr, kernel, mode="valid")
            ax.plot(
                episodes[moving_avg - 1:],
                smoothed,
                color=color,
                linewidth=2.0,
                label=f"{label} (MA-{moving_avg})",
            )
        else:
            ax.plot(episodes, arr, color=color, linewidth=2.0, label=label)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Learning Curves")
    ax.legend()
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    return fig
