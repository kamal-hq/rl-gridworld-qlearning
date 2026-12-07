"""Training loop and greedy rollout helpers for tabular RL agents."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .agent import BaseAgent, SarsaAgent
from .env import Coord, GridWorld


@dataclass
class TrainingResult:
    """Summary of episode rewards, step counts, early-stopping status, and hazard hits."""

    rewards: list[float]
    steps: list[int]
    stopped_early: bool
    hazard_hits: int = 0


def train(
    env: GridWorld,
    agent: BaseAgent,
    episodes: int,
    max_steps: int = 500,
    early_stop_reward: float | None = None,
    window: int = 30,
) -> TrainingResult:
    """Train a Q-Learning, SARSA, or Double Q-Learning agent on GridWorld."""
    rewards: list[float] = []
    steps_per_ep: list[int] = []
    recent: deque[float] = deque(maxlen=window)
    stopped_early = False
    hazard_hits = 0
    is_sarsa = isinstance(agent, SarsaAgent)

    for _ in range(episodes):
        state = env.reset()
        total_reward = 0.0
        steps = 0
        action = agent.act(state) if is_sarsa else 0

        for _ in range(max_steps):
            if not is_sarsa:
                action = agent.act(state)
            next_state, reward, done = env.step(action)
            if env.agent_pos in env.hazards:
                hazard_hits += 1

            if is_sarsa:
                next_action = agent.act(next_state)
                agent.update(state, action, reward, next_state, next_action, done)
                action = next_action
            else:
                agent.update(state, action, reward, next_state, done)  # type: ignore[call-arg]

            state = next_state
            total_reward += reward
            steps += 1
            if done:
                break

        rewards.append(total_reward)
        steps_per_ep.append(steps)
        recent.append(total_reward)
        agent.decay_epsilon()

        if (
            early_stop_reward is not None
            and len(recent) == window
            and float(np.mean(recent)) > early_stop_reward
        ):
            stopped_early = True
            break

    return TrainingResult(
        rewards=rewards,
        steps=steps_per_ep,
        stopped_early=stopped_early,
        hazard_hits=hazard_hits,
    )


def greedy_rollout(
    env: GridWorld,
    agent: BaseAgent,
    max_steps: int = 200,
) -> tuple[list[Coord], bool, int]:
    """Evaluate the learned greedy policy deterministically without slip noise."""
    saved_slip = env.slip_prob
    env.slip_prob = 0.0
    try:
        state = env.reset()
        path: list[Coord] = [env.agent_pos]
        done = False
        steps = 0
        visited_states = {state}

        while not done and steps < max_steps:
            action = agent.act(state, greedy=True)
            next_state, _, done = env.step(action)
            path.append(env.agent_pos)
            steps += 1
            if next_state in visited_states and not done:
                break
            visited_states.add(next_state)
            state = next_state

        reached_goal = env.agent_pos == env.goal
        return path, reached_goal, steps
    finally:
        env.slip_prob = saved_slip
