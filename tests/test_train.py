"""Integration tests for Q-Learning, SARSA, and Double Q-Learning convergence."""

from pathlib import Path

import pytest

from gridworld.agent import build_agent
from gridworld.env import GridWorld
from gridworld.train import greedy_rollout, train


@pytest.mark.parametrize("algo", ["qlearning", "sarsa", "double_q"])
def test_open_5x5_converges_for_all_algorithms(algo: str):
    map_path = Path(__file__).resolve().parent.parent / "maps" / "open_5x5.json"
    env = GridWorld.from_json(map_path)
    agent = build_agent(
        algo,
        n_states=env.n_states,
        n_actions=env.n_actions,
        alpha=0.5,
        gamma=0.95,
        seed=0,
    )
    train(env, agent, episodes=300)

    _, reached, steps = greedy_rollout(env, agent, max_steps=20)
    assert reached is True
    assert steps <= 8


@pytest.mark.parametrize("algo", ["qlearning", "sarsa", "double_q"])
def test_cliff_5x10_reaches_goal_for_all_algorithms(algo: str):
    map_path = Path(__file__).resolve().parent.parent / "maps" / "cliff_5x10.json"
    env = GridWorld.from_json(map_path)
    agent = build_agent(
        algo,
        n_states=env.n_states,
        n_actions=env.n_actions,
        alpha=0.5,
        gamma=0.95,
        seed=42,
    )
    result = train(env, agent, episodes=500)
    assert len(result.rewards) == 500

    _, reached, steps = greedy_rollout(env, agent, max_steps=40)
    assert reached is True
    assert steps <= 20
