"""Unit tests for QLearningAgent, SarsaAgent, and DoubleQLearningAgent."""

import numpy as np

from gridworld.agent import DoubleQLearningAgent, QLearningAgent, SarsaAgent, build_agent


def test_single_q_update_matches_bellman_target():
    agent = QLearningAgent(n_states=4, n_actions=4, alpha=0.5, gamma=0.9, seed=0)
    agent.Q[2, 1] = 4.0  # max Q(s2) = 4.0
    # target = 1.0 + 0.9 * 4.0 = 4.6
    # Q[0, 2] = 0.0 + 0.5 * (4.6 - 0.0) = 2.3
    agent.update(state=0, action=2, reward=1.0, next_state=2, done=False)
    assert np.isclose(agent.Q[0, 2], 2.3)


def test_sarsa_update_uses_next_action_not_max():
    agent = SarsaAgent(n_states=4, n_actions=4, alpha=0.5, gamma=0.9, seed=0)
    agent.Q[2, 0] = 10.0  # max is 10.0, but next_action=3 has value 2.0
    agent.Q[2, 3] = 2.0
    # target = -1.0 + 0.9 * 2.0 = 0.8
    # Q[0, 1] = 0.0 + 0.5 * 0.8 = 0.4
    agent.update(state=0, action=1, reward=-1.0, next_state=2, next_action=3, done=False)
    assert np.isclose(agent.Q[0, 1], 0.4)


def test_double_q_updates_one_table_and_averages_q():
    agent = DoubleQLearningAgent(n_states=4, n_actions=4, alpha=0.5, gamma=0.9, seed=1)
    agent.Q1[2, 1] = 4.0
    agent.Q2[2, 1] = 6.0
    agent.update(state=0, action=2, reward=1.0, next_state=2, done=False)

    q1_updated = not np.isclose(agent.Q1[0, 2], 0.0)
    q2_updated = not np.isclose(agent.Q2[0, 2], 0.0)
    assert q1_updated != q2_updated  # Exactly one estimator updated
    assert np.allclose(agent.Q, (agent.Q1 + agent.Q2) / 2.0)


def test_terminal_q_update_ignores_future_value():
    agent = QLearningAgent(n_states=4, n_actions=4, alpha=0.5, gamma=0.9, seed=0)
    agent.Q[3, :] = 100.0
    agent.update(state=1, action=0, reward=10.0, next_state=3, done=True)
    assert np.isclose(agent.Q[1, 0], 5.0)


def test_greedy_act_selects_argmax():
    agent = QLearningAgent(n_states=2, n_actions=4, epsilon=1.0, seed=0)
    agent.Q[0] = np.array([1.0, 5.0, 2.0, 0.5])
    assert agent.act(0, greedy=True) == 1


def test_build_agent_factory():
    assert isinstance(build_agent("qlearning", 4, 4), QLearningAgent)
    assert isinstance(build_agent("sarsa", 4, 4), SarsaAgent)
    assert isinstance(build_agent("double_q", 4, 4), DoubleQLearningAgent)
