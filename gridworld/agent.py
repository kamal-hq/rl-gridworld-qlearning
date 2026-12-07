"""Tabular reinforcement learning agents: Q-Learning, SARSA, and Double Q-Learning."""

from __future__ import annotations

from typing import Any

import numpy as np


class BaseAgent:
    """Shared base class for tabular epsilon-greedy value-based RL agents."""

    Q: np.ndarray

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.5,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        min_epsilon: float = 0.01,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.min_epsilon = float(min_epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.rng = np.random.default_rng(seed)

    def _select_from_row(self, q_row: np.ndarray, greedy: bool) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        max_val = np.max(q_row)
        best_actions = np.flatnonzero(q_row == max_val)
        return int(self.rng.choice(best_actions))

    def act(self, state: int, greedy: bool = False) -> int:
        """Choose an action using epsilon-greedy (or purely greedy) selection."""
        return self._select_from_row(self.Q[state], greedy=greedy)

    def decay_epsilon(self) -> None:
        """Decay exploration rate down to min_epsilon."""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def policy(self) -> np.ndarray:
        """Return greedy action index for each state."""
        return np.argmax(self.Q, axis=1)

    def values(self) -> np.ndarray:
        """Return state value V(s) = max_a Q(s, a) for each state."""
        return np.max(self.Q, axis=1)


class QLearningAgent(BaseAgent):
    """Off-policy tabular Q-learning agent."""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.5,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        min_epsilon: float = 0.01,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:
        super().__init__(n_states, n_actions, alpha, gamma, epsilon, min_epsilon, epsilon_decay, seed)
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> None:
        """Apply the standard off-policy Q-learning temporal-difference update."""
        target = float(reward) if done else float(reward) + self.gamma * float(np.max(self.Q[next_state]))
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])


class SarsaAgent(BaseAgent):
    """On-policy tabular SARSA agent."""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.5,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        min_epsilon: float = 0.01,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:
        super().__init__(n_states, n_actions, alpha, gamma, epsilon, min_epsilon, epsilon_decay, seed)
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        next_action: int,
        done: bool,
    ) -> None:
        """Apply the on-policy SARSA update using the next selected action."""
        target = float(reward) if done else float(reward) + self.gamma * float(self.Q[next_state, next_action])
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])


class DoubleQLearningAgent(BaseAgent):
    """Double Q-Learning agent maintaining two decoupled estimators to reduce maximization bias."""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.5,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        min_epsilon: float = 0.01,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:
        super().__init__(n_states, n_actions, alpha, gamma, epsilon, min_epsilon, epsilon_decay, seed)
        self.Q1 = np.zeros((n_states, n_actions), dtype=np.float64)
        self.Q2 = np.zeros((n_states, n_actions), dtype=np.float64)

    @property
    def Q(self) -> np.ndarray:
        """Combined average action-value table across both estimators."""
        return (self.Q1 + self.Q2) / 2.0

    def act(self, state: int, greedy: bool = False) -> int:
        """Select action using the sum of both Q-tables."""
        return self._select_from_row(self.Q1[state] + self.Q2[state], greedy=greedy)

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> None:
        """Randomly update Q1 using Q2's evaluation or Q2 using Q1's evaluation."""
        if self.rng.random() < 0.5:
            best_a = int(np.argmax(self.Q1[next_state]))
            target = float(reward) if done else float(reward) + self.gamma * float(self.Q2[next_state, best_a])
            self.Q1[state, action] += self.alpha * (target - self.Q1[state, action])
        else:
            best_a = int(np.argmax(self.Q2[next_state]))
            target = float(reward) if done else float(reward) + self.gamma * float(self.Q1[next_state, best_a])
            self.Q2[state, action] += self.alpha * (target - self.Q2[state, action])


def build_agent(algo: str, n_states: int, n_actions: int, **kwargs: Any) -> BaseAgent:
    """Factory creating Q-Learning, SARSA, or Double Q-Learning agents."""
    key = algo.strip().lower()
    if key == "qlearning":
        return QLearningAgent(n_states, n_actions, **kwargs)
    if key == "sarsa":
        return SarsaAgent(n_states, n_actions, **kwargs)
    if key == "double_q":
        return DoubleQLearningAgent(n_states, n_actions, **kwargs)
    raise ValueError(f"Unknown algorithm: {algo!r}. Expected 'qlearning', 'sarsa', or 'double_q'.")
