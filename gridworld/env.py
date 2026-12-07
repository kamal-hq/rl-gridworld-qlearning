"""Configurable Grid World environment with obstacles, hazards, portals, and optional slip noise."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Iterable

import numpy as np

Coord = tuple[int, int]


class GridWorld:
    """2D grid environment supporting obstacles, hazards, portal jumps, and stochastic slip."""

    ACTION_DELTAS: dict[int, Coord] = {
        0: (-1, 0),  # UP
        1: (1, 0),   # DOWN
        2: (0, 1),   # RIGHT
        3: (0, -1),  # LEFT
    }

    _PERPENDICULAR: dict[int, tuple[int, int]] = {
        0: (2, 3),
        1: (2, 3),
        2: (0, 1),
        3: (0, 1),
    }

    def __init__(
        self,
        rows: int,
        cols: int,
        start: Iterable[int],
        goal: Iterable[int],
        obstacles: Iterable[Iterable[int]] = (),
        portals: Iterable[dict[str, Any]] = (),
        hazards: Iterable[Iterable[int]] = (),
        step_reward: float = -1.0,
        goal_reward: float = 10.0,
        hazard_reward: float = -20.0,
        hazard_terminal: bool = True,
        slip_prob: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.rows = int(rows)
        self.cols = int(cols)
        start_list = list(start)
        goal_list = list(goal)
        self.start: Coord = (int(start_list[0]), int(start_list[1]))
        self.goal: Coord = (int(goal_list[0]), int(goal_list[1]))
        self.obstacles: set[Coord] = {(int(r), int(c)) for r, c in obstacles}
        self.hazards: set[Coord] = {(int(r), int(c)) for r, c in hazards}
        self.portals: dict[Coord, tuple[Coord, float]] = {}
        for p in portals:
            src = (int(p["from"][0]), int(p["from"][1]))
            dst = (int(p["to"][0]), int(p["to"][1]))
            self.portals[src] = (dst, float(p["reward"]))
        self.step_reward = float(step_reward)
        self.goal_reward = float(goal_reward)
        self.hazard_reward = float(hazard_reward)
        self.hazard_terminal = bool(hazard_terminal)
        self.slip_prob = float(slip_prob)
        self.rng = np.random.default_rng(seed)

        self.validate()
        self.agent_pos: Coord = self.start

    def seed_rng(self, seed: int | None) -> None:
        """Reset environment RNG deterministically."""
        self.rng = np.random.default_rng(seed)

    @property
    def n_states(self) -> int:
        return self.rows * self.cols

    @property
    def n_actions(self) -> int:
        return 4

    def _in_bounds(self, coord: Coord) -> bool:
        r, c = coord
        return 0 <= r < self.rows and 0 <= c < self.cols

    def to_state(self, coord: Coord) -> int:
        """Convert (row, col) coordinate to flat state index."""
        r, c = coord
        return r * self.cols + c

    def to_coord(self, state: int) -> Coord:
        """Convert flat state index to (row, col) coordinate."""
        return divmod(state, self.cols)

    def validate(self) -> None:
        """Validate grid bounds, obstacles, hazards, portals, slip_prob, and goal reachability."""
        if self.rows < 1 or self.cols < 1:
            raise ValueError("Grid dimensions must be positive.")
        if not (0.0 <= self.slip_prob < 1.0):
            raise ValueError(f"slip_prob must be in [0.0, 1.0), got {self.slip_prob}")
        if not self._in_bounds(self.start):
            raise ValueError(f"Start position {self.start} is out of bounds.")
        if not self._in_bounds(self.goal):
            raise ValueError(f"Goal position {self.goal} is out of bounds.")
        for obs in self.obstacles:
            if not self._in_bounds(obs):
                raise ValueError(f"Obstacle {obs} is out of bounds.")
        if self.start in self.obstacles:
            raise ValueError(f"Start position {self.start} cannot be on an obstacle.")
        if self.goal in self.obstacles:
            raise ValueError(f"Goal position {self.goal} cannot be on an obstacle.")
        for haz in self.hazards:
            if not self._in_bounds(haz):
                raise ValueError(f"Hazard {haz} is out of bounds.")
            if haz == self.start or haz == self.goal:
                raise ValueError(f"Hazard {haz} cannot coincide with start or goal.")
            if haz in self.obstacles:
                raise ValueError(f"Hazard {haz} cannot overlap an obstacle.")
        for src, (dst, _) in self.portals.items():
            if not self._in_bounds(src) or not self._in_bounds(dst):
                raise ValueError(f"Portal {src} -> {dst} has out-of-bounds endpoint.")
            if src in self.obstacles or dst in self.obstacles:
                raise ValueError(f"Portal {src} -> {dst} cannot lie on an obstacle.")

        if not self._is_goal_reachable():
            raise ValueError(f"Goal {self.goal} is unreachable from start {self.start}.")

    def _is_goal_reachable(self) -> bool:
        visited: set[Coord] = {self.start}
        queue: deque[Coord] = deque([self.start])
        while queue:
            r, c = queue.popleft()
            if (r, c) == self.goal:
                return True
            for dr, dc in self.ACTION_DELTAS.values():
                nxt = (r + dr, c + dc)
                if not self._in_bounds(nxt) or nxt in self.obstacles:
                    continue
                if self.hazard_terminal and nxt in self.hazards:
                    continue
                if nxt in self.portals:
                    nxt = self.portals[nxt][0]
                    if self.hazard_terminal and nxt in self.hazards:
                        continue
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def reset(self) -> int:
        """Reset agent to start position and return initial state index."""
        self.agent_pos = self.start
        return self.to_state(self.agent_pos)

    def step(self, action: int) -> tuple[int, float, bool]:
        """Execute an action (with optional perpendicular slip) and return (next_state, reward, done)."""
        if self.agent_pos == self.goal:
            return self.to_state(self.agent_pos), 0.0, True

        effective_action = int(action)
        if self.slip_prob > 0.0 and self.rng.random() < self.slip_prob:
            perp = self._PERPENDICULAR[effective_action]
            effective_action = int(perp[int(self.rng.integers(0, 2))])

        dr, dc = self.ACTION_DELTAS[effective_action]
        nxt = (self.agent_pos[0] + dr, self.agent_pos[1] + dc)

        if not self._in_bounds(nxt) or nxt in self.obstacles:
            return self.to_state(self.agent_pos), self.step_reward, False

        if nxt in self.portals:
            dst, portal_reward = self.portals[nxt]
            self.agent_pos = dst
            done = self.agent_pos == self.goal
            return self.to_state(self.agent_pos), portal_reward, done

        self.agent_pos = nxt
        if self.agent_pos in self.hazards:
            return self.to_state(self.agent_pos), self.hazard_reward, self.hazard_terminal
        if self.agent_pos == self.goal:
            return self.to_state(self.agent_pos), self.goal_reward, True
        return self.to_state(self.agent_pos), self.step_reward, False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GridWorld":
        """Construct a GridWorld from a configuration dictionary."""
        return cls(
            rows=data["rows"],
            cols=data["cols"],
            start=data["start"],
            goal=data["goal"],
            obstacles=data.get("obstacles", ()),
            portals=data.get("portals", ()),
            hazards=data.get("hazards", ()),
            step_reward=data.get("step_reward", -1.0),
            goal_reward=data.get("goal_reward", 10.0),
            hazard_reward=data.get("hazard_reward", -20.0),
            hazard_terminal=data.get("hazard_terminal", True),
            slip_prob=data.get("slip_prob", 0.0),
            seed=data.get("seed"),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "GridWorld":
        """Load a GridWorld configuration from a JSON file."""
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
