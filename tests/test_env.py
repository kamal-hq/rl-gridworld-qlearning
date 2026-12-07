"""Unit tests for GridWorld environment mechanics, hazards, slip noise, and validation."""

import pytest

from gridworld.env import GridWorld


def test_wall_bump_keeps_position_with_step_reward():
    env = GridWorld(rows=4, cols=4, start=(0, 0), goal=(3, 3))
    env.reset()
    next_state, reward, done = env.step(0)  # UP from top border
    assert env.to_coord(next_state) == (0, 0)
    assert reward == -1.0
    assert done is False


def test_obstacle_blocks_movement():
    env = GridWorld(rows=4, cols=4, start=(0, 0), goal=(3, 3), obstacles=[(0, 1)])
    env.reset()
    next_state, reward, done = env.step(2)  # RIGHT into obstacle
    assert env.to_coord(next_state) == (0, 0)
    assert reward == -1.0
    assert done is False


def test_portal_teleports_and_grants_reward():
    env = GridWorld(
        rows=4,
        cols=4,
        start=(0, 0),
        goal=(3, 3),
        portals=[{"from": [0, 1], "to": [2, 2], "reward": 5.0}],
    )
    env.reset()
    next_state, reward, done = env.step(2)  # RIGHT onto portal
    assert env.to_coord(next_state) == (2, 2)
    assert reward == 5.0
    assert done is False


def test_reaching_goal_sets_done():
    env = GridWorld(rows=3, cols=3, start=(2, 1), goal=(2, 2), goal_reward=10.0)
    env.reset()
    next_state, reward, done = env.step(2)  # RIGHT onto goal
    assert env.to_coord(next_state) == (2, 2)
    assert reward == 10.0
    assert done is True


def test_hazard_applies_penalty_and_terminates_when_configured():
    env = GridWorld(
        rows=3,
        cols=3,
        start=(0, 0),
        goal=(2, 2),
        hazards=[(0, 1)],
        hazard_reward=-20.0,
        hazard_terminal=True,
    )
    env.reset()
    next_state, reward, done = env.step(2)  # RIGHT onto hazard
    assert env.to_coord(next_state) == (0, 1)
    assert reward == -20.0
    assert done is True


def test_stochastic_slip_produces_perpendicular_moves():
    env = GridWorld(
        rows=5,
        cols=5,
        start=(2, 2),
        goal=(4, 4),
        slip_prob=0.5,
        seed=42,
    )
    landed = set()
    for _ in range(40):
        env.reset()
        nxt, _, _ = env.step(2)  # Intended RIGHT -> slips UP or DOWN on occasion
        landed.add(env.to_coord(nxt))
    assert (2, 3) in landed
    assert len(landed & {(1, 2), (3, 2)}) >= 1


def test_validate_rejects_unreachable_goal():
    with pytest.raises(ValueError, match="unreachable"):
        GridWorld(
            rows=3,
            cols=3,
            start=(0, 0),
            goal=(2, 2),
            obstacles=[(0, 1), (1, 0), (1, 1)],
        )


def test_validate_rejects_terminal_hazards_sealing_goal():
    with pytest.raises(ValueError, match="unreachable"):
        GridWorld(
            rows=3,
            cols=3,
            start=(0, 0),
            goal=(2, 2),
            hazards=[(0, 1), (1, 0)],
            hazard_terminal=True,
        )


def test_validate_rejects_start_on_obstacle():
    with pytest.raises(ValueError, match="obstacle"):
        GridWorld(rows=3, cols=3, start=(0, 0), goal=(2, 2), obstacles=[(0, 0)])
