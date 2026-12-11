import math

import pytest

from factory_bot.routes import (
    Route, mirrored_progress, reverse_after_patience, retreat_step_allowed)


def test_mirrored_progress_same_pose_opposite_direction():
    route = Route([[0, 0], [4, 0]], speed=1.0)
    progress = 2.0
    x, y, yaw = route.at(progress)
    reversed_p = mirrored_progress(progress, route)
    rx, ry, ryaw = route.at(reversed_p)
    assert (rx, ry) == pytest.approx((x, y))
    assert yaw == pytest.approx(0.0)
    assert ryaw == pytest.approx(math.pi)
    assert route.at(progress + 0.1)[0] > x
    assert route.at(reversed_p + 0.1)[0] < x


def test_patience_zero_never_turns():
    route = Route([[0, 0], [4, 0]], speed=1.0)
    progress, turned = reverse_after_patience(2.0, route, 0.0, 1e9)
    assert progress == 2.0 and not turned


def test_turns_exactly_once_per_patience_period():
    route = Route([[0, 0], [4, 0]], speed=1.0)
    progress, patience, wait_started, turns = 2.0, 8.0, 0.0, 0
    for step in range(1, 41):  # now = 0.5 .. 20.0
        now = step * 0.5
        waited = now - wait_started
        progress, turned = reverse_after_patience(progress, route, patience, waited)
        if turned:
            turns += 1
            wait_started = now  # waiting clock restarts after a turn
    assert turns == 2  # waited>8 at 8.5 and again at 17.0; not a third before 20


def test_retreat_moves_away_until_robot_outside_give_way():
    route = Route([[0, 0], [10, 0]], speed=0.35)
    dt, give_way = 0.2, 1.7
    progress = mirrored_progress(5.0 / 0.35, route)  # at x=5, now heading -x
    robot = [(5.0 + 1.2, 0.0)]                       # 1.2 m ahead of the old forward step
    moved = 0
    for _ in range(100):
        cur = route.at(progress)[:2]
        nxt = route.at(progress + dt)[:2]
        if math.hypot(robot[0][0] - nxt[0], robot[0][1] - nxt[1]) >= give_way:
            break
        assert retreat_step_allowed(cur, nxt, robot, give_way)
        progress += dt
        moved += 1
    else:
        raise AssertionError("robot never left give_way")
    assert moved > 0
    assert route.at(progress)[0] < 5.0


def test_retreat_refused_with_robots_on_both_sides():
    assert not retreat_step_allowed(
        (5.0, 0.0), (4.93, 0.0), [(6.2, 0.0), (3.8, 0.0)], 1.7)


def test_patience_zero_never_retreats():
    route = Route([[0, 0], [4, 0]], speed=1.0)
    # without a turn there is no retreating mode; patience 0 never turns
    assert reverse_after_patience(2.0, route, 0.0, 1e9)[1] is False
