# AI-assisted (Assignment 2): unit tests for PSO/ACO allocators and one-per-pickup.
"""ROS-free tests that fail if swarm learning / greedy seeding is removed."""

import math
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from factory_bot.scheduler import Job, assign, waiting_in_order
from factory_bot import swarm as swarm_mod
from factory_bot.swarm import (
    _chosen_jobs,
    _fitness,
    assign_aco,
    assign_pso,
)

WHERE = {
    "A": 0.0,
    "B": 8.0,
    "C": 12.0,
    "D": 20.0,
    "E": 3.0,
    "F": 15.0,
    "G": 5.0,
    "H": 18.0,
    "I": 1.0,
    "J": 11.0,
}


def cost_from(positions, stations=None):
    stations = stations or WHERE
    return lambda robot, job: abs(positions[robot] - stations[job.pickup])


def total(pairs, cost):
    return sum(cost(r, j) for r, j in pairs)


def _opt_bitmask(robots, jobs, cost):
    """Exact min-cost assignment of |jobs| distinct robots (bitmask DP)."""
    n, m = len(robots), len(jobs)
    assert m <= n
    inf = 1e18
    dp = [inf] * (1 << n)
    dp[0] = 0.0
    for mask in range(1 << n):
        k = bin(mask).count("1")
        if k >= m:
            continue
        for i, r in enumerate(robots):
            if mask & (1 << i):
                continue
            c = cost(r, jobs[k])
            if math.isinf(c):
                continue
            dp[mask | (1 << i)] = min(dp[mask | (1 << i)], dp[mask] + c)
    best = min(dp[mask] for mask in range(1 << n) if bin(mask).count("1") == m)
    return best if best < inf / 2 else math.inf


def test_pso_aco_rates_vs_optimal_and_greedy_on_20_seeds():
    robots = ["robot1", "robot2", "robot3"]
    rng = np.random.RandomState(0)
    pso_eq = aco_eq = 0
    for seed in range(20):
        positions = {r: float(rng.uniform(0, 20)) for r in robots}
        n_jobs = int(rng.randint(1, 6))
        stations = list(WHERE)[:5]
        rng.shuffle(stations)
        jobs = [
            Job(
                f"j{i}",
                stations[i],
                "Z",
                ["routine", "urgent", "emergency"][int(rng.randint(0, 3))],
                created=float(i),
            )
            for i in range(n_jobs)
        ]
        cost = cost_from(positions)
        greedy = assign(robots, jobs, cost, "greedy")
        optimal = assign(robots, jobs, cost, "optimal")
        pso = assign_pso(robots, jobs, cost, seed=seed)
        aco = assign_aco(robots, jobs, cost, seed=seed)
        for pairs in (pso, aco):
            assert len(pairs) == min(len(robots), len(jobs))
            assert len({r for r, _ in pairs}) == len(pairs)
            assert {j.id for _, j in pairs} == {
                j.id for j in waiting_in_order(jobs)[:len(robots)]
            }
            assert all(not math.isinf(cost(r, j)) for r, j in pairs)
            assert total(pairs, cost) <= total(greedy, cost) + 1e-9
        # Feed completed batches back to the real allocator; every queued job must run once.
        for allocator in (assign_pso, assign_aco):
            pending = [replace(j) for j in jobs]
            assigned = []
            for _ in range(len(jobs)):
                batch = allocator(robots, pending, cost, seed=seed)
                assigned.extend(j.id for _, j in batch)
                for _, job in batch:
                    job.state = "DELIVERED"
            assert Counter(assigned) == Counter(j.id for j in jobs)
        if abs(total(pso, cost) - total(optimal, cost)) < 1e-9:
            pso_eq += 1
        if abs(total(aco, cost) - total(optimal, cost)) < 1e-9:
            aco_eq += 1
    print(f"PSO match optimal: {pso_eq}/20, ACO match optimal: {aco_eq}/20")
    assert pso_eq >= 19 and aco_eq >= 19


def test_pso_never_worse_than_greedy_and_velocity_helps():
    """Greedy-seeded PSO ≤ greedy; velocity updates beat iters=0 on several seeds."""
    robots = [f"robot{i}" for i in range(1, 7)]
    pickups = list("ABCDEF")
    rng = np.random.RandomState(1)
    improved = 0
    for seed in range(12):
        jobs = [Job(f"j{i}", pickups[i], "Z", "routine", created=float(i)) for i in range(6)]
        # Costs where greedy is short-sighted on the first job.
        base = {(r, j.id): float(rng.uniform(8, 35)) for r in robots for j in jobs}
        for i, r in enumerate(robots):
            base[(r, jobs[(i + 1) % 6].id)] = 1.0 + 0.1 * i
        base[(robots[0], jobs[0].id)] = 0.5  # greedy trap
        base[(robots[5], jobs[0].id)] = 12.0

        def cost(robot, job, b=base):
            return b[(robot, job.id)]

        chosen = _chosen_jobs(jobs, 6, None)
        greedy_pairs = []
        free = list(robots)
        for job in chosen:
            b = min(free, key=lambda r: cost(r, job))
            if not math.isinf(cost(b, job)):
                greedy_pairs.append((b, job))
                free.remove(b)
        pso = assign_pso(robots, jobs, cost, seed=seed)
        assert _fitness(pso, cost) <= _fitness(greedy_pairs, cost) + 1e-9
        init = assign_pso(robots, jobs, cost, seed=seed, iters=0)
        # iters < stagnation reseed (8): improvement must come from the velocity update.
        final = assign_pso(robots, jobs, cost, seed=seed, iters=7)
        if _fitness(final, cost) < _fitness(init, cost) - 1e-9:
            improved += 1
    assert improved >= 3, f"velocity helped on only {improved}/12 seeds"
    print(f"PSO velocity improved init before reseed: {improved}/12")


def test_aco_pheromone_learning_beats_alpha_zero_on_10x10():
    """Mean gap to DP optimum must be clearly below ACO_ALPHA=0 (pins pheromone use)."""
    robots = [f"robot{i}" for i in range(1, 11)]
    rng = np.random.RandomState(7)
    gaps_real, gaps_a0 = [], []
    for s in range(10):
        pos = {r: (float(rng.uniform(0, 20)), float(rng.uniform(0, 20))) for r in robots}
        jobs = [Job(f"j{i}", f"P{i}", "Z", "routine", created=float(i)) for i in range(10)]
        stations = {
            f"P{i}": (float(rng.uniform(0, 20)), float(rng.uniform(0, 20))) for i in range(10)
        }

        def cost(robot, job, p=pos, st=stations):
            return math.hypot(p[robot][0] - st[job.pickup][0], p[robot][1] - st[job.pickup][1])

        opt = _opt_bitmask(robots, jobs, cost)
        real = assign_aco(robots, jobs, cost, seed=s)
        gaps_real.append(total(real, cost) - opt)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(swarm_mod, "ACO_ALPHA", 0.0)
            a0 = assign_aco(robots, jobs, cost, seed=s)
        gaps_a0.append(total(a0, cost) - opt)
    mean_r, mean_a0 = float(np.mean(gaps_real)), float(np.mean(gaps_a0))
    print(f"ACO 10x10 mean gap real={mean_r:.3f} alpha0={mean_a0:.3f}")
    assert mean_r < 0.5 * mean_a0 or mean_r < 0.25


def test_one_robot_per_pickup_and_emergency_marks_seen():
    robots = ["robot1", "robot2", "robot3"]
    # C@12: robot1 is 2 m away, robot2 is 6 m (review scenario).
    cost = cost_from({"robot1": 10.0, "robot2": 6.0, "robot3": 0.0})
    for mode in ("pso", "aco"):
        jobs = [
            Job("e1", "C", "A", "emergency", created=0.0),
            Job("r1", "C", "B", "routine", created=1.0),
        ]
        pairs = assign(robots, jobs, cost, mode, busy_pickups=set())
        assert len(pairs) == 1 and pairs[0][1].id == "e1" and pairs[0][0] == "robot1"
        jobs2 = [
            Job("e1", "C", "A", "emergency", created=0.0),
            Job("e2", "C", "B", "emergency", created=1.0),
        ]
        pairs2 = assign(robots, jobs2, cost, mode, busy_pickups=set())
        assert {j.id for _, j in pairs2} == {"e1", "e2"}


def test_pso_aco_deterministic_and_inf_never_chosen():
    jobs = [Job("j1", "B", "A"), Job("j2", "D", "A")]
    cost = cost_from({"robot1": 9.0, "robot2": 0.0, "robot3": 15.0})
    assert [
        (r, j.id) for r, j in assign_pso(["robot1", "robot2", "robot3"], jobs, cost, seed=7)
    ] == [(r, j.id) for r, j in assign_pso(["robot1", "robot2", "robot3"], jobs, cost, seed=7)]

    def inf_cost(robot, job):
        return math.inf if robot == "robot1" and job.id == "j1" else 1.0

    for mode in ("pso", "aco"):
        pairs = assign(
            ["robot1", "robot2"], [Job("j1", "A", "B"), Job("j2", "B", "A")], inf_cost, mode
        )
        assert not any(r == "robot1" and j.id == "j1" for r, j in pairs)
