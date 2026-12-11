# AI-assisted (Assignment 2): discrete PSO and ACO allocators for idle-robot job assignment.
"""Swarm allocators (stdlib + NumPy). Priority picks jobs; swarm picks who.

One non-emergency per pickup; emergencies bypass that limit but still reserve the pickup.
"""

import math

import numpy as np

from factory_bot.scheduler import waiting_in_order

PSO_SWARM, PSO_ITERS, PSO_W, PSO_C1, PSO_C2 = 16, 50, 0.72, 1.4, 1.4
ACO_ANTS, ACO_ITERS, ACO_RHO, ACO_ALPHA, ACO_BETA, ACO_Q = 16, 40, 0.45, 1.0, 2.0, 1.0
ACO_TAU_FLOOR = 0.05


def _chosen_jobs(jobs, n_robots, busy_pickups):
    busy, seen, out = busy_pickups or (), set(), []
    for job in waiting_in_order(jobs):
        if job.priority != "emergency" and (job.pickup in busy or job.pickup in seen):
            continue
        seen.add(job.pickup)
        out.append(job)
        if len(out) >= n_robots:
            break
    return out


def _fitness(pairs, cost_fn):
    return sum(cost_fn(r, j) for r, j in pairs) - 1000.0 * len(pairs)


def _decode(keys, robots, jobs, cost_fn):
    order = [robots[i] for i in np.argsort(np.asarray(keys, dtype=float))]
    return [(r, j) for r, j in zip(order, jobs) if not math.isinf(cost_fn(r, j))]


def _greedy_keys(robots, chosen, cost):
    free, order = list(robots), []
    for job in chosen:
        b = min(free, key=lambda r: cost(r, job))
        order.append(None if math.isinf(cost(b, job)) else b)
        if order[-1]:
            free.remove(b)
    order = [o or free.pop(0) for o in order] + free
    n = len(robots)
    return np.array([order.index(r) / max(n, 1) for r in robots], dtype=float)


def assign_pso(idle_robots, jobs, cost, seed=0, busy_pickups=None, iters=None):
    """Search robot permutations with PSO, retaining greedy on the selected jobs.

    Priority and pickup occupancy select this batch; remaining jobs stay queued.
    Random keys encode robot order, and stagnation restarts preserve exploration.
    """
    robots = list(idle_robots)
    chosen = _chosen_jobs(jobs, len(robots), busy_pickups)
    if not chosen or not robots:
        return []
    rng, n = np.random.RandomState(seed), len(robots)
    n_iters = PSO_ITERS if iters is None else iters
    swarm, vel = rng.rand(PSO_SWARM, n), rng.randn(PSO_SWARM, n) * 0.1
    swarm[0] = _greedy_keys(robots, chosen, cost)
    def fit(pos):
        return _fitness(_decode(pos, robots, chosen, cost), cost)
    pbest, pfit = swarm.copy(), np.array([fit(p) for p in swarm])
    g_i = int(np.argmin(pfit))
    gbest, gfit = pbest[g_i].copy(), float(pfit[g_i])
    stale = 0
    for _ in range(n_iters):
        r1, r2 = rng.rand(PSO_SWARM, n), rng.rand(PSO_SWARM, n)
        vel = PSO_W * vel + PSO_C1 * r1 * (pbest - swarm) + PSO_C2 * r2 * (gbest - swarm)
        swarm = np.clip(swarm + vel, 0.0, 1.0)
        swarm[0] = _greedy_keys(robots, chosen, cost)
        improved = False
        for i, pos in enumerate(swarm):
            f = fit(pos)
            if f < pfit[i]:
                pbest[i], pfit[i] = pos.copy(), f
                if f < gfit:
                    gbest, gfit, improved = pos.copy(), f, True
        stale = 0 if improved else stale + 1
        if stale >= 8:
            swarm[1:] = rng.rand(PSO_SWARM - 1, n)
            vel[1:] *= 0.5
            stale = 0
    return _decode(gbest, robots, chosen, cost)


def assign_aco(idle_robots, jobs, cost, seed=0, busy_pickups=None, iters=None):
    """Assign the selected batch with pheromone-weighted ants in random job order.

    Reinforce low cost and completed assignments; a floor preserves exploration.
    Jobs beyond this batch stay queued for the next idle-robot allocation.
    """
    robots = list(idle_robots)
    chosen = _chosen_jobs(jobs, len(robots), busy_pickups)
    if not chosen or not robots:
        return []
    rng = np.random.RandomState(seed)
    n_r, n_j = len(robots), len(chosen)
    n_iters = ACO_ITERS if iters is None else iters
    tau, heuristic = np.ones((n_r, n_j)), np.zeros((n_r, n_j))
    for i, r in enumerate(robots):
        for j, job in enumerate(chosen):
            c = cost(r, job)
            heuristic[i, j] = 0.0 if math.isinf(c) else 1.0 / (c + 1e-6)
    best_pairs, best_fit = [], math.inf

    def build():
        pairs, used_r = [], set()
        for j in rng.permutation(n_j):
            weights = [
                (
                    0.0
                    if i in used_r or heuristic[i, j] <= 0.0
                    else (tau[i, j] ** ACO_ALPHA) * (heuristic[i, j] ** ACO_BETA)
                )
                for i in range(n_r)
            ]
            total = sum(weights)
            if total <= 0.0:
                continue
            pick, acc, chosen_i = rng.rand() * total, 0.0, None
            for i, w in enumerate(weights):
                acc += w
                if acc >= pick:
                    chosen_i = i
                    break
            if chosen_i is None:
                continue
            used_r.add(chosen_i)
            pairs.append((robots[chosen_i], chosen[j]))
        return pairs

    def deposit_amount(pairs):
        return ACO_Q / (sum(cost(r, j) for r, j in pairs) + 1000.0 * (n_j - len(pairs)) + 1e-6)

    for _ in range(n_iters):
        ants = [build() for _ in range(ACO_ANTS)]
        tau = np.maximum(tau * (1.0 - ACO_RHO), ACO_TAU_FLOOR)
        for pairs in ants:
            f = _fitness(pairs, cost)
            if f < best_fit:
                best_pairs, best_fit = pairs, f
            if pairs:
                d = deposit_amount(pairs)
                for r, job in pairs:
                    tau[robots.index(r), chosen.index(job)] += d
        if best_pairs:
            d = deposit_amount(best_pairs)
            for r, job in best_pairs:
                tau[robots.index(r), chosen.index(job)] += d
    return best_pairs
