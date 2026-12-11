# AI-assisted (Assignment 2): ROS-free greedy/PSO/ACO vs exact optimum benchmark
"""NxN assignment: greedy/PSO/ACO vs bitmask DP (same exact method as test_swarm)."""
import argparse, csv, math, time
from pathlib import Path
import numpy as np
from factory_bot.scheduler import Job, assign
from factory_bot.swarm import assign_aco, assign_pso


def opt_bitmask(robots, jobs, cost):
    """Exact min-cost assignment (test_swarm._opt_bitmask)."""
    n, m, inf = len(robots), len(jobs), 1e18
    dp = [inf] * (1 << n); dp[0] = 0.0
    for mask in range(1 << n):
        k = bin(mask).count("1")
        if k >= m: continue
        for i, r in enumerate(robots):
            if mask & (1 << i): continue
            c = cost(r, jobs[k])
            if not math.isinf(c):
                dp[mask | (1 << i)] = min(dp[mask | (1 << i)], dp[mask] + c)
    return min(dp[m_] for m_ in range(1 << n) if bin(m_).count("1") == m)


def make_case(n, seed):
    """N robots × N jobs, 2-D Euclidean costs (test_swarm 10×10 style)."""
    rng = np.random.RandomState(seed)
    robots = [f"robot{i}" for i in range(1, n + 1)]
    pos = {r: (float(rng.uniform(0, 20)), float(rng.uniform(0, 20))) for r in robots}
    st = {f"P{i}": (float(rng.uniform(0, 20)), float(rng.uniform(0, 20))) for i in range(n)}
    jobs = [Job(f"j{i}", f"P{i}", "Z", "routine", created=float(i)) for i in range(n)]
    return robots, jobs, lambda r, j: math.hypot(pos[r][0] - st[j.pickup][0], pos[r][1] - st[j.pickup][1])


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=""); ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    out = Path(a.out) if a.out else root / "results/assignment2/allocation_quality.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, tot = [], lambda pairs, c: sum(c(r, j) for r, j in pairs)
    for n in (3, 6, 10):
        for seed in range(a.seeds):
            robots, jobs, cost = make_case(n, seed)
            def run(fn):
                t0 = time.perf_counter(); v = fn(); return v, time.perf_counter() - t0
            opt, to = run(lambda: opt_bitmask(robots, jobs, cost))
            g, tg = run(lambda: assign(robots, jobs, cost, "greedy"))
            p, tp = run(lambda: assign_pso(robots, jobs, cost, seed=seed))
            c, ta = run(lambda: assign_aco(robots, jobs, cost, seed=seed))
            rows.append(dict(size=f"{n}x{n}", seed=seed, greedy_cost=round(tot(g, cost), 6),
                             pso_cost=round(tot(p, cost), 6), aco_cost=round(tot(c, cost), 6),
                             optimum_cost=round(opt, 6), greedy_s=round(tg, 6), pso_s=round(tp, 6),
                             aco_s=round(ta, 6), optimum_s=round(to, 6)))
        mine = [r for r in rows if r["size"] == f"{n}x{n}"]
        for m in ("greedy", "pso", "aco"):
            eq = sum(abs(r[f"{m}_cost"] - r["optimum_cost"]) < 1e-9 for r in mine)
            print(f"{n}x{n} {m}: {eq}/{a.seeds} equal to optimum")
    with out.open("w", newline="") as f:
        f.write("# generator: 2-D Euclidean in [0,20]^2; RandomState(seed) per case; "
                "seeds 0..N-1; equal when abs(cost-opt)<1e-9; optimum=bitmask DP "
                "(commit a4713c2 used one shared RandomState(0) stream — different counts)\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
