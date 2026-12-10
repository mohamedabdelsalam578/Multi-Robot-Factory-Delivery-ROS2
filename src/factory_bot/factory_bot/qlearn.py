# AI-assisted (Assignment 2): sampled tabular Q-learning and safe coarse-to-fine routing
"""One learned policy per YAML station; no ROS import or optimal-value initialisation.

C and Rust use the same RNG and float32 arithmetic and must match bit for bit.
Python uses NumPy's RNG and Python floats; station-pair greedy costs must agree.
--updates counts sampled transitions per table, including invalid moves.
--curve compares independently trained budgets (each uses its own epsilon schedule).
"""
import argparse
import csv
import hashlib
import heapq
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import time
from zipfile import BadZipFile

import numpy as np

from factory_bot.planners import MOVES, PlanResult, best_first, neighbours, path_cost, path_is_valid

K_DEFAULT = 4
ALPHA, GAMMA = 0.5, 1.0
EPS_START, EPS_END, EPS_DECAY_FRAC = 1.0, 0.05, 0.8
INVALID_PENALTY, MAX_EPISODE_STEPS = -10.0, 120
UPDATES_PER_TABLE = 8_000_000
TABLE_FILES = dict(python="qtables.npz", c="qtables_c.npz", rust="qtables_rust.npz")
ALG_TO_BACKEND = dict(qlearning="python", qlearning_c="c", qlearning_rust="rust")


@dataclass
class CoarseGrid:
    k: int
    passable: np.ndarray
    cost: np.ndarray
    res: float
    origin: tuple
    restricted: np.ndarray = None

    def __post_init__(self):
        self.height, self.width = self.passable.shape
        if self.restricted is None:
            self.restricted = np.zeros_like(self.passable, dtype=bool)


def coarse(grid, k=K_DEFAULT, allow_restricted=False):
    """Only complete k*k blocks are used; every cell must pass. Cost is the maximum."""
    h, w = grid.height // k, grid.width // k
    blocks = grid.cost[:h*k, :w*k].reshape(h, k, w, k)
    restricted = grid.restricted[:h*k, :w*k].reshape(h, k, w, k).any(axis=(1, 3))
    cost = blocks.max(axis=(1, 3))
    ok = np.isfinite(cost) & (allow_restricted | ~restricted)
    return CoarseGrid(k, ok, np.where(ok, cost, np.inf), grid.res * k, grid.origin, restricted)


def world_to_block(cg, x, y):
    return math.floor((y-cg.origin[1])/cg.res), math.floor((x-cg.origin[0])/cg.res)


def nearest_passable_block(cg, row, col):
    cells = np.argwhere(cg.passable)
    return tuple(cells[((cells - (row, col))**2).sum(axis=1).argmin()]) if len(cells) else None


def own_block(cg, x, y):
    """Station/robot block when that block is a valid table state; else nearest passable."""
    block = world_to_block(cg, x, y)
    r, c = block
    if 0 <= r < cg.height and 0 <= c < cg.width and cg.passable[r, c]:
        return block
    return nearest_passable_block(cg, r, c)


def table_cg(tables, goal_info):
    """Outside-zone goals train on the allow-restricted grid with a leave-only rule."""
    return tables["cgs"][True], not goal_info["allow"]


def transitions(cg, leave_restricted=False):
    """Environment lookups only: no value backups or planning during learning."""
    n = cg.height * cg.width
    nxt = np.repeat(np.arange(n)[:, None], 8, axis=1)
    rewards = np.full((n, 8), INVALID_PENALTY)
    ok = cg.passable.tolist()
    rest = cg.restricted.tolist()
    for r, c in np.argwhere(cg.passable):
        valid = dict(neighbours((r, c), ok, cg.height, cg.width))
        for a, (dr, dc, step) in enumerate(MOVES):
            nb = r + dr, c + dc
            if nb not in valid:
                continue
            # Leave-only: free -> restricted is invalid; restricted <-> restricted ok.
            if leave_restricted and not rest[r][c] and rest[nb[0]][nb[1]]:
                continue
            nxt[r*cg.width+c, a] = nb[0]*cg.width+nb[1]
            rewards[r*cg.width+c, a] = -step * cg.cost[nb]
    return nxt, rewards


def train_table_python(cg, goal, updates=UPDATES_PER_TABLE, seed=0, leave_restricted=False):
    """Sequential epsilon-greedy Q-learning with uniformly random exploring starts."""
    q = [[0.0]*8 for _ in range(cg.height * cg.width)]
    terminal = goal[0]*cg.width + goal[1]
    starts = [int(s) for s in np.flatnonzero(cg.passable) if s != terminal]
    if not starts:
        return np.asarray(q, dtype=np.float32).reshape(cg.height, cg.width, 8)
    nxt, rewards = (a.tolist() for a in transitions(cg, leave_restricted))
    rng = np.random.default_rng(seed)
    # Generate randomness once; all state/action choices and backups remain sequential.
    picks = rng.integers(len(starts), size=updates).tolist()
    explore = rng.random(updates).tolist()
    actions = rng.integers(8, size=updates).tolist()
    steps, span = 0, max(1.0, updates * EPS_DECAY_FRAC)
    for u, (pick, draw, action) in enumerate(zip(picks, explore, actions)):
        if steps == 0:
            s = starts[pick]
        row = q[s]
        eps = EPS_START + (EPS_END-EPS_START) * min(1.0, u/span)
        a = action if draw < eps else row.index(max(row))
        ns = nxt[s][a]
        target = rewards[s][a] + (0.0 if ns == terminal else GAMMA * max(q[ns]))
        row[a] += ALPHA * (target-row[a])
        s, steps = ns, steps + 1
        if s == terminal or steps == MAX_EPISODE_STEPS:
            steps = 0
    return np.asarray(q, dtype=np.float32).reshape(cg.height, cg.width, 8)


def train_table_native(cg, goal, updates, seed, backend, leave_restricted=False):
    from factory_bot.native_navigation import train_qlearning
    rest = (cg.restricted.astype(np.uint8) if leave_restricted
            else np.zeros(cg.passable.shape, dtype=np.uint8))
    return train_qlearning(backend, cg.passable, np.where(cg.passable, cg.cost, 0),
                           cg.height, cg.width, *goal, updates, seed, rest).reshape(cg.height, cg.width, 8)


def config_dir():
    source = Path(__file__).resolve().parents[1]
    if (source / "config/stations.yaml").is_file():
        return source / "config"
    from factory_bot.show_grid import share_dir
    return Path(share_dir()) / "config"


def table_path(backend="python"):
    return config_dir() / TABLE_FILES[backend]


def file_stamp(paths):
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths)


@lru_cache(maxsize=2)
def resources(root, stamp):
    import yaml
    from factory_bot.planning_grid import PlanningGrid
    grid = PlanningGrid.from_files(root / "maps/factory_map.yaml", root / "config/planning.yaml",
                                   root / "config/zones.yaml")
    with (root / "config/stations.yaml").open() as f:
        stations = yaml.safe_load(f)["stations"]
    cgs = {allow: coarse(grid, allow_restricted=allow) for allow in (False, True)}
    info = station_goal_blocks(grid, stations, cgs=cgs)
    meta = dict(map_shape=np.array(grid.cost.shape), resolution=grid.res, origin=grid.origin, k=K_DEFAULT,
                station_names=np.array(sorted(info)), station_cells=[info[n]["cell"] for n in sorted(info)],
                station_xy=[info[n]["xy"] for n in sorted(info)])
    digest = hashlib.sha256(grid.cost.astype("<f8").tobytes() + grid.restricted.tobytes()).hexdigest()
    meta["map_digest"] = digest
    return dict(grid=grid, stations=stations, info=info, cgs=cgs, meta=meta)


def current_resources():
    root = config_dir().parent
    paths = sorted((root / "maps").glob("*")) + [root / "config" / f for f in
                                                  ("stations.yaml", "planning.yaml", "zones.yaml")]
    return root, file_stamp(p for p in paths if p.is_file())


def station_goal_blocks(grid, stations, cgs=None):
    cgs = cgs or {a: coarse(grid, allow_restricted=a) for a in (False, True)}
    info = {}
    for name, station in stations.items():
        xy = station["x"], station["y"]
        cell = grid.world_to_cell(*xy)
        allow = bool(grid.in_bounds(*cell) and grid.restricted[cell])
        block = nearest_passable_block(cgs[allow], *world_to_block(cgs[allow], *xy))
        if block is None:
            raise ValueError(f"station {name} has no passable block")
        info[name] = dict(xy=xy, cell=block, allow=allow)
    return info


def train_all(backend="python", updates=UPDATES_PER_TABLE, seed=0, path=None):
    data = dict(resources(*current_resources()))
    started = time.perf_counter()
    data["Q"] = {}
    for i, (name, goal) in enumerate(sorted(data["info"].items())):
        # Outside goals: allow-restricted grid + leave-only rule; inside: all enterable.
        leave = not goal["allow"]
        cg, table_seed = data["cgs"][True], seed + 17*(i+1)
        data["Q"][name] = (train_table_python(cg, goal["cell"], updates, table_seed, leave) if backend == "python"
                            else train_table_native(cg, goal["cell"], updates, table_seed, backend, leave))
    elapsed = time.perf_counter() - started
    data["meta"] = dict(data["meta"], backend=backend, seed=seed, updates=updates)
    np.savez_compressed(path or table_path(backend), **data["meta"],
                        **{f"Q_{n}": q for n, q in data["Q"].items()})
    return data, elapsed


@lru_cache(maxsize=6)
def _load_tables(path, stamp, root, resource_stamp):
    base = resources(root, resource_stamp)
    with np.load(path, allow_pickle=False) as archive:
        if any(key not in archive or not np.array_equal(archive[key], value)
               for key, value in base["meta"].items()):
            return None, "stale table: stations or map changed; retrain"
        qs = {n: archive[f"Q_{n}"] for n in base["info"]}
        metadata = {key: archive[key] for key in archive.files if not key.startswith("Q_")}
    for n, q in qs.items():
        shape = (*base["cgs"][True].passable.shape, 8)
        if q.shape != shape or q.dtype != np.float32 or not np.isfinite(q).all():
            return None, "invalid Q-table shape, dtype or values; retrain"
    return dict(base, Q=qs, meta=metadata), ""


def load_tables(backend="python"):
    """Cache arrays and map metadata; changing any input file invalidates the cache."""
    path = table_path(backend)
    try:
        return _load_tables(path, file_stamp([path]), *current_resources())
    except FileNotFoundError:
        return None, f"missing table or map/config file: {path.name}; retrain"
    except Exception as exc:
        # zlib/YAML/AttributeError etc. must fall back to A*, not kill the navigator.
        return None, f"unreadable or stale table: {type(exc).__name__}: {exc}; retrain"


def greedy_coarse_path(q, cg, start, goal, leave_restricted=False):
    ok, path, seen = cg.passable.tolist(), [start], {start}
    rest = cg.restricted.tolist()
    if start is None or not cg.passable[start]:
        return None
    while path[-1] != goal:
        r, c = path[-1]
        dr, dc, _ = MOVES[int(q[r, c].argmax())]
        nb = r+dr, c+dc
        if nb in seen or nb not in dict(neighbours((r, c), ok, cg.height, cg.width)):
            return None
        if leave_restricted and not rest[r][c] and rest[nb[0]][nb[1]]:
            return None
        path.append(nb)
        seen.add(nb)
    return path


def goal_name(tables, xy):
    return next((n for n, g in tables["info"].items() if np.allclose(g["xy"], xy, rtol=0, atol=1e-6)), None)


def route(tables, grid, start_xy, goal_xy, allow_restricted=False):
    """Follow only argmax actions; endpoint connectors use A*, block steps use straight lines."""
    started = time.perf_counter()
    if tables is None or (name := goal_name(tables, goal_xy)) is None:
        return None
    base, info = tables["grid"], tables["info"][name]
    if (grid.cost.shape != base.cost.shape or grid.res != base.res or grid.origin != base.origin or
            not np.array_equal(grid.restricted, base.restricted) or
            not np.all((grid.cost == base.cost) | np.isinf(grid.cost))):
        return None
    cg, leave = table_cg(tables, info)
    start, goal = grid.world_to_cell(*start_xy), grid.world_to_cell(*goal_xy)
    if not all(grid.passable(*cell, allow_restricted) for cell in (start, goal)):
        return None
    # Free fine cell in a mixed restricted coarse block: treat as outside (cgs[False]).
    # Restricted fine cell (e.g. QC_LAB): stay on the allow-restricted table start.
    sb = (own_block(tables["cgs"][False], *start_xy) if leave and not grid.restricted[start]
          else own_block(cg, *start_xy))
    blocks = greedy_coarse_path(tables["Q"][name], cg, sb, info["cell"], leave)
    if blocks is None:
        return None
    centres = [(r*cg.k+cg.k//2, c*cg.k+cg.k//2) for r, c in blocks]
    access = allow_restricted and (info["allow"] or bool(grid.restricted[start]))
    if not all(grid.passable(*cell, access) for cell in centres):
        return None
    ok = (np.isfinite(grid.cost) & (access | ~grid.restricted)).tolist()
    first, _ = best_first(ok, grid.cost, start, centres[0], True)
    last, _ = best_first(ok, grid.cost, centres[-1], goal, True)
    if first is None or last is None:
        return None
    fine = first
    for target in centres[1:]:
        while fine[-1] != target:
            r, c = fine[-1]
            fine.append((r + int(np.sign(target[0]-r)), c + int(np.sign(target[1]-c))))
    fine.extend(last[1:])
    if not path_is_valid(grid, fine, allow_restricted):
        return None
    # The existing validator checks adjacency, so also reject squeezed diagonals here.
    if any(a[0] != b[0] and a[1] != b[1] and not (ok[a[0]][b[1]] and ok[b[0]][a[1]])
           for a, b in zip(fine, fine[1:])):
        return None
    restricted = [bool(grid.restricted[cell]) for cell in fine]
    if not info["allow"] and any(restricted[i] and not restricted[i-1] for i in range(1, len(fine))):
        return None
    length = grid.res * sum(math.dist(a, b) for a, b in zip(fine, fine[1:]))
    return PlanResult("qlearning", True, fine, path_cost(fine, grid.cost), length,
                      len(blocks), 1000*(time.perf_counter()-started))


def dijkstra_coarse(cg, goal, leave_restricted=False):
    """Reverse search: predecessor -> cell pays for CELL, the block being entered."""
    dist, heap, ok = {goal: 0.0}, [(0.0, goal)], cg.passable.tolist()
    rest = cg.restricted
    while heap:
        d, cell = heapq.heappop(heap)
        if d != dist[cell]:
            continue
        for nb, step in neighbours(cell, ok, cg.height, cg.width):
            # Backward expand: forward edge is nb -> cell; block free->restricted entry.
            if leave_restricted and not rest[nb] and rest[cell]:
                continue
            candidate = d + step * cg.cost[cell]
            if candidate < dist.get(nb, math.inf):
                dist[nb] = candidate
                heapq.heappush(heap, (candidate, nb))
    return dist


def check_tables(tables):
    ratios, shares, reached, total = [], [], 0, 0
    for name, goal in tables["info"].items():
        cg, leave = table_cg(tables, goal)
        q = tables["Q"][name]
        dist = dijkstra_coarse(cg, goal["cell"], leave)
        nxt, rewards = transitions(cg, leave)
        good = 0
        for cell, value in dist.items():
            if cell == goal["cell"]:
                continue
            s, a = cell[0]*cg.width+cell[1], int(q[cell].argmax())
            nb = divmod(int(nxt[s, a]), cg.width)
            good += math.isclose(value, -rewards[s, a] + dist.get(nb, math.inf), abs_tol=1e-5)
        shares.append(good / max(1, len(dist)-1))
        for source, station in tables["info"].items():
            if source == name:
                continue
            total += 1
            start = own_block(cg, *station["xy"])
            path = greedy_coarse_path(q, cg, start, goal["cell"], leave)
            if path is not None and start in dist:
                reached += 1
                ratios.append(path_cost(path, cg.cost) / dist[start] if dist[start] else 1.0)
    return dict(reached=reached, total=total, mean_ratio=float(np.mean(ratios)) if ratios else math.inf,
                worst_ratio=max(ratios, default=math.inf), optimal_share=float(np.mean(shares)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--backend", choices=TABLE_FILES, default="python")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--updates", type=int, default=UPDATES_PER_TABLE, help="sampled transitions per table")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--curve", metavar="FILE", help="CSV of independently trained budgets")
    args = ap.parse_args(argv)
    if args.updates < 1 or args.seeds < 1 or ((args.curve or args.seeds > 1) and not args.train):
        ap.error("positive updates/seeds required; --curve and multiple seeds require --train")
    rows, failed = [], False
    for seed in range(args.seeds):
        budgets = sorted({max(1, args.updates//d) for d in (8, 4, 2, 1)}) if args.curve else [args.updates]
        for budget in budgets:
            if args.train:
                tables, elapsed = train_all(args.backend, budget, seed)
            else:
                tables, reason = load_tables(args.backend)
                if tables is None:
                    ap.error(reason)
                elapsed = 0.0
            if args.check or args.curve:
                stats = check_tables(tables)
                print(f"{args.backend} seed={int(tables['meta']['seed'])} "
                      f"updates={int(tables['meta']['updates'])}: "
                      f"reached={stats['reached']}/{stats['total']} mean_ratio={stats['mean_ratio']:.4f} "
                      f"worst_ratio={stats['worst_ratio']:.4f} optimal_share={stats['optimal_share']:.4f} "
                      f"train_s={elapsed:.2f}", flush=True)
                rows.append(dict(backend=args.backend, seed=seed, updates=budget, **stats))
                if budget == args.updates:
                    failed |= stats["reached"] != stats["total"] or stats["worst_ratio"] > 1.020001
    if args.curve:
        with open(args.curve, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
