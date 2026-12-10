# AI-assisted (Assignment 2): independent learning, cost, cache and route regression checks
import numpy as np
import pytest
import yaml

from factory_bot import qlearn
from factory_bot.planners import MOVES, best_first, path_cost, path_is_valid, plan
from factory_bot.planning_grid import PlanningGrid


def load_shipped(backend):
    tables, reason = qlearn.load_tables(backend)
    assert tables is not None, f"shipped {backend} tables missing/stale; retrain ({reason})"
    return tables


def assert_pairs(tables, algorithm):
    grid, info = tables["grid"], tables["info"]
    n = len(info)
    worst = 0.0
    orig_greedy = qlearn.greedy_coarse_path
    for name, goal in info.items():
        cg, leave = qlearn.table_cg(tables, goal)
        reverse = qlearn.dijkstra_coarse(cg, goal["cell"], leave)
        for source, station in info.items():
            if source == name:
                continue
            start = qlearn.own_block(cg, *station["xy"])
            path = orig_greedy(tables["Q"][name], cg, start, goal["cell"], leave)
            assert path is not None, (source, name)
            assert start in reverse, (source, name)
            optimum = reverse[start]
            ratio = path_cost(path, cg.cost) / optimum if optimum else 1.0
            assert 1 - 1e-9 <= ratio <= 1.02 + 1e-6, (source, name, ratio)
            worst = max(worst, ratio)
            allow = grid.restricted_access(station["xy"], goal["xy"])
            recorded = []

            def wrap(q, coarse, sb, gcell, leave_restricted=False):
                recorded.append(sb)
                return orig_greedy(q, coarse, sb, gcell, leave_restricted)

            qlearn.greedy_coarse_path = wrap
            try:
                result = qlearn.route(tables, grid, station["xy"], goal["xy"], allow)
            finally:
                qlearn.greedy_coarse_path = orig_greedy
            assert result is not None and result.success, (source, name)
            assert recorded and recorded[0] == start, (source, name, recorded, start)
            if source == "QC_LAB":
                assert cg.restricted[start], (source, name, start)
            assert result.path[0] == grid.world_to_cell(*station["xy"])
            assert result.path[-1] == grid.world_to_cell(*goal["xy"])
            assert path_is_valid(grid, result.path, allow)
            assert all(not grid.forbidden[cell] for cell in result.path)
            if not goal["allow"]:
                seen_free = False
                for cell in result.path:
                    if not grid.restricted[cell]:
                        seen_free = True
                    assert not (seen_free and grid.restricted[cell]), (source, name, cell)
            planned = plan(grid, station["xy"], goal["xy"], algorithm, allow_restricted=allow)
            assert planned.success and planned.algorithm == algorithm, (source, name, planned.algorithm)
            astar = plan(grid, station["xy"], goal["xy"], "astar", allow_restricted=allow)
            assert result.cost <= 1.10 * astar.cost + 1e-6, (source, name, result.cost, astar.cost)
    assert worst <= 1.02 + 1e-6
    stats = qlearn.check_tables(tables)
    assert stats["reached"] == stats["total"] == n * (n - 1)
    assert stats["worst_ratio"] <= 1.020001


@pytest.mark.parametrize("backend,algorithm", [
    ("python", "qlearning"),
    ("c", "qlearning_c"),
    ("rust", "qlearning_rust"),
])
def test_shipped_tables_station_pairs(backend, algorithm):
    assert_pairs(load_shipped(backend), algorithm)


def test_boundary_band_keeps_qlearning():
    """Free fine cell in a mixed restricted coarse block must not take a through-zone policy."""
    tables = load_shipped("python")
    grid = tables["grid"]
    stores = tables["info"]["STORES"]["xy"]
    assert not grid.restricted[212, 124]
    result = plan(grid, grid.cell_to_world(212, 124), stores, "qlearning")
    assert result.success and result.algorithm == "qlearning"


def _synthetic_cg():
    h = w = 12
    passable = np.ones((h, w), bool)
    passable[2:10, 5] = False  # vertical wall
    cost = np.ones((h, w), float)
    restricted = np.zeros((h, w), bool)
    # Pocket on a shortest path so leave-only changes Dijkstra distances.
    restricted[0:2, 4:7] = True
    return qlearn.CoarseGrid(1, passable, cost, 1.0, (0.0, 0.0), restricted)


@pytest.mark.parametrize("backend", ["python", "c", "rust"])
def test_synthetic_leave_restricted_learns_optimal(backend):
    """Restricted pocket on a shortest path; directed rule must change the optimum."""
    if backend != "python":
        from factory_bot.native_navigation import library
        try:
            library(backend)
        except (ImportError, OSError) as exc:
            pytest.skip(f"native libraries unavailable: {exc}")
    cg = _synthetic_cg()
    goal, leave, inside = (10, 10), True, (1, 5)
    directed = qlearn.dijkstra_coarse(cg, goal, True)
    open_zone = qlearn.dijkstra_coarse(cg, goal, False)
    assert directed != open_zone
    assert cg.restricted[inside] and inside in directed
    if backend == "python":
        q = qlearn.train_table_python(cg, goal, updates=200_000, seed=3, leave_restricted=leave)
    else:
        q = qlearn.train_table_native(cg, goal, 200_000, 3, backend, leave_restricted=leave)
    for cell in directed:
        if cell == goal:
            continue
        path = qlearn.greedy_coarse_path(q, cg, cell, goal, leave)
        assert path is not None, cell
        assert path_cost(path, cg.cost) == pytest.approx(directed[cell], abs=1e-5)
    path = qlearn.greedy_coarse_path(q, cg, inside, goal, leave)
    assert path is not None and path[0] == inside
    assert any(not cg.restricted[p] for p in path)


def test_entered_block_cost_and_five_percent_worse_policy():
    # Different endpoint costs catch reversed edge accounting, including diagonal moves.
    cg = qlearn.CoarseGrid(1, np.ones((3, 4), bool), np.array([[1, 7, 2, 8], [3, 1, 4, 2], [9, 2, 1, 6.]]),
                           1., (0., 0.))
    for goal in ((0, 0), (1, 3), (2, 2)):
        dist = qlearn.dijkstra_coarse(cg, goal)
        for start in np.ndindex(cg.passable.shape):
            path, _ = best_first(cg.passable.tolist(), cg.cost, start, goal, False)
            assert dist[start] == pytest.approx(path_cost(path, cg.cost), abs=1e-9)
    # A 42-step policy versus a true 40-step optimum: --check must report 1.05, not 1.00.
    cg = qlearn.CoarseGrid(1, np.ones((3, 41), bool), np.ones((3, 41)), 1., (0., 0.))
    q = np.full((3, 41, 8), -100., np.float32)
    detour = [(1, 0)] + [(0, c) for c in range(41)] + [(1, 40)]
    for a, b in zip(detour, detour[1:]):
        action = next(i for i, (dr, dc, _) in enumerate(MOVES) if (a[0]+dr, a[1]+dc) == b)
        q[a][action] = 0
    reverse = np.full_like(q, -100.)
    reverse[:, :, 2] = 0  # straight left
    tables = dict(cgs={True: cg, False: cg}, Q={"a": reverse, "b": q}, info={
        "a": dict(xy=(0.5, 1.5), cell=(1, 0), allow=False),
        "b": dict(xy=(40.5, 1.5), cell=(1, 40), allow=False)})
    stats = qlearn.check_tables(tables)
    assert stats["reached"] == stats["total"] == 2
    assert stats["worst_ratio"] == pytest.approx(1.05)
    assert stats["worst_ratio"] > 1.02


def test_sampling_terminal_and_greedy_failure():
    cg = qlearn.CoarseGrid(1, np.ones((1, 2), bool), np.ones((1, 2)), 1., (0., 0.))
    q = qlearn.train_table_python(cg, (0, 1), updates=1000, seed=2)
    assert np.all(q[0, 1] == 0)       # terminal states are never updated or bootstrapped
    assert q[0, 0, 3] == pytest.approx(-1)
    # Unvisited actions remain zero: no optimal initialisation or value sweeps.
    one = qlearn.train_table_python(cg, (0, 1), updates=1, seed=2)
    assert np.count_nonzero(one) == 1
    assert qlearn.greedy_coarse_path(np.zeros_like(q), cg, (0, 0), (0, 1)) is None
    assert qlearn.greedy_coarse_path(None, cg, None, (0, 1)) is None


def test_coarse_requires_every_cell_and_blocks_restricted():
    occupied = np.zeros((9, 9), bool)
    grid = PlanningGrid(occupied, occupied.copy(), .05, (0, 0), robot_radius=0, safety_margin=0)
    grid.cost[1, 1] = np.inf
    grid.cost[5, 5] = 3
    grid.restricted[5, 5] = True
    cg = qlearn.coarse(grid)
    assert cg.passable.shape == (2, 2)  # incomplete edge blocks are excluded
    assert not cg.passable[0, 0] and not cg.passable[1, 1]
    allowed = qlearn.coarse(grid, allow_restricted=True)
    assert allowed.passable[1, 1] and allowed.cost[1, 1] == 3
    assert allowed.restricted[1, 1]


def test_plan_fallback_non_station_and_live_overlay(monkeypatch):
    tables = load_shipped("python")
    monkeypatch.setattr(qlearn, "load_tables", lambda backend="python": (tables, ""))
    grid = tables["grid"]
    a, b = [g for g in tables["info"].values() if not g["allow"]][:2]
    result = plan(grid, a["xy"], b["xy"], "qlearning")
    assert result.success and result.algorithm == "qlearning"
    aside = grid.cell_to_world(*result.path[len(result.path)//3])
    fallback = plan(grid, a["xy"], aside, "qlearning")
    assert fallback.success and fallback.algorithm == "astar" and "not a station" in fallback.reason
    extra = np.zeros_like(grid.restricted)
    extra[result.path[len(result.path)//2]] = True
    blocked = grid.with_blocked(extra)
    fallback = plan(blocked, a["xy"], b["xy"], "qlearning")
    assert fallback.algorithm == "astar" and "live grid" in fallback.reason
    assert not fallback.success or path_is_valid(blocked, fallback.path)


def test_missing_corrupt_stale_and_cached_tables(tmp_path, monkeypatch):
    tables = load_shipped("python")
    root = qlearn.config_dir().parent
    path = tmp_path / "qtables.npz"
    monkeypatch.setattr(qlearn, "table_path", lambda backend: path)
    grid = tables["grid"]
    a, b = list(tables["info"].values())[:2]
    def fallback(reason):
        qlearn._load_tables.cache_clear()
        result = plan(grid, a["xy"], b["xy"], "qlearning")
        assert result.success and result.algorithm == "astar" and reason in result.reason
    fallback("missing")
    path.write_bytes(b"corrupt archive")
    fallback("unreadable")
    payload = dict(tables["meta"], **{f"Q_{n}": q for n, q in tables["Q"].items()})
    np.savez_compressed(path, **payload)
    qlearn._load_tables.cache_clear()
    data, reason = qlearn.load_tables()
    assert data is not None and not reason
    # Once cached, no np.load or YAML read happens on another plan/replan.
    with monkeypatch.context() as m:
        m.setattr(np, "load", lambda *a, **kw: pytest.fail("table reloaded"))
        m.setattr(yaml, "safe_load", lambda *a: pytest.fail("YAML reread"))
        assert plan(grid, a["xy"], b["xy"], "qlearning").algorithm == "qlearning"
    # Bit-flip inside a compressed member: zlib.error must become A* fallback, not raise.
    np.savez_compressed(path, **payload)
    qlearn._load_tables.cache_clear()
    damaged = bytearray(path.read_bytes())
    for i in range(300, 600):
        damaged[i] ^= 0xFF
    path.write_bytes(damaged)
    fallback("unreadable")
    # A same-shape map change, moved station and added station must all invalidate metadata.
    np.savez_compressed(path, **payload)
    qlearn._load_tables.cache_clear()
    for key, value in (("map_digest", "changed"), ("station_xy", np.asarray(payload["station_xy"])+.01),
                       ("station_names", np.append(payload["station_names"], "future_station"))):
        np.savez_compressed(path, **dict(payload, **{key: value}))
        fallback("stale")
    # Simulate HOME_3 arriving in the current YAML without modifying repository config.
    copied = tmp_path / "package"
    for sub in ("maps", "config"):
        (copied / sub).mkdir(parents=True, exist_ok=True)
        for file in (root / sub).glob("*"):
            if file.is_file() and (sub == "maps" or file.suffix == ".yaml"):
                (copied / sub / file.name).write_bytes(file.read_bytes())
    with (copied / "config/stations.yaml").open() as f:
        stations = yaml.safe_load(f)
    stations["stations"]["future_station"] = dict(x=.2, y=.2)
    (copied / "config/stations.yaml").write_text(yaml.safe_dump(stations))
    monkeypatch.setattr(qlearn, "config_dir", lambda: copied / "config")
    np.savez_compressed(path, **payload)
    fallback("stale")


def test_c_rust_bit_identity():
    from factory_bot.native_navigation import library
    try:
        library("c")
        library("rust")
    except (ImportError, OSError) as exc:
        pytest.skip(f"native libraries unavailable: {exc}")
    root, stamp = qlearn.current_resources()
    data = qlearn.resources(root, stamp)
    cg = data["cgs"][True]
    goal = next(g for g in data["info"].values() if not g["allow"])["cell"]
    budget = 100_000
    for seed in (1, 99):
        qc = qlearn.train_table_native(cg, goal, budget, seed, "c", leave_restricted=True)
        qr = qlearn.train_table_native(cg, goal, budget, seed, "rust", leave_restricted=True)
        assert qc.tobytes() == qr.tobytes()
        # Rule must actually change the table (catches a no-op leave-only implementation).
        assert qc.tobytes() != qlearn.train_table_native(
            cg, goal, budget, seed, "c", leave_restricted=False).tobytes()
    qc = qlearn.train_table_native(cg, goal, budget, 7, "c", leave_restricted=False)
    qr = qlearn.train_table_native(cg, goal, budget, 7, "rust", leave_restricted=False)
    assert qc.tobytes() == qr.tobytes()
    assert cg.restricted.any()
