# AI-assisted (Assignment 2): ROS-free tests for fleet_trial helpers and compare tables
"""Hand-made inputs per compare table; mutation-killing assertions; fleet pure fns."""
import csv
import subprocess
from pathlib import Path

import pytest
import yaml

from factory_bot.compare import (
    MISSING,
    is_complete_run,
    run,
    table_a1_vs_a2,
    table_allocation,
    table_fleet,
    table_learned,
    table_planners,
    table_shipped_vs_v2,
    table_tours,
)
from factory_bot.fleet_trial import (
    CONTACT_OFF,
    CONTACT_ON,
    EIGHT,
    GT_STALE_S,
    DriveMeter,
    SafetyTracker,
    apply_jobs_csv,
    build_metric_fields,
    eight_jobs_legal,
    ingest_fleet_by_uid,
    job_list,
    poses_for_safety,
    safety_ok,
    summarise_jobs,
)

ROOT = Path(__file__).resolve().parents[3]
PKG = Path(__file__).resolve().parents[1]

FLEET_FIELDS = [
    "stamp", "batch_index", "label", "robots", "coordination", "allocation", "algorithm",
    "mover_patience", "jobs", "delivered", "failed", "unfinished", "unassigned",
    "makespan_s", "wait_mean_s", "wait_max_s", "total_mean_s", "distance_m",
    "closest_m", "closest_pair", "contacts", "lost_robots", "sim_rtf", "note",
]


def _write_fleet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FLEET_FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in FLEET_FIELDS})


def _read_table(path):
    return list(csv.DictReader(path.open()))


# ---- fleet_trial pure helpers ------------------------------------------------

def test_contact_events_and_closest_from_distance_sequence():
    tracker = SafetyTracker()
    for i, d in enumerate([0.9, 0.49, 0.48, 0.56, 0.45]):
        tracker.update({"robot1": (0.0, 0.0), "robot2": (d, 0.0)}, sim_t=float(i))
    assert tracker.contacts == 2
    assert tracker.closest_m == 0.45
    assert CONTACT_ON == 0.50 and CONTACT_OFF == 0.55


def test_eight_jobs_are_legal_cargo_pairs():
    stations = yaml.safe_load((PKG / "config" / "stations.yaml").read_text())["stations"]
    assert eight_jobs_legal(stations)
    assert len(job_list("eight")) == 8


def test_summarise_waits_assigned_unassigned_blanks_wait_max():
    tracked = [
        {"state": "DELIVERED", "assigned": 1.0, "wait_s": 1.0, "total_s": 10.0,
         "sent": 0.0, "finished": 10.0},
        {"state": "FAILED", "assigned": 2.0, "wait_s": 2.0, "total_s": 8.0,
         "sent": 0.0, "finished": 8.0},
        {"state": "ASSIGNED", "assigned": 4.0, "wait_s": 4.0, "total_s": None,
         "sent": 0.0, "finished": None},
        {"state": "WAITING", "assigned": None, "wait_s": None, "total_s": None,
         "sent": 0.0, "finished": None},
    ]
    agg = summarise_jobs(tracked)
    assert agg["unassigned"] == 1
    assert agg["wait_max_s"] is None
    assert agg["total_mean_s"] == 10.0
    assert agg["wait_mean_s"] == pytest.approx(7 / 3)


def test_ingest_matches_uid_only_ignores_stale_fleet_jobs():
    tracked = {
        "n1": {"id": "n1", "sent": 10.0, "assigned": None, "finished": None,
               "state": "WAITING", "wait_s": None, "total_s": None, "robot": "",
               "finish_from": None, "pickup": "STORES", "dropoff": "ASSEMBLY_A"},
        "n2": {"id": "n2", "sent": 11.0, "assigned": None, "finished": None,
               "state": "WAITING", "wait_s": None, "total_s": None, "robot": "",
               "finish_from": None, "pickup": "STORES", "dropoff": "ASSEMBLY_A"},
    }
    fleet = {
        "delivered": 4, "failed": 0,
        "robots": {"robot1": {"job": "old1", "pose": [0, 0]}},
        "cargo_jobs": [
            {"id": "old1", "state": "DELIVERED", "pickup": "STORES",
             "dropoff": "ASSEMBLY_A", "delivered": 5.0, "robot": "robot1"},
            {"id": "n1", "state": "ASSIGNED", "pickup": "STORES",
             "dropoff": "ASSEMBLY_A", "robot": "robot2"},
        ],
    }
    ingest_fleet_by_uid(tracked, fleet, now=12.0)
    assert tracked["n1"]["state"] == "ASSIGNED" and tracked["n1"]["id"] == "n1"
    assert tracked["n2"]["state"] == "WAITING"


def test_drive_meter_integrates_and_tick_coverage_detects_stale_stream():
    """Item 5/6: anchor integrates slow motion; stopped stream fails safety_ok."""
    m = DriveMeter()
    x = 0.0
    for i in range(2001):
        m.sample((x, 0.0), sim_t=float(i) * 0.05)
        x += 0.005
    assert m.distance_m == pytest.approx(10.0, abs=0.02)

    # Continuous stream for robot1; robot2 stops mid-run while ticks continue.
    m1, m2 = DriveMeter(), DriveMeter()
    robots = ["robot1", "robot2"]
    for t in range(100):
        sim = float(t) * 0.1
        m1.sample((float(t) * 0.02, 0.0), sim)
        m1.tick_coverage((float(t) * 0.02, 0.0), sim, True)
        if t < 80:
            m2.sample((1.0 + float(t) * 0.02, 0.0), sim)
            m2.tick_coverage((1.0 + float(t) * 0.02, 0.0), sim, True)
        else:
            # No new sample; last_t freezes → stale after GT_STALE_S.
            m2.tick_coverage((1.0 + 79 * 0.02, 0.0), sim, True)
    assert GT_STALE_S == 1.0
    ok, note = safety_ok({"robot1": m1, "robot2": m2}, robots)
    assert ok is False
    assert "robot2" in note

    # Continuous both robots pass.
    a, b = DriveMeter(), DriveMeter()
    for t in range(50):
        sim = float(t) * 0.1
        a.sample((float(t) * 0.02, 0.0), sim)
        b.sample((1.0, float(t) * 0.02), sim)
        a.tick_coverage((float(t) * 0.02, 0.0), sim, True)
        b.tick_coverage((1.0, float(t) * 0.02), sim, True)
    assert safety_ok({"robot1": a, "robot2": b}, robots)[0] is True


def test_build_metric_fields_blanks_distance_when_stale_or_timed_out():
    good = DriveMeter()
    good.samples, good.total_ticks, good.missing_ticks = 100, 100, 0
    good.distance_m = 12.0
    bad = DriveMeter()
    bad.samples, bad.total_ticks, bad.missing_ticks = 100, 100, 20
    bad.distance_m = 5.0
    safety = SafetyTracker()
    safety.closest_m, safety.closest_pair, safety.contacts = 0.6, "r1-r2", 1
    tracked = [{"state": "DELIVERED", "assigned": 1.0, "wait_s": 1.0, "total_s": 10.0,
                "sent": 0.0, "finished": 10.0}]
    row = build_metric_fields(
        tracked, {"robot1": good, "robot2": bad}, ["robot1", "robot2"],
        safety, {"robot1": True, "robot2": True},
        first_sim=0.0, end_sim=10.0, wall0=0.0, wall1=10.0)
    assert row["distance_m"] is None or row["distance_m"] == ""
    assert row["contacts"] == "" or row["contacts"] is None or row["contacts"] == ""
    assert "stale" in row["note"] or "missing" in row["note"]

    row2 = build_metric_fields(
        tracked, {"robot1": good, "robot2": good}, ["robot1", "robot2"],
        safety, {"robot1": True, "robot2": True},
        first_sim=0.0, end_sim=900.0, wall0=0.0, wall1=10.0, timed_out=True)
    assert "timed_out" in row2["note"]
    assert row2["distance_m"] is None or row2["distance_m"] == ""
    assert is_complete_run({**row2, "jobs": "demo", "failed": 0, "unfinished": 0,
                            "delivered": 4}) is False


def test_apply_jobs_csv_timeout_does_not_promote_to_delivered():
    tracked = {"u1": {"id": "u1", "sent": 0.0, "assigned": 1.0, "finished": None,
                      "state": "PICKED", "wait_s": 1.0, "total_s": None,
                      "finish_from": None}}
    csv_rows = {"u1": {"id": "u1", "state": "DELIVERED", "delivered": "50.0", "wait_s": "1.0"}}
    apply_jobs_csv(tracked, csv_rows, end_sim=900.0, allow_complete=False)
    assert tracked["u1"]["state"] == "PICKED"  # not promoted


# ---- compare tables ----------------------------------------------------------

def _fr(**kw):
    base = dict(stamp="t", batch_index=1, label="x", robots=2, coordination="central",
                allocation="greedy", algorithm="astar", mover_patience="8.0", jobs="demo",
                delivered=4, failed=0, unfinished=0, unassigned=0, makespan_s=100,
                wait_mean_s=5, wait_max_s=8, total_mean_s=40, distance_m=50,
                closest_m=0.8, closest_pair="r1-r2", contacts=0, lost_robots=0,
                sim_rtf=0.5, note="")
    base.update(kw)
    return base


def test_table_fleet_complete_only_baseline_mutations(tmp_path):
    """Kill: job-set-blind baseline, incomplete in means, safety over all rows, delivered 0/N."""
    # eight-job A1 FIRST so job-set-blind baseline mutant picks makespan 50.
    rows = [
        _fr(batch_index=1, label="a1_2_central_greedy_eight", jobs="eight",
            delivered=8, makespan_s=50, wait_mean_s=2, closest_m=0.9, contacts=0,
            lost_robots=0, sim_rtf=0.5),
        _fr(batch_index=2, label="a1_2_central_greedy_demo", jobs="demo",
            makespan_s=100, wait_mean_s=5, closest_m=0.8, contacts=0, lost_robots=0,
            sim_rtf=0.5),
        # incomplete: must not enter makespan/wait/safety/delivered
        _fr(batch_index=3, label="a1_2_central_greedy_demo", jobs="demo",
            delivered=2, unfinished=2, makespan_s=900, wait_mean_s=7, closest_m=0.6,
            contacts=1, lost_robots=0, sim_rtf=0.4),
        _fr(batch_index=4, label="a2_3_central_greedy_demo", robots=3, jobs="demo",
            makespan_s=80, wait_mean_s=3, closest_m=0.55, contacts=2, lost_robots=1,
            sim_rtf=0.6),
        _fr(batch_index=5, label="a2_3_central_greedy_eight", robots=3, jobs="eight",
            delivered=8, makespan_s=40, wait_mean_s=1, closest_m=0.7, contacts=0,
            lost_robots=0, sim_rtf=0.55),
        # ACO-like: 1 never-started + 2 complete → delivered 8/8, runs 2/3, never_started 1
        _fr(batch_index=6, label="a2_3_central_aco_demo", robots=3, allocation="aco",
            makespan_s=90, wait_mean_s=4, closest_m=0.75, contacts=0, lost_robots=0,
            sim_rtf=0.5),
        _fr(batch_index=7, label="a2_3_central_aco_demo", robots=3, allocation="aco",
            delivered="", failed="", unfinished="", unassigned="", makespan_s="",
            wait_mean_s="", closest_m="", contacts="", lost_robots="", sim_rtf="",
            note="not ready: map_paused"),
        _fr(batch_index=8, label="a2_3_central_aco_demo", robots=3, allocation="aco",
            makespan_s=95, wait_mean_s=4.5, closest_m=0.72, contacts=1, lost_robots=0,
            sim_rtf=0.52),
        # all-failed config → delivered not measured (never 0/N)
        _fr(batch_index=9, label="a2_all_failed", robots=3, allocation="pso",
            delivered="", failed="", unfinished="", closest_m="", contacts="",
            lost_robots="", sim_rtf="", note="not ready: map_paused"),
    ]
    out = tmp_path / "tables"
    table_fleet(rows, out)
    by = {r["label"]: r for r in _read_table(out / "table_fleet.csv")}
    a1 = by["a1_2_central_greedy_demo"]
    assert a1["makespan"] == "100.0 (100.0-100.0)"
    assert a1["runs"] == "1/2"
    assert a1["complete"] == "1"
    assert a1["never_started"] == "0"
    # complete-only safety: incomplete closest 0.6 / contact 1 must NOT enter
    assert a1["closest_min"] == "0.800 (n=1)"
    assert "1 total" not in a1["proximity_events"]
    assert a1["proximity_events"] == "0 total over 1 complete runs"
    assert a1["wait_mean"] == "5.0"
    assert a1["sim_rtf"] == "0.500"
    assert a1["delivered"] == "6/8"  # ready+sent includes incomplete (2+4); not 0-padded never-started
    a2 = by["a2_3_central_greedy_demo"]
    assert a2["vs_a1_baseline"] == "0.80x (n=1/1)"
    assert "1.60x" not in a2["vs_a1_baseline"]  # would be 80/50 if eight baseline used
    eight = by["a2_3_central_greedy_eight"]
    assert eight["vs_a1_baseline"] == "0.80x (n=1/1)"  # 40/50, not 40/100
    aco = by["a2_3_central_aco_demo"]
    assert aco["runs"] == "2/3"
    assert aco["never_started"] == "1"
    assert aco["complete"] == "2"
    assert aco["delivered"] == "8/8"
    assert "0.720" in aco["closest_min"] or "0.72" in aco["closest_min"]
    assert "1 total over 2" in aco["proximity_events"]
    failed = by["a2_all_failed"]
    assert failed["delivered"] == MISSING
    assert failed["never_started"] == "1"
    assert failed["closest_min"] == MISSING
    peer = by.get("a2_3_peer_demo")  # not in this fixture


def test_table_a1_vs_a2_never_puts_3robot_in_a1_column(tmp_path):
    """Two job sets, incomplete rows, safety complete-only, patience match, dual A1 fails."""
    rows = [
        _fr(batch_index=1, label="a1_2_central_greedy_eight", jobs="eight",
            delivered=8, makespan_s=200, wait_mean_s=8, distance_m=80, closest_m=1.0,
            contacts=0),
        _fr(batch_index=2, label="a1_2_central_greedy_demo", jobs="demo",
            makespan_s=100, wait_mean_s=5, distance_m=50, closest_m=0.8, contacts=0),
        # incomplete A1 demo — must not enter a1_n_complete
        _fr(batch_index=3, label="a1_2_central_greedy_demo", jobs="demo",
            delivered=2, unfinished=2, makespan_s=999, wait_mean_s=99, closest_m=0.3,
            contacts=9),
        _fr(batch_index=4, label="a2_3_central_greedy_demo", robots=3, jobs="demo",
            makespan_s=80, wait_mean_s=3, distance_m=55, closest_m=0.55, contacts=2,
            lost_robots=1),
        # incomplete compared side
        _fr(batch_index=5, label="a2_3_central_greedy_demo", robots=3, jobs="demo",
            delivered=1, unfinished=3, makespan_s=700, wait_mean_s=50, closest_m=0.2,
            contacts=5),
        _fr(batch_index=6, label="a2_3_central_greedy_eight", robots=3, jobs="eight",
            delivered=8, makespan_s=150, wait_mean_s=4, distance_m=70, closest_m=0.9,
            contacts=1),
        # patience mismatch A1-like must not become baseline for patience-8 compared
        _fr(batch_index=7, label="smoke_a1_nopatience", jobs="demo", mover_patience="0.0",
            makespan_s=500, wait_mean_s=1, closest_m=0.5, contacts=0),
    ]
    out = tmp_path / "t"
    table_a1_vs_a2(rows, out)
    by = {(r["jobs"], r["compared_label"]): r for r in _read_table(out / "table_a1_vs_a2.csv")}
    demo = by[("demo", "a2_3_central_greedy_demo")]
    assert demo["makespan_ratio"] == "0.80x"
    assert demo["a1_n_complete"] == "1"
    assert demo["compared_n_complete"] == "1"
    assert "100.0" in demo["a1_makespan"]
    assert "999" not in demo["a1_makespan"]
    assert "700" not in demo["compared_makespan"]
    assert demo["a1_closest"] == "0.800 (n=1)"
    assert demo["compared_closest"] == "0.550 (n=1)"
    assert "2 total over 1" in demo["compared_proximity"]
    assert demo["a1_wait"] == "5.0"
    assert demo["compared_wait"] == "3.0"
    assert demo["a1_distance"] == "50.0"
    eight = by[("eight", "a2_3_central_greedy_eight")]
    assert eight["makespan_ratio"] == "0.75x"  # 150/200, not pooled with demo 100
    assert eight["a1_n_complete"] == "1"
    # dual A1 same jobs+patience → fail loudly
    dual = [
        _fr(label="a1_a", jobs="demo", makespan_s=100),
        _fr(label="a1_b", jobs="demo", makespan_s=110),
        _fr(label="a2_x", robots=3, jobs="demo", makespan_s=80),
    ]
    with pytest.raises(SystemExit, match="multiple A1 baselines"):
        table_a1_vs_a2(dual, tmp_path / "dual")


def test_table_fleet_rejects_pooled_job_sets(tmp_path):
    rows = [
        dict(stamp="t", batch_index=1, label="mixed", robots=3, coordination="central",
             allocation="greedy", algorithm="astar", mover_patience="8.0", jobs="demo",
             delivered=4, failed=0, unfinished=0, unassigned=0, makespan_s=100,
             wait_mean_s=5, wait_max_s=8, total_mean_s=40, distance_m=50,
             closest_m=0.8, closest_pair="a-b", contacts=0, lost_robots=0,
             sim_rtf=0.5, note=""),
        dict(stamp="t", batch_index=2, label="mixed", robots=3, coordination="central",
             allocation="greedy", algorithm="astar", mover_patience="8.0", jobs="eight",
             delivered=8, failed=0, unfinished=0, unassigned=0, makespan_s=200,
             wait_mean_s=5, wait_max_s=8, total_mean_s=40, distance_m=50,
             closest_m=0.8, closest_pair="a-b", contacts=0, lost_robots=0,
             sim_rtf=0.5, note=""),
    ]
    with pytest.raises(SystemExit, match="different configurations"):
        table_fleet(rows, tmp_path / "t")


def test_table_planners_excludes_fallback_and_pairs_with_astar(tmp_path):
    """Kill: unpaired A* time, max→min ratio, blank valid counted, fallback in mean."""
    rows = []
    # Distinct A* times: paired A/B=5, C/D=7; unpaired E/F=99 must not enter paired mean.
    for frm, to, cost, tms in [("A", "B", 10, 5.0), ("C", "D", 20, 7.0),
                               ("E", "F", 100, 99.0), ("G", "H", 200, 99.0)]:
        rows.append({"from": frm, "to": to, "algorithm": "astar", "used": "astar",
                     "valid": "True", "cost": cost, "time_ms": tms, "expanded": 10})
    rows.append({"from": "A", "to": "B", "algorithm": "qlearning", "used": "qlearning",
                 "valid": "True", "cost": 11, "time_ms": 0.1, "expanded": 1})
    rows.append({"from": "C", "to": "D", "algorithm": "qlearning", "used": "qlearning",
                 "valid": "True", "cost": 22, "time_ms": 0.2, "expanded": 1})
    rows.append({"from": "E", "to": "F", "algorithm": "qlearning", "used": "astar",
                 "valid": "True", "cost": 100, "time_ms": 5.0, "expanded": 10})
    rows.append({"from": "G", "to": "H", "algorithm": "qlearning", "used": "astar",
                 "valid": "True", "cost": 200, "time_ms": 5.0, "expanded": 10})
    rows.append({"from": "X", "to": "Y", "algorithm": "astar", "used": "astar",
                 "valid": "", "cost": 1, "time_ms": 1.0, "expanded": 1})  # blank valid
    out = tmp_path / "t"
    table_planners(rows, out)
    by = {r["algorithm"]: r for r in _read_table(out / "table_planners.csv")}
    q = by["qlearning"]
    assert q["q_learned"] == "2"
    assert q["q_fallback"] == "2"
    assert q["mean_cost"] == "16.5"
    assert q["mean_time_ms"] == "0.15"
    assert q["paired_n"] == "2"
    assert q["paired_cost_ratio_mean"] == "1.100"
    assert q["paired_cost_ratio_max"] == "1.100"  # not min→1.000
    assert q["paired_time_astar_ms"] == "6.00"  # (5+7)/2, not 99
    assert q["paired_time_q_ms"] == "0.15"
    a = by["astar"]
    assert a["valid_routes"] == "4/5"  # blank valid excluded


def test_table_learned_skips_validation_and_does_not_pool_backends(tmp_path):
    """Kill: arenas filter off (order), min steps, pooled huber, missing collisions."""
    rows = [
        # TEST rows FIRST so removing arenas filter still overwrites with validation if broken
        {"algorithm": "double_dqn", "backend": "c", "huber": "1", "steps": "3000000",
         "arenas": "test", "capture": "0.0", "n": "5",
         "reached_mean": "126.2", "reached_lo": "117.2", "reached_hi": "135.2",
         "collisions_mean": "25.6"},
        {"algorithm": "double_dqn", "backend": "c", "huber": "1", "steps": "3000000",
         "arenas": "test", "capture": "0.5", "n": "5",
         "reached_mean": "135.8", "reached_lo": "129.6", "reached_hi": "142.0",
         "collisions_mean": "26.0"},
        {"algorithm": "double_dqn", "backend": "c", "huber": "1", "steps": "500000",
         "arenas": "test", "capture": "0.0", "n": "1",
         "reached_mean": "108.0", "reached_lo": "", "reached_hi": "",
         "collisions_mean": "50.0"},
        {"algorithm": "double_dqn", "backend": "c", "huber": "10", "steps": "3000000",
         "arenas": "test", "capture": "0.0", "n": "5",
         "reached_mean": "128.2", "reached_lo": "120.3", "reached_hi": "136.1",
         "collisions_mean": "20.0"},
        {"algorithm": "double_dqn", "backend": "c", "huber": "10", "steps": "3000000",
         "arenas": "test", "capture": "0.5", "n": "5",
         "reached_mean": "128.4", "reached_lo": "120.5", "reached_hi": "136.3",
         "collisions_mean": "20.0"},
        # validation AFTER test — arenas-filter mutant would overwrite with 999
        {"algorithm": "double_dqn", "backend": "c", "huber": "1", "steps": "3000000",
         "arenas": "validation", "capture": "0.0", "n": "5",
         "reached_mean": "999", "reached_lo": "990", "reached_hi": "1000",
         "collisions_mean": "0"},
        {"algorithm": "ppo", "backend": "python", "huber": "", "steps": "3000000",
         "arenas": "test", "capture": "0.0", "n": "1",
         "reached_mean": "50", "reached_lo": "", "reached_hi": "",
         "collisions_mean": "2"},
    ]
    out = tmp_path / "t"
    table_learned(rows, out)
    got = _read_table(out / "table_learned.csv")
    assert len(got) == 3  # h1, h10, ppo/python — huber not pooled
    h1 = next(r for r in got if r["backend"] == "c" and r["huber"] == "1")
    assert h1["steps"] == "3000000"
    assert h1["n"] == "5"
    assert h1["reached_c0"] == "126.2 (117.2-135.2)"
    assert h1["reached_c05"] == "135.8 (129.6-142.0)"
    assert h1["collisions_c0"] == "25.6"
    assert "999" not in h1["reached_c0"]
    assert "108.0" not in h1["reached_c0"]
    h10 = next(r for r in got if r["huber"] == "10")
    assert h10["reached_c0"] == "128.2 (120.3-136.1)"
    assert h10["collisions_c0"] == "20.0"


def test_table_shipped_vs_v2_uses_test_not_validation(tmp_path):
    """Handmade v2.json + shipped.csv: validation≠test; c0≠c05 collisions."""
    v2 = {
        "ppo/c": {
            "algorithm": "ppo", "backend": "c", "shipped": False,
            "source": "ppo_c_s31.npz",
            "validation": {
                "0.0": {"reached": "999", "collisions": "1"},
                "0.5": {"reached": "140", "collisions": "30"},
            },
            "test": {
                "0.0": {"reached": "128", "collisions": "33"},
                "0.5": {"reached": "133", "collisions": "33"},
            },
        },
        "double_dqn/python": {
            "algorithm": "double_dqn", "backend": "python", "shipped": False,
            "source": "ddqn.zip",
            "validation": {"0.5": {"reached": "200", "collisions": "1"}},
            "test": {"0.5": {"reached": "141", "collisions": "27"}},
        },
    }
    shipped = [
        # test rows BEFORE validation so arenas-filter mutant still wrong on collisions
        {"algorithm": "ppo", "backend": "c", "arenas": "test",
         "capture": "0.0", "reached": "105", "collisions": "57"},
        {"algorithm": "ppo", "backend": "c", "arenas": "test",
         "capture": "0.5", "reached": "109", "collisions": "50"},
        {"algorithm": "ppo", "backend": "c", "arenas": "validation",
         "capture": "0.0", "reached": "999", "collisions": "0"},
        {"algorithm": "double_dqn", "backend": "python", "arenas": "test",
         "capture": "0.0", "reached": "116", "collisions": "11"},
        {"algorithm": "double_dqn", "backend": "python", "arenas": "test",
         "capture": "0.5", "reached": "133", "collisions": "10"},
        {"algorithm": "double_dqn", "backend": "python", "arenas": "validation",
         "capture": "0.5", "reached": "200", "collisions": "1"},
    ]
    out = tmp_path / "t"
    table_shipped_vs_v2(v2, shipped, out)
    by = {(r["algorithm"], r["backend"]): r
          for r in _read_table(out / "table_shipped_vs_v2.csv")}
    ppo = by[("ppo", "c")]
    assert ppo["shipped_reached_c0"] == "105"
    assert ppo["shipped_collisions_c0"] == "57"
    assert ppo["shipped_reached_c05"] == "109"
    assert ppo["shipped_collisions_c05"] == "50"  # not c0's 57
    assert ppo["v2_reached_c05"] == "133"
    assert ppo["v2_collisions_c05"] == "33"
    assert ppo["v2_source"] == "ppo_c_s31.npz"
    assert ppo["v2_shipped"] == "False"
    dd = by[("double_dqn", "python")]
    assert dd["shipped_reached_c0"] == "116"
    assert dd["shipped_collisions_c0"] == "11"
    assert dd["shipped_reached_c05"] == "133"
    assert dd["shipped_collisions_c05"] == "10"  # not 11 from c0
    assert dd["v2_reached_c05"] == "141"
    assert dd["v2_collisions_c05"] == "27"


def test_table_tours_infra_and_fallbacks(tmp_path):
    """Kill: TIMEOUT as arrived, legs=all rows, blocked max, sim_rtf first-only."""
    rows = [
        # tour 1 ran: ARRIVED, ARRIVED, FAILED, nav TIMEOUT
        {"mode": "astar+pure_pursuit", "repeat": "1", "result": "ARRIVED", "travel_s": "30",
         "goal_error_m": "0.1", "blocked_count": "0", "sim_rtf": "45.0/50.0",
         "astar_fallbacks": "0"},
        {"mode": "astar+pure_pursuit", "repeat": "1", "result": "ARRIVED", "travel_s": "40",
         "goal_error_m": "0.2", "blocked_count": "1", "sim_rtf": "45.0/50.0",
         "astar_fallbacks": "0"},
        {"mode": "astar+pure_pursuit", "repeat": "1", "result": "FAILED", "travel_s": "240",
         "goal_error_m": "9.7", "blocked_count": "0", "sim_rtf": "45.0/50.0",
         "astar_fallbacks": "0"},
        {"mode": "astar+pure_pursuit", "repeat": "1", "result": "TIMEOUT", "travel_s": "",
         "goal_error_m": "", "blocked_count": "", "sim_rtf": "45.0/50.0",
         "astar_fallbacks": "0", "reason": "nav_test timeout"},
        # tour 2 KILLED — not in legs/arrived
        {"mode": "astar+pure_pursuit", "repeat": "2", "result": "KILLED", "travel_s": "",
         "goal_error_m": "", "blocked_count": "", "sim_rtf": "",
         "astar_fallbacks": "", "reason": "killed: wall-clock limit"},
        {"mode": "astar+pure_pursuit", "repeat": "2", "result": "KILLED", "travel_s": "",
         "goal_error_m": "", "blocked_count": "", "sim_rtf": "",
         "astar_fallbacks": "", "reason": "killed: wall-clock limit"},
        # tour 3 NOT_STARTED
        {"mode": "astar+pure_pursuit", "repeat": "3", "result": "NOT_STARTED", "travel_s": "",
         "goal_error_m": "", "blocked_count": "", "sim_rtf": "",
         "astar_fallbacks": "", "reason": "launch failed: not ready"},
        # second ran tour with different sim_rtf
        {"mode": "astar+pure_pursuit", "repeat": "4", "result": "ARRIVED", "travel_s": "20",
         "goal_error_m": "0.05", "blocked_count": "0", "sim_rtf": "30.0/50.0",
         "astar_fallbacks": "0"},
        # Q-learning with one A* fallback ARRIVED
        {"mode": "qlearning_c+pure_pursuit", "repeat": "1", "result": "ARRIVED",
         "travel_s": "25", "goal_error_m": "0.1", "blocked_count": "0",
         "sim_rtf": "40.0/50.0", "astar_fallbacks": "0", "planner_used": "qlearning_c"},
        {"mode": "qlearning_c+pure_pursuit", "repeat": "1", "result": "ARRIVED",
         "travel_s": "99", "goal_error_m": "0.5", "blocked_count": "0",
         "sim_rtf": "40.0/50.0", "astar_fallbacks": "1", "planner_used": "astar"},
    ]
    out = tmp_path / "t"
    table_tours(rows, out)
    by = {r["mode"]: r for r in _read_table(out / "table_tours.csv")}
    a = by["astar+pure_pursuit"]
    assert a["tours_started"] == "4"
    assert a["tours_ran"] == "2"
    assert a["legs"] == "5"  # 4+1 from ran tours only
    assert a["arrived"] == "3"  # TIMEOUT not counted
    assert a["travel_s"].startswith("30.0")  # (30+40+20)/3
    assert "(n=3)" in a["travel_s"]
    assert a["blocked"] == "1"  # sum, not max
    assert a["sim_rtf"] == "0.750"  # mean of 0.9 and 0.6
    assert a["fallbacks"] == "0"
    q = by["qlearning_c+pure_pursuit"]
    assert q["fallbacks"] == "1"
    assert "25.0" in q["travel_s"]
    assert "99" not in q["travel_s"]
    assert "learned only" in q["travel_s"]


def test_tour_sim_rtf_helper_on_recorded_clock_echo():
    from factory_bot.tour_sim_rtf import format_sim_rtf, parse_clock_echo, sim_rtf_ratio

    sample = """\
clock:
  sec: 100
  nanosec: 500000000
---
"""
    assert parse_clock_echo(sample) == pytest.approx(100.5)
    noisy = "[INFO] [tour_sim_clock]: spinning\n101.250000\n"
    assert parse_clock_echo(noisy) == pytest.approx(101.25)
    assert parse_clock_echo("") is None
    assert format_sim_rtf(100.5, 150.5, 60) == "50.0/60.0"
    assert format_sim_rtf("", 150.5, 60) == ""
    assert format_sim_rtf(100.5, 150.5, 0) == ""
    assert sim_rtf_ratio("50.0/60.0") == pytest.approx(50.0 / 60.0)
    assert sim_rtf_ratio("0.9") == pytest.approx(0.9)
    assert sim_rtf_ratio("") is None


def test_table_allocation_equal_and_comment_skip(tmp_path):
    """Kill: tolerance 0.5, wrong time column, gap mean→max, time ×1e6."""
    path = tmp_path / "alloc.csv"
    path.write_text(
        "# generator note\n"
        "size,seed,greedy_cost,pso_cost,aco_cost,optimum_cost,greedy_s,pso_s,aco_s,optimum_s\n"
        "3x3,0,10,10,10,10,0.00001,0.001,0.002,0.0001\n"
        "3x3,1,12,10,10,10,0.00002,0.003,0.004,0.0001\n"
        "3x3,2,10.0000005,11,12,10,0.00003,0.005,0.006,0.0001\n"
    )
    from factory_bot.compare import _read_csv
    rows = _read_csv(path)
    out = tmp_path / "t"
    table_allocation(rows, out)
    by = {(r["size"], r["method"]): r for r in _read_table(out / "table_allocation.csv")}
    # 10.0000005−10 is NOT equal under 1e-9 (tolerance-0.5 mutant would count it).
    assert by[("3x3", "greedy")]["equal_opt"] == "1/3"
    assert by[("3x3", "pso")]["equal_opt"] == "2/3"
    assert by[("3x3", "greedy")]["gap_worst_pct"] == "20.00"
    assert by[("3x3", "greedy")]["gap_mean_pct"] == "6.67"
    assert by[("3x3", "pso")]["mean_time_ms"] == "3.000"  # not aco_s
    assert by[("3x3", "aco")]["mean_time_ms"] == "4.000"
    assert by[("3x3", "pso")]["gap_mean_pct"] == "3.33"  # not max 10


def test_poses_for_safety_drops_frozen_gt():
    truth = {"robot1": (0.0, 0.0), "robot2": (0.3, 0.0), "robot3": (10.0, 0.0)}
    truth_t = {"robot1": 10.0, "robot2": 0.0, "robot3": 10.0}  # robot2 frozen
    now = 10.0
    poses = poses_for_safety(truth, truth_t, ["robot1", "robot2", "robot3"], now)
    assert "robot2" not in poses
    assert set(poses) == {"robot1", "robot3"}
    tracker = SafetyTracker()
    tracker.update(poses, now)
    assert tracker.contacts == 0
    assert tracker.closest_m > 1.0


def test_nav_test_report_keeps_existing_header(tmp_path):
    """Existing 19-col Assignment 1 file must not grow wider rows (extrasaction=ignore)."""
    # Mirror nav_test.report() field selection without importing rclpy-bound module.
    COLUMNS = ["robot", "name", "algorithm", "controller", "result", "plan_ms", "expanded",
               "path_m", "travel_s", "driven_m", "goal_error_m", "heading_error_deg",
               "cross_track_mean_m", "cross_track_max_m", "min_front_m", "blocked_count",
               "replans", "replan_ms", "reason"]
    OPTIONAL = ["planner_used", "plan_note"]

    def append_like_report(out, rows):
        exists = out.exists() and out.stat().st_size > 0
        if exists:
            with out.open(newline="") as f:
                fields = next(csv.reader(f), list(COLUMNS))
        else:
            fields = list(COLUMNS)
            if any(k in r for r in rows for k in OPTIONAL):
                fields = fields + [k for k in OPTIONAL if k not in fields]
        with out.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            if not exists:
                w.writeheader()
            w.writerows(rows)
        return fields

    path = tmp_path / "gazebo_nav.csv"
    with path.open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=COLUMNS).writeheader()
    rows = [{"robot": "robot1", "name": "TOOL_CRIB", "result": "ARRIVED",
             "planner_used": "astar", "plan_note": "x"}]
    fields = append_like_report(path, rows)
    assert fields == COLUMNS
    with path.open(newline="") as f:
        lines = list(csv.reader(f))
    assert all(len(ln) == 19 for ln in lines)
    path2 = tmp_path / "fresh.csv"
    fields2 = append_like_report(path2, rows)
    assert "planner_used" in fields2


def test_missing_file_all_cells_not_measured(tmp_path):
    out = tmp_path / "empty"
    table_fleet(None, out)
    row = _read_table(out / "table_fleet.csv")[0]
    for v in row.values():
        assert v == MISSING


def test_run_fleet_trials_dry_run_round_robin_order(tmp_path):
    """Assert A1 r1, peer r1, A1 r2, peer r2 with temp --output (no skip)."""
    script = ROOT / "scripts" / "run_fleet_trials.sh"
    out = tmp_path / "none.csv"
    proc = subprocess.run(
        ["bash", str(script), "--dry-run",
         "--label", "a1_2_central_greedy_demo,a2_3_peer_demo",
         "--repeats", "2", "--output", str(out)],
        check=True, capture_output=True, text=True)
    lines = [ln for ln in proc.stdout.splitlines()
             if ln.startswith("== config ") and "batch_index=" in ln]
    assert len(lines) == 4
    seq = []
    for ln in lines:
        # == config LABEL repeat I/N (batch_index=K)
        parts = ln.split()
        label = parts[2]
        rep = int(parts[4].split("/")[0])
        bi = int(ln.split("batch_index=")[1].rstrip(")"))
        seq.append((label, rep, bi))
    assert seq == [
        ("a1_2_central_greedy_demo", 1, 1),
        ("a2_3_peer_demo", 1, 2),
        ("a1_2_central_greedy_demo", 2, 3),
        ("a2_3_peer_demo", 2, 4),
    ]


def test_run_nav_tours_dry_run_includes_v2_modes():
    script = ROOT / "scripts" / "run_nav_tours.sh"
    proc = subprocess.run(
        ["bash", str(script), "--dry-run", "--repeats", "1",
         "--output", "/tmp/tour_dry_none.csv"],
        check=True, capture_output=True, text=True)
    assert "fleet_sim.launch.py" in proc.stdout
    assert "demo.launch.py" not in proc.stdout
    assert "double_dqn_c_v2" in proc.stdout
    assert "ppo_c_v2" in proc.stdout


def test_is_complete_run_rejects_timed_out():
    assert is_complete_run(dict(jobs="demo", delivered=4, failed=0, unfinished=0,
                                note="timed_out")) is False
    assert is_complete_run(dict(jobs="demo", delivered=4, failed=0, unfinished=0,
                                note="sim timeout")) is False
    assert is_complete_run(dict(jobs="demo", delivered=4, failed=0, unfinished=0,
                                note="")) is True
