# AI-assisted (Assignment 2): ROS-free comparison tables — one table per input file
"""compare: independent tables from Assignment 2 result CSVs (no cross-file joins).

  python -m factory_bot.compare --root . --out /tmp/a2-tables
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from factory_bot.fleet_trial import jobs_requested
from factory_bot.tour_sim_rtf import sim_rtf_ratio

MISSING = "not measured"

CONFIG_KEYS = ("label", "robots", "coordination", "allocation", "algorithm",
               "mover_patience", "jobs")


def _read_csv(path: Path):
    """Return list of dict rows, or None when absent (# comment lines skipped)."""
    if path is None or not path.is_file():
        return None
    with path.open(newline="") as f:
        lines = (ln for ln in f if not ln.lstrip().startswith("#"))
        return list(csv.DictReader(lines))


def _f(row, key):
    """Parse a float cell; None when missing or non-numeric."""
    if row is None or key not in row or row[key] in (None, ""):
        return None
    try:
        return float(row[key])
    except (TypeError, ValueError):
        return None


def _i(row, key):
    """Parse an int cell; None when missing."""
    v = _f(row, key)
    return None if v is None else int(v)


def _mean_minmax(values):
    """Format mean (min-max) or MISSING."""
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return MISSING
    arr = np.asarray(vals, dtype=float)
    return f"{arr.mean():.1f} ({arr.min():.1f}-{arr.max():.1f})"


def _mean(values, fmt="{:.1f}"):
    """Format a plain mean or MISSING."""
    vals = [v for v in values if v is not None]
    if not vals:
        return MISSING
    return fmt.format(float(np.mean(vals)))


def _write_table(path: Path, headers, rows, footnotes):
    """Write Markdown and CSV; empty input → one all-MISSING row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{h: MISSING for h in headers}]
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(h, MISSING)) for h in headers) + " |")
    lines.append("")
    for note in footnotes:
        lines.append(f"- {note}")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")
    with path.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for row in rows:
            w.writerow({h: row.get(h, MISSING) for h in headers})


def config_tuple(row) -> tuple:
    """Identity of a fleet configuration."""
    return tuple(str(row.get(k, "")) for k in CONFIG_KEYS)


def is_complete_run(row) -> bool:
    """delivered==jobs sent, failed=unfinished=0, note has no not-ready/killed/timed_out."""
    jobs = row.get("jobs") or ""
    try:
        want = jobs_requested(jobs)
    except ValueError:
        return False
    if _i(row, "delivered") != want:
        return False
    if (_i(row, "failed") or 0) != 0:
        return False
    if (_i(row, "unfinished") or 0) != 0:
        return False
    note = (row.get("note") or "").lower()
    if any(s in note for s in (
            "not ready", "killed", "timed_out", "sim timeout", "clock stalled")):
        return False
    return True


def group_fleet_configs(fleet_rows):
    """Group by config tuple; error if one label maps to two different tuples."""
    by_label = defaultdict(set)
    by_cfg = defaultdict(list)
    for row in fleet_rows or []:
        cfg = config_tuple(row)
        by_label[row.get("label") or "?"].add(cfg)
        by_cfg[cfg].append(row)
    for label, cfgs in by_label.items():
        if len(cfgs) > 1:
            raise SystemExit(
                f"label {label!r} appears with different configurations: {sorted(cfgs)}")
    return by_cfg


def is_a1_config(cfg: tuple) -> bool:
    """Assignment 1 shape: 2 robots, central, greedy, A* (jobs/patience matched separately)."""
    _label, robots, coord, alloc, alg, _pat, _jobs = cfg
    return (robots == "2" and coord == "central" and alloc == "greedy"
            and (alg or "astar") == "astar")


def is_never_started(row) -> bool:
    """True when the run never became ready / never sent jobs."""
    note = (row.get("note") or "").lower()
    return note.startswith("not ready") or note.startswith("launch failed")


def _a1_cfgs_for(by_cfg, jobs: str, patience: str):
    """A1 configs with the same job set and mover_patience; fail if two labels match."""
    matches = [cfg for cfg in by_cfg if is_a1_config(cfg)
               and cfg[6] == jobs and str(cfg[5]) == str(patience)]
    if len(matches) > 1:
        labels = sorted({c[0] for c in matches})
        raise SystemExit(
            f"multiple A1 baselines for jobs={jobs!r} mover_patience={patience!r}: {labels}")
    return matches[0] if matches else None


def _safety_cells(complete):
    """closest / contacts / lost over complete runs with measured safety; n shown."""
    closest = [_f(r, "closest_m") for r in complete if _f(r, "closest_m") is not None]
    prox = [_i(r, "contacts") for r in complete if r.get("contacts") not in (None, "")]
    lost = [_i(r, "lost_robots") for r in complete
            if r.get("lost_robots") not in (None, "")]
    return {
        "closest": (f"{min(closest):.3f} (n={len(closest)})" if closest else MISSING),
        "proximity": (
            f"{sum(prox)} total over {len(prox)} complete runs" if prox else MISSING),
        "lost": (f"{sum(lost)} (n={len(lost)})" if lost else MISSING),
        "n_close": len(closest),
        "n_prox": len(prox),
        "prox_sum": sum(prox) if prox else None,
        "closest_min": min(closest) if closest else None,
    }


# ---------------------------------------------------------------------------
# 1. table_fleet
# ---------------------------------------------------------------------------

def table_fleet(fleet_rows, out_dir: Path):
    """One row per fleet configuration from fleet_trials.csv only."""
    headers = [
        "label", "runs", "never_started", "complete", "delivered", "makespan", "wait_mean",
        "closest_min", "proximity_events", "lost_robots", "sim_rtf", "vs_a1_baseline",
    ]
    footnotes = [
        "Source: results/assignment2/fleet_trials.csv "
        "(label, robots, coordination, allocation, algorithm, mover_patience, jobs, "
        "delivered, failed, unfinished, makespan_s, wait_mean_s, closest_m, contacts, "
        "lost_robots, sim_rtf, note).",
        "runs = complete/started (started = all rows for the label). never_started = "
        "rows whose note starts with 'not ready' or 'launch failed'. "
        "Complete run: delivered == jobs sent, failed=unfinished=0, note has no "
        "'not ready'/'killed'/'timed_out'/'sim timeout'. A run that hits the sim-time "
        "limit is noted timed_out and excluded (limit itself is not a CSV column; "
        "batch default 1500 s).",
        "delivered counts only over runs that became ready and have a numeric delivered "
        "(never-started / unknown blank → omitted from both sides; never shown as 0/N). "
        "Safety (closest_min, proximity_events, lost_robots): complete runs only, n shown; "
        "proximity_events is the sum of contacts over those n runs. "
        "vs_a1_baseline: 2-robot central greedy A* with the SAME jobs and mover_patience.",
    ]
    if fleet_rows is None or len(fleet_rows) == 0:
        _write_table(out_dir / "table_fleet", headers,
                     [{h: MISSING for h in headers}], footnotes)
        return

    by_cfg = group_fleet_configs(fleet_rows)

    out_rows = []
    for cfg in sorted(by_cfg, key=lambda c: c[0]):
        rows = by_cfg[cfg]
        label, _robots, _coord, _alloc, _alg, pat, jobs = cfg
        started_n = len(rows)
        never = [r for r in rows if is_never_started(r)]
        complete = [r for r in rows if is_complete_run(r)]
        # Jobs only over runs that became ready and recorded a delivered count.
        measured = [r for r in rows
                    if not is_never_started(r) and _i(r, "delivered") is not None]
        want = jobs_requested(jobs) if jobs in ("demo", "eight") else None
        if measured and want is not None:
            delivered_s = f"{sum(_i(r, 'delivered') for r in measured)}/{want * len(measured)}"
        elif measured:
            delivered_s = str(sum(_i(r, "delivered") for r in measured))
        else:
            delivered_s = MISSING
        ms = [_f(r, "makespan_s") for r in complete]
        waits = [_f(r, "wait_mean_s") for r in complete]
        safety = _safety_cells(complete)
        rtfs = [_f(r, "sim_rtf") for r in complete if _f(r, "sim_rtf") is not None]

        a1_cfg = _a1_cfgs_for(by_cfg, jobs, pat)
        base = ([r for r in by_cfg[a1_cfg] if is_complete_run(r)] if a1_cfg else [])
        ratio = MISSING
        if not is_a1_config(cfg) and a1_cfg is None:
            ratio = MISSING
        elif not is_a1_config(cfg) and base and complete:
            b_ms = [v for v in (_f(r, "makespan_s") for r in base) if v is not None]
            m_ms = [v for v in ms if v is not None]
            if b_ms and m_ms:
                ratio = (f"{(float(np.mean(m_ms)) / float(np.mean(b_ms))):.2f}x "
                         f"(n={len(m_ms)}/{len(b_ms)})")

        out_rows.append({
            "label": label,
            "runs": f"{len(complete)}/{started_n}",
            "never_started": len(never),
            "complete": len(complete),
            "delivered": delivered_s,
            "makespan": (_mean_minmax(ms) if complete else "no complete run"),
            "wait_mean": (_mean(waits) if complete else "no complete run"),
            "closest_min": safety["closest"],
            "proximity_events": safety["proximity"],
            "lost_robots": safety["lost"],
            "sim_rtf": _mean(rtfs, "{:.3f}") if rtfs else MISSING,
            "vs_a1_baseline": ratio if not is_a1_config(cfg) else "—",
        })
    _write_table(out_dir / "table_fleet", headers, out_rows, footnotes)


# ---------------------------------------------------------------------------
# 2. table_a1_vs_a2  (same fleet_trials.csv only)
# ---------------------------------------------------------------------------

def table_a1_vs_a2(fleet_rows, out_dir: Path):
    """A1 (2 central greedy A*) vs every other config, per job set — fleet CSV only."""
    headers = [
        "jobs", "compared_label", "a1_makespan", "compared_makespan", "makespan_ratio",
        "a1_wait", "compared_wait", "a1_distance", "compared_distance",
        "a1_closest", "compared_closest", "a1_proximity", "compared_proximity",
        "a1_n_complete", "compared_n_complete",
    ]
    footnotes = [
        "Source: results/assignment2/fleet_trials.csv only "
        "(makespan_s, wait_mean_s, distance_m, closest_m, contacts).",
        "Assignment 1 baseline: robots=2, coordination=central, allocation=greedy, "
        "algorithm=astar, SAME jobs and SAME mover_patience as the compared row "
        "(SystemExit if two such A1 labels exist). Metrics and safety over complete "
        "runs only; proximity is the sum of contacts over n complete runs with "
        "contacts measured. Ratio not measured if A1 has no complete run or patience "
        "differs (no matching baseline).",
    ]
    if fleet_rows is None or len(fleet_rows) == 0:
        _write_table(out_dir / "table_a1_vs_a2", headers,
                     [{h: MISSING for h in headers}], footnotes)
        return

    by_cfg = group_fleet_configs(fleet_rows)
    by_jobs = defaultdict(list)
    for cfg, rows in by_cfg.items():
        by_jobs[cfg[6]].append((cfg, rows))

    def agg(complete):
        ms = [_f(r, "makespan_s") for r in complete]
        wait = [_f(r, "wait_mean_s") for r in complete]
        dist = [_f(r, "distance_m") for r in complete if _f(r, "distance_m") is not None]
        safety = _safety_cells(complete)
        return {
            "makespan": _mean_minmax(ms) if complete else "no complete run",
            "wait": _mean(wait) if complete else "no complete run",
            "distance": _mean(dist) if dist else MISSING,
            "closest": safety["closest"],
            "proximity": safety["proximity"],
            "n": len(complete),
            "ms_mean": float(np.mean([v for v in ms if v is not None])) if any(
                v is not None for v in ms) else None,
        }

    out_rows = []
    for jobs in sorted(by_jobs):
        for cfg, rows in sorted(by_jobs[jobs], key=lambda x: x[0][0]):
            if is_a1_config(cfg):
                continue
            a1_cfg = _a1_cfgs_for(by_cfg, jobs, cfg[5])
            a1_complete = ([r for r in by_cfg[a1_cfg] if is_complete_run(r)]
                           if a1_cfg else [])
            a1 = agg(a1_complete)
            complete = [r for r in rows if is_complete_run(r)]
            other = agg(complete)
            if a1["ms_mean"] is not None and other["ms_mean"] is not None:
                ratio = f"{other['ms_mean'] / a1['ms_mean']:.2f}x"
            else:
                ratio = MISSING
            out_rows.append({
                "jobs": jobs,
                "compared_label": cfg[0],
                "a1_makespan": a1["makespan"],
                "compared_makespan": other["makespan"],
                "makespan_ratio": ratio,
                "a1_wait": a1["wait"],
                "compared_wait": other["wait"],
                "a1_distance": a1["distance"],
                "compared_distance": other["distance"],
                "a1_closest": a1["closest"],
                "compared_closest": other["closest"],
                "a1_proximity": a1["proximity"],
                "compared_proximity": other["proximity"],
                "a1_n_complete": a1["n"],
                "compared_n_complete": other["n"],
            })
    _write_table(out_dir / "table_a1_vs_a2", headers,
                 out_rows or [{h: MISSING for h in headers}], footnotes)


# ---------------------------------------------------------------------------
# 3. table_planners
# ---------------------------------------------------------------------------

def table_planners(planner_rows, out_dir: Path):
    """Per-algorithm planner stats from assignment2/planner_benchmark.csv only."""
    headers = [
        "algorithm", "valid_routes", "q_learned", "q_fallback",
        "mean_cost", "mean_time_ms",
        "paired_n", "paired_cost_ratio_mean", "paired_cost_ratio_max",
        "paired_time_q_ms", "paired_time_astar_ms",
    ]
    footnotes = [
        "Source: results/assignment2/planner_benchmark.csv "
        "(from, to, algorithm, used, valid, cost, time_ms).",
        "mean_cost / mean_time_ms over ALL valid pairs of that algorithm; for Q-learning, "
        "only rows with used==algorithm (fallback rows never enter cost/time).",
        "Paired A* comparison: pairs where Q used==requested AND A* valid; mean/max of "
        "cost_q/cost_astar and mean plan times of both on those same pairs (n shown).",
    ]
    if planner_rows is None or len(planner_rows) == 0:
        _write_table(out_dir / "table_planners", headers,
                     [{h: MISSING for h in headers}], footnotes)
        return

    def valid(r):
        return str(r.get("valid")).lower() in ("true", "1")

    by_alg = defaultdict(list)
    astar_by_pair = {}
    for row in planner_rows:
        alg = row.get("algorithm") or "?"
        by_alg[alg].append(row)
        if alg == "astar" and valid(row) and _f(row, "cost") is not None:
            astar_by_pair[(row.get("from"), row.get("to"))] = row

    out_rows = []
    for alg in sorted(by_alg):
        rows = by_alg[alg]
        valid_rows = [r for r in rows if valid(r)]
        is_q = (alg or "").startswith("qlearning")
        if is_q:
            learned = [r for r in valid_rows if r.get("used") == alg]
            fallback = [r for r in rows if r.get("used") and r.get("used") != alg]
            cost_src = learned
        else:
            learned, fallback, cost_src = [], [], valid_rows

        paired_ratios, paired_tq, paired_ta = [], [], []
        if is_q:
            for r in learned:
                a = astar_by_pair.get((r.get("from"), r.get("to")))
                cq, ca = _f(r, "cost"), (_f(a, "cost") if a else None)
                if a and ca and ca > 0 and cq is not None:
                    paired_ratios.append(cq / ca)
                    tq, ta = _f(r, "time_ms"), _f(a, "time_ms")
                    if tq is not None:
                        paired_tq.append(tq)
                    if ta is not None:
                        paired_ta.append(ta)

        out_rows.append({
            "algorithm": alg,
            "valid_routes": f"{len(valid_rows)}/{len(rows)}",
            "q_learned": str(len(learned)) if is_q else "—",
            "q_fallback": str(len(fallback)) if is_q else "—",
            "mean_cost": _mean([_f(r, "cost") for r in cost_src], "{:.1f}"),
            "mean_time_ms": _mean([_f(r, "time_ms") for r in cost_src], "{:.2f}"),
            "paired_n": (str(len(paired_ratios)) if is_q else "—"),
            "paired_cost_ratio_mean": (
                f"{float(np.mean(paired_ratios)):.3f}" if paired_ratios else
                (MISSING if is_q else "—")),
            "paired_cost_ratio_max": (
                f"{float(np.max(paired_ratios)):.3f}" if paired_ratios else
                (MISSING if is_q else "—")),
            "paired_time_q_ms": (
                _mean(paired_tq, "{:.2f}") if is_q else "—"),
            "paired_time_astar_ms": (
                _mean(paired_ta, "{:.2f}") if is_q else "—"),
        })
    _write_table(out_dir / "table_planners", headers, out_rows, footnotes)


# ---------------------------------------------------------------------------
# 4. table_learned
# ---------------------------------------------------------------------------

def _reached_interval_cell(mean, lo, hi, n) -> str:
    """One-decimal mean; with CI as 'm (lo-hi)', or 'm (n=1)' when n==1 / no bounds."""
    m = None
    try:
        if mean not in (None, ""):
            m = float(mean)
    except (TypeError, ValueError):
        m = None
    if m is None:
        return MISSING
    n_i = None
    try:
        if n not in (None, ""):
            n_i = int(float(n))
    except (TypeError, ValueError):
        n_i = None
    lo_f = hi_f = None
    try:
        if lo not in (None, ""):
            lo_f = float(lo)
        if hi not in (None, ""):
            hi_f = float(hi)
    except (TypeError, ValueError):
        lo_f = hi_f = None
    if n_i == 1 or lo_f is None or hi_f is None:
        return f"{m:.1f} (n=1)" if n_i == 1 else f"{m:.1f}"
    return f"{m:.1f} ({lo_f:.1f}-{hi_f:.1f})"


def table_learned(summary_rows, out_dir: Path):
    """One row per (algorithm, backend, huber) at largest steps — summary.csv only."""
    headers = [
        "algorithm", "backend", "huber", "steps", "n",
        "reached_c0", "reached_c05", "collisions_c0",
    ]
    footnotes = [
        "Source: results/navigation_v2/summary.csv "
        "(algorithm, backend, huber, steps, arenas, capture, n, "
        "reached_mean, reached_lo, reached_hi, collisions_mean).",
        "arenas=test only, largest steps per (algorithm, backend, huber); "
        "capture 0 and 0.5 as separate cells (mean to 1 decimal; "
        "interval 'm (lo-hi)' when n>1, else 'm (n=1)'). Never pooled.",
    ]
    if summary_rows is None or len(summary_rows) == 0:
        _write_table(out_dir / "table_learned", headers,
                     [{h: MISSING for h in headers}], footnotes)
        return

    test = [r for r in summary_rows if (r.get("arenas") or "") == "test"]
    by_key = defaultdict(list)
    for row in test:
        by_key[(row.get("algorithm"), row.get("backend"), row.get("huber"))].append(row)

    out_rows = []
    for key in sorted(by_key, key=lambda k: (k[0] or "", k[1] or "", k[2] or "")):
        rows = by_key[key]
        best = max((_i(r, "steps") or 0) for r in rows)
        at = [r for r in rows if (_i(r, "steps") or 0) == best]
        cell = {
            "algorithm": key[0] or "?", "backend": key[1] or "?", "huber": key[2] or "",
            "steps": best, "n": MISSING,
            "reached_c0": MISSING, "reached_c05": MISSING, "collisions_c0": MISSING,
        }
        for r in at:
            cap = _f(r, "capture")
            if cap is None:
                continue
            if abs(cap - 0.0) < 1e-9:
                cell["reached_c0"] = _reached_interval_cell(
                    r.get("reached_mean"), r.get("reached_lo"), r.get("reached_hi"),
                    r.get("n"))
                cell["collisions_c0"] = r.get("collisions_mean") or MISSING
                if r.get("n") not in (None, ""):
                    cell["n"] = r.get("n")
            elif abs(cap - 0.5) < 1e-9:
                cell["reached_c05"] = _reached_interval_cell(
                    r.get("reached_mean"), r.get("reached_lo"), r.get("reached_hi"),
                    r.get("n"))
                if cell["n"] == MISSING and r.get("n") not in (None, ""):
                    cell["n"] = r.get("n")
        out_rows.append(cell)
    _write_table(out_dir / "table_learned", headers, out_rows, footnotes)


# ---------------------------------------------------------------------------
# 5. table_shipped_vs_v2
# ---------------------------------------------------------------------------

def table_shipped_vs_v2(v2_data, shipped_rows, out_dir: Path):
    """Shipped TEST vs v2 winner TEST — from v2.json + shipped.csv only."""
    headers = [
        "algorithm", "backend",
        "shipped_reached_c0", "shipped_collisions_c0",
        "shipped_reached_c05", "shipped_collisions_c05",
        "v2_reached_c05", "v2_collisions_c05", "v2_source", "v2_shipped",
    ]
    footnotes = [
        "Sources: results/navigation_v2/v2.json (per-key validation/test blocks "
        "at capture 0.0/0.5, plus source/sha/shipped) and "
        "results/navigation_v2/shipped.csv (algorithm, backend, arenas, capture, "
        "reached, collisions).",
        "Every numeric column is TEST arenas only: shipped @ capture 0 (A1), "
        "shipped @ capture 0.5 (capture rule alone), v2 winner @ capture 0.5.",
    ]
    empty = not v2_data and (shipped_rows is None or len(shipped_rows) == 0)
    if empty:
        _write_table(out_dir / "table_shipped_vs_v2", headers,
                     [{h: MISSING for h in headers}], footnotes)
        return

    shipped = {}
    for r in shipped_rows or []:
        if (r.get("arenas") or "") != "test":
            continue
        key = (r.get("algorithm"), r.get("backend"))
        cap = _f(r, "capture")
        if cap is None:
            continue
        shipped.setdefault(key, {})[cap] = r

    winners = {}
    if isinstance(v2_data, dict):
        for key, entry in v2_data.items():
            if not isinstance(entry, dict):
                continue
            alg = entry.get("algorithm") or (key.split("/")[0] if isinstance(key, str) else "?")
            backend = entry.get("backend") or (
                key.split("/")[1] if isinstance(key, str) and "/" in key else "?")
            winners[(alg, backend)] = entry

    keys = sorted(set(shipped) | set(winners), key=lambda k: (k[0] or "", k[1] or ""))
    out_rows = []
    for key in keys:
        s_caps = shipped.get(key) or {}
        s0 = s_caps.get(0.0)
        s05 = s_caps.get(0.5)
        w = winners.get(key) or {}
        test = (w.get("test") or {}) if isinstance(w, dict) else {}
        t05 = test.get("0.5") or test.get(0.5) or {}
        out_rows.append({
            "algorithm": key[0] or "?",
            "backend": key[1] or "?",
            "shipped_reached_c0": (s0.get("reached") if s0 else None) or MISSING,
            "shipped_collisions_c0": (s0.get("collisions") if s0 else None) or MISSING,
            "shipped_reached_c05": (s05.get("reached") if s05 else None) or MISSING,
            "shipped_collisions_c05": (s05.get("collisions") if s05 else None) or MISSING,
            "v2_reached_c05": (t05.get("reached") if t05 else None) or MISSING,
            "v2_collisions_c05": (t05.get("collisions") if t05 else None) or MISSING,
            "v2_source": (w.get("source") if w else None) or MISSING,
            "v2_shipped": (
                str(w.get("shipped")) if w and w.get("shipped") is not None else MISSING),
        })
    _write_table(out_dir / "table_shipped_vs_v2", headers,
                 out_rows or [{h: MISSING for h in headers}], footnotes)


# ---------------------------------------------------------------------------
# 6. table_tours
# ---------------------------------------------------------------------------

_NAV_RESULTS = frozenset({"ARRIVED", "FAILED", "TIMEOUT"})
_INFRA_RESULTS = frozenset({"NOT_STARTED", "KILLED"})


def table_tours(tour_rows, out_dir: Path):
    """Per mode from gazebo_tours.csv — infra failures excluded from leg stats."""
    headers = [
        "mode", "tours_started", "tours_ran", "legs", "arrived",
        "travel_s", "goal_error_m", "blocked", "fallbacks", "sim_rtf",
    ]
    footnotes = [
        "Source: results/assignment2/gazebo_tours.csv "
        "(mode, repeat, result, travel_s, goal_error_m, blocked_count, sim_rtf, "
        "astar_fallbacks, planner_used, reason).",
        "tours_started = distinct (mode, repeat). tours_ran = tours with at least one "
        "ARRIVED/FAILED/TIMEOUT leg (nav_test wrote them). NOT_STARTED / KILLED legs "
        "(launch never ready, wall-killed, no CSV) count only in tours_started. "
        "legs / arrived / blocked / sim_rtf cover tours_ran only. "
        "travel_s / goal_error_m: ARRIVED only (n shown). For non-astar modes, those "
        "means use ARRIVED legs with astar_fallbacks!=1; fallbacks column is the sum of "
        "astar_fallbacks (initial plan only).",
    ]
    if tour_rows is None or len(tour_rows) == 0:
        _write_table(out_dir / "table_tours", headers,
                     [{h: MISSING for h in headers}], footnotes)
        return

    by_mode = defaultdict(list)
    for row in tour_rows:
        by_mode[row.get("mode") or "?"].append(row)

    out_rows = []
    for mode in sorted(by_mode):
        rows = by_mode[mode]
        by_rep = defaultdict(list)
        for r in rows:
            by_rep[str(r.get("repeat") or "")].append(r)
        tours_started = len(by_rep)
        ran_reps = []
        for rep, legs in by_rep.items():
            if any((x.get("result") or "") in _NAV_RESULTS for x in legs):
                ran_reps.append(rep)
        ran_rows = [r for rep in ran_reps for r in by_rep[rep]]
        arrived = [r for r in ran_rows if r.get("result") == "ARRIVED"]
        # Q-learning modes: do not present A* fallback ARRIVED legs as learned travel.
        alg_part = (mode.split("+")[0] if "+" in mode else mode)
        if alg_part.startswith("qlearning"):
            travel_src = [r for r in arrived
                          if str(r.get("astar_fallbacks") or "0") not in ("1", "true", "True")]
            note = " (learned only; fallbacks excluded)"
        else:
            travel_src, note = arrived, ""
        travels = [_f(r, "travel_s") for r in travel_src]
        errs = [_f(r, "goal_error_m") for r in travel_src]
        n_t = len([v for v in travels if v is not None])
        n_e = len([v for v in errs if v is not None])
        blocked = [_i(r, "blocked_count") for r in ran_rows
                   if r.get("blocked_count") not in (None, "")]
        fb = sum(_i(r, "astar_fallbacks") or 0 for r in ran_rows
                 if r.get("astar_fallbacks") not in (None, ""))
        # One sim_rtf sample per tour (same on every leg); take first non-blank per repeat.
        rtfs = []
        for rep in ran_reps:
            for r in by_rep[rep]:
                v = sim_rtf_ratio(r.get("sim_rtf"))
                if v is not None:
                    rtfs.append(v)
                    break
        travel_cell = (f"{_mean(travels)} (n={n_t}){note}" if n_t else MISSING)
        out_rows.append({
            "mode": mode,
            "tours_started": tours_started,
            "tours_ran": len(ran_reps),
            "legs": len(ran_rows),
            "arrived": len(arrived),
            "travel_s": travel_cell,
            "goal_error_m": (f"{_mean(errs, '{:.3f}')} (n={n_e})" if n_e else MISSING),
            "blocked": sum(blocked) if blocked else (0 if ran_rows else MISSING),
            "fallbacks": fb if ran_rows else MISSING,
            "sim_rtf": _mean(rtfs, "{:.3f}") if rtfs else MISSING,
        })
    _write_table(out_dir / "table_tours", headers, out_rows, footnotes)


# ---------------------------------------------------------------------------
# 7. table_allocation
# ---------------------------------------------------------------------------

def table_allocation(alloc_rows, out_dir: Path):
    """Per-size greedy/PSO/ACO vs optimum from allocation_quality.csv only."""
    headers = [
        "size", "method", "equal_opt", "gap_mean_pct", "gap_worst_pct", "mean_time_ms",
    ]
    footnotes = [
        "Source: results/assignment2/allocation_quality.csv "
        "(size, seed, greedy_cost, pso_cost, aco_cost, optimum_cost, *_s timings). "
        "Generator: 2-D Euclidean in [0,20]^2, RandomState(seed) per case, seeds 0..N-1, "
        "equal when abs(cost-opt)<1e-9; optimum = bitmask DP.",
    ]
    if alloc_rows is None or len(alloc_rows) == 0:
        _write_table(out_dir / "table_allocation", headers,
                     [{h: MISSING for h in headers}], footnotes)
        return

    by_size = defaultdict(list)
    for row in alloc_rows:
        by_size[row.get("size") or "?"].append(row)
    out_rows = []
    for size in sorted(by_size):
        group = by_size[size]
        for method, cost_k, time_k in (
            ("greedy", "greedy_cost", "greedy_s"),
            ("pso", "pso_cost", "pso_s"),
            ("aco", "aco_cost", "aco_s"),
        ):
            gaps, times, equal = [], [], 0
            for r in group:
                opt, cost = _f(r, "optimum_cost"), _f(r, cost_k)
                if opt is None or cost is None or opt == 0:
                    continue
                if abs(cost - opt) < 1e-9:
                    equal += 1
                gaps.append(100.0 * (cost - opt) / opt)
                t = _f(r, time_k)
                if t is not None:
                    times.append(t * 1000.0)  # ms
            out_rows.append({
                "size": size,
                "method": method,
                "equal_opt": f"{equal}/{len(group)}",
                "gap_mean_pct": _mean(gaps, "{:.2f}") if gaps else MISSING,
                "gap_worst_pct": f"{max(gaps):.2f}" if gaps else MISSING,
                "mean_time_ms": _mean(times, "{:.3f}") if times else MISSING,
            })
    _write_table(out_dir / "table_allocation", headers,
                 out_rows or [{h: MISSING for h in headers}], footnotes)


# ---------------------------------------------------------------------------
# run / main
# ---------------------------------------------------------------------------

def run(root: Path, out_dir: Path | None = None):
    """Build all independent tables under out_dir (default /tmp or --out)."""
    root = root.resolve()
    dest = (out_dir or Path("/tmp/a2-compare")).resolve()
    a2 = root / "results" / "assignment2"
    nav = root / "results" / "navigation_v2"

    fleet = _read_csv(a2 / "fleet_trials.csv")
    table_fleet(fleet, dest)
    table_a1_vs_a2(fleet, dest)
    table_planners(_read_csv(a2 / "planner_benchmark.csv"), dest)
    table_learned(_read_csv(nav / "summary.csv"), dest)
    v2_path = nav / "v2.json"
    v2_data = None
    if v2_path.is_file():
        try:
            v2_data = json.loads(v2_path.read_text())
        except (OSError, json.JSONDecodeError):
            v2_data = None
    table_shipped_vs_v2(v2_data, _read_csv(nav / "shipped.csv"), dest)
    table_tours(_read_csv(a2 / "gazebo_tours.csv"), dest)
    table_allocation(_read_csv(a2 / "allocation_quality.csv"), dest)
    return dest


def main(argv=None):
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Build Assignment 2 comparison tables")
    ap.add_argument("--root", default=".", help="workspace root containing results/")
    ap.add_argument("--out", default="/tmp/a2-compare",
                    help="output directory (default /tmp/a2-compare; not results/)")
    a = ap.parse_args(argv)
    dest = run(Path(a.root), Path(a.out))
    print(f"wrote tables under {dest}")


if __name__ == "__main__":
    main()
