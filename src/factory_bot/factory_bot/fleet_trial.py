# AI-assisted (Assignment 2): one-run fleet observer that appends a CSV metrics row
"""fleet_trial: watch one already-launched demo, send a job set, append one CSV row.

Ready (both modes): /fleet/state with map_paused false, every --robots pose + localization_ok,
and enough /delivery_request subscribers. Not-ready still writes a row (exit 0).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import time
import uuid
from dataclasses import dataclass, field

DEMO = [
    ("STORES", "ASSEMBLY_A", "routine"),
    ("TOOL_CRIB", "ASSEMBLY_B", "routine"),
    ("STORES", "QC_LAB", "urgent"),
    ("ASSEMBLY_B", "TOOL_CRIB", "routine"),
]
EIGHT = [
    ("STORES", "ASSEMBLY_A", "routine"),
    ("STORES", "QC_LAB", "urgent"),
    ("TOOL_CRIB", "ASSEMBLY_B", "routine"),
    ("TOOL_CRIB", "ASSEMBLY_A", "routine"),
    ("ASSEMBLY_A", "STORES", "routine"),
    ("ASSEMBLY_A", "TOOL_CRIB", "routine"),
    ("ASSEMBLY_B", "STORES", "routine"),
    ("ASSEMBLY_B", "ASSEMBLY_A", "routine"),
]
CONTACT_ON = 0.50
CONTACT_OFF = 0.55
GT_STALE_S = 1.0
GT_MISSING_FRAC = 0.05
DRIVE_STEP_M = 0.01

CSV_COLUMNS = [
    "stamp", "batch_index", "label", "robots", "coordination", "allocation", "algorithm",
    "mover_patience", "jobs", "delivered", "failed", "unfinished", "unassigned",
    "makespan_s", "wait_mean_s", "wait_max_s", "total_mean_s", "distance_m",
    "closest_m", "closest_pair", "contacts", "lost_robots", "sim_rtf", "note",
]


@dataclass
class SafetyTracker:
    """Closest approach and proximity events (centre distance < 0.50 m)."""

    closest_m: float = math.inf
    closest_pair: str | None = None
    contacts: int = 0
    _active: set = field(default_factory=set)

    def update(self, poses: dict, sim_t: float = 0.0) -> None:
        """Sample centre-to-centre distances among robots that have poses."""
        for a, b in itertools.combinations(sorted(poses), 2):
            d = math.dist(poses[a][:2], poses[b][:2])
            pair = f"{a}-{b}"
            if d < self.closest_m:
                self.closest_m, self.closest_pair = d, pair
            if d < CONTACT_ON:
                if pair not in self._active:
                    self._active.add(pair)
                    self.contacts += 1
            elif d > CONTACT_OFF:
                self._active.discard(pair)


@dataclass
class DriveMeter:
    """Integrate ground-truth path length with a 1 cm anchor (no per-step drop)."""

    distance_m: float = 0.0
    anchor: tuple | None = None
    samples: int = 0
    last_t: float | None = None
    missing_ticks: int = 0
    total_ticks: int = 0

    def sample(self, pose, sim_t: float) -> None:
        """Accumulate driven metres from a ground-truth pose sample."""
        self.samples += 1
        self.last_t = sim_t
        if pose is None:
            return
        xy = (pose[0], pose[1])
        if self.anchor is None:
            self.anchor = xy
            return
        d = math.dist(self.anchor, xy)
        if d >= DRIVE_STEP_M:
            self.distance_m += d
            self.anchor = xy

    def tick_coverage(self, pose, sim_t: float, have_started: bool) -> None:
        """Track fraction of ticks with missing/stale ground truth after jobs start."""
        if not have_started:
            return
        self.total_ticks += 1
        stale = pose is None or self.last_t is None or (sim_t - self.last_t) > GT_STALE_S
        if stale:
            self.missing_ticks += 1


def job_list(name: str):
    """Return named job tuples (pickup, dropoff, priority)."""
    if name == "demo":
        return list(DEMO)
    if name == "eight":
        return list(EIGHT)
    raise ValueError(f"unknown job set {name!r}")


def jobs_requested(name: str) -> int:
    """How many jobs a named set sends."""
    return len(job_list(name))


def cargo_station_names(stations: dict) -> set:
    """Station names that may transfer cargo."""
    return {n for n, spec in stations.items() if spec.get("cargo", True)}


def eight_jobs_legal(stations: dict) -> bool:
    """True when every EIGHT pair is a legal cargo station pair."""
    cargo = cargo_station_names(stations)
    return all(p in cargo and d in cargo and p != d for p, d, _ in EIGHT)


def ready_missing(fleet: dict, loc: dict, robots: list, coordination: str, n_listeners: int):
    """Return a short string of what is missing for ready, or '' if ready."""
    if not fleet:
        return "no /fleet/state"
    miss = []
    if fleet.get("map_paused") is True:
        miss.append("map_paused")
    fleet_robots = fleet.get("robots") or {}
    for r in robots:
        if loc.get(r) is not True:
            miss.append(f"{r}:localization_ok")
        rec = fleet_robots.get(r) or {}
        if not rec.get("pose"):
            miss.append(f"{r}:pose")
    need = len(robots) if coordination == "peer" else 1
    if n_listeners < need:
        miss.append(f"listeners={n_listeners}<{need}")
    return ",".join(miss)


def ingest_fleet_by_uid(tracked: dict, fleet: dict, now: float) -> None:
    """Update only THIS run's jobs (keys = uids sent). Match cargo_jobs by id only."""
    for name, rec in (fleet.get("robots") or {}).items():
        jid = rec.get("job")
        job = tracked.get(jid)
        if job is None:
            continue
        job["robot"] = name
        if job["assigned"] is None:
            job["assigned"] = now
            job["wait_s"] = round(now - job["sent"], 2)
            if job["state"] == "WAITING":
                job["state"] = "ASSIGNED"
    for cj in fleet.get("cargo_jobs") or []:
        jid = cj.get("id")
        job = tracked.get(jid)
        if job is None:
            continue
        state = cj.get("state")
        if cj.get("robot"):
            job["robot"] = cj["robot"]
        if state in ("ASSIGNED", "PICKED", "DELIVERED", "FAILED"):
            if job["assigned"] is None:
                job["assigned"] = now
                job["wait_s"] = round(now - job["sent"], 2)
            if state in ("DELIVERED", "FAILED") and job["finished"] is None:
                stamp = cj.get("delivered") if state == "DELIVERED" else cj.get("failed")
                if stamp is not None:
                    try:
                        job["finished"] = float(stamp)
                        job["finish_from"] = "fleet_stamp"
                    except (TypeError, ValueError):
                        job["finished"] = now
                        job["finish_from"] = "observed"
                else:
                    job["finished"] = now
                    job["finish_from"] = "observed"
                job["total_s"] = round(job["finished"] - job["sent"], 2)
                job["state"] = state
            elif state in ("ASSIGNED", "PICKED") and job["state"] not in ("DELIVERED", "FAILED"):
                job["state"] = state


def summarise_jobs(tracked: list, end_sim: float | None = None) -> dict:
    """Aggregate waits (assigned jobs), totals (delivered only), unassigned count."""
    delivered = [j for j in tracked if j.get("state") == "DELIVERED"]
    failed = [j for j in tracked if j.get("state") == "FAILED"]
    assigned = [j for j in tracked
                if j.get("assigned") is not None or j.get("wait_s") is not None]
    unassigned = [j for j in tracked if j not in assigned]
    waits = [j["wait_s"] for j in assigned if j.get("wait_s") is not None]
    totals = [j["total_s"] for j in delivered if j.get("total_s") is not None]
    finish_stamps = [j["finished"] for j in tracked
                     if j.get("state") in ("DELIVERED", "FAILED") and j.get("finished") is not None]
    note_bits = []
    wait_max = max(waits) if waits else None
    if unassigned:
        wait_max = None
        note_bits.append(f"unassigned={len(unassigned)}: wait_max blank")
    makespan = None
    sents = [j["sent"] for j in tracked if j.get("sent") is not None]
    if sents and finish_stamps and len(finish_stamps) == len(tracked):
        makespan = max(finish_stamps) - min(sents)
        if any(j.get("finish_from") == "observed" for j in tracked
               if j.get("state") in ("DELIVERED", "FAILED")):
            note_bits.append("makespan used observed finish (no fleet stamp)")
    elif sents and end_sim is not None:
        makespan = end_sim - min(sents)
        note_bits.append("makespan used end observation (incomplete)")
    return {
        "delivered": len(delivered),
        "failed": len(failed),
        "unfinished": len(tracked) - len(delivered) - len(failed),
        "unassigned": len(unassigned),
        "makespan_s": makespan,
        "wait_mean_s": (sum(waits) / len(waits)) if waits else None,
        "wait_max_s": wait_max,
        "total_mean_s": (sum(totals) / len(totals)) if totals else None,
        "note_bits": note_bits,
    }


def safety_ok(meters: dict, robots: list) -> tuple:
    """Return (ok, note). ok False when any robot missing/stale >5% of ticks."""
    bad = []
    for r in robots:
        m = meters.get(r)
        if m is None or m.total_ticks == 0 or m.samples == 0:
            bad.append(r)
            continue
        if m.missing_ticks / m.total_ticks > GT_MISSING_FRAC:
            bad.append(r)
    if bad:
        return False, "ground truth missing/stale: " + ",".join(bad)
    return True, ""


def poses_for_safety(truth: dict, truth_t: dict, robots: list, now: float,
                     stale_s: float = GT_STALE_S) -> dict:
    """Poses fresh enough for closest/contacts (drop frozen GT streams)."""
    out = {}
    for r in robots:
        if truth.get(r) is None or truth_t.get(r) is None:
            continue
        if now - truth_t[r] > stale_s:
            continue
        out[r] = truth[r]
    return out


def append_row(path: str, row: dict) -> None:
    """Append one row; error if an existing header disagrees."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, newline="") as f:
            existing = next(csv.reader(f), [])
        if existing and existing != list(CSV_COLUMNS):
            raise SystemExit(
                f"CSV header mismatch in {path}:\n  file: {existing}\n  need: {list(CSV_COLUMNS)}")
        new = False
    else:
        new = True
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_COLUMNS})


def _blank_job_metrics(row: dict) -> None:
    """Clear job timing/distance cells for a not-ready / killed row."""
    for k in ("delivered", "failed", "unfinished", "unassigned", "makespan_s",
              "wait_mean_s", "wait_max_s", "total_mean_s", "distance_m",
              "closest_m", "closest_pair", "contacts", "lost_robots", "sim_rtf"):
        row[k] = ""


def _rnd(v):
    return None if v is None else round(float(v), 2)


def _load_job_rows(jobs_csv: str, uids: set) -> dict:
    """Last jobs.csv row per uid (for delivered stamps / wait_s when present)."""
    out = {}
    if not jobs_csv or not os.path.exists(jobs_csv):
        return out
    with open(jobs_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("id") in uids:
                out[row["id"]] = row
    return out


def apply_jobs_csv(tracked: dict, csv_rows: dict, end_sim: float | None,
                   allow_complete: bool = True) -> None:
    """Override wait/finish from jobs.csv rows for THIS run's uids.

    When allow_complete is False (sim-timeout path), do not promote a job to
    DELIVERED from jobs.csv — that would fake a complete run.
    """
    for uid, job in tracked.items():
        crow = csv_rows.get(uid)
        if not crow:
            continue
        if crow.get("wait_s") not in (None, "") and job["assigned"] is not None:
            job["wait_s"] = float(crow["wait_s"])
        if crow.get("state") == "DELIVERED" and crow.get("delivered") not in (None, ""):
            if not allow_complete and job.get("state") != "DELIVERED":
                # Keep stamp for makespan if already delivered in fleet state;
                # never invent DELIVERED after a sim timeout.
                if job.get("finished") is None:
                    job["finished"] = float(crow["delivered"])
                    job["finish_from"] = "jobs_csv"
                    job["total_s"] = round(job["finished"] - job["sent"], 2)
                continue
            job["state"] = "DELIVERED"
            job["finished"] = float(crow["delivered"])
            job["finish_from"] = "jobs_csv"
            job["total_s"] = round(job["finished"] - job["sent"], 2)
        elif crow.get("state") == "FAILED":
            job["state"] = "FAILED"
            if job["finished"] is None:
                job["finished"] = end_sim if end_sim is not None else job["sent"]
                job["finish_from"] = "observed"
                job["total_s"] = round(job["finished"] - job["sent"], 2)


def delivered_uids_have_csv(tracked: dict, csv_rows: dict) -> bool:
    """True when every DELIVERED tracked job has a jobs.csv row."""
    for uid, job in tracked.items():
        if job.get("state") == "DELIVERED" and uid not in csv_rows:
            return False
    return True


def build_metric_fields(tracked: list, meters: dict, robots: list, safety: SafetyTracker,
                        loc: dict, first_sim, end_sim, wall0, wall1, extra_notes=None,
                        timed_out: bool = False) -> dict:
    """Pure row metrics from tracked jobs + GT meters (for tests)."""
    agg = summarise_jobs(tracked, end_sim)
    ok_gt, gt_note = safety_ok(meters, robots)
    gt_missing = any(meters[r].samples == 0 for r in robots)
    # Same staleness rule as safety: blank distance when GT missing OR stale.
    distance = None if (gt_missing or not ok_gt) else sum(meters[r].distance_m for r in robots)
    notes = list(extra_notes or [])
    notes.extend(agg["note_bits"])
    if timed_out:
        notes.append("timed_out")
    if gt_missing:
        notes.append("ground truth missing: distance blank")
    elif not ok_gt:
        notes.append("distance blank: ground truth stale")
    if gt_note:
        notes.append(gt_note)
    # On timeout, blank safety + distance even if GT looked fine during the long window.
    if timed_out:
        ok_gt = False
        distance = None
    sim_span = (end_sim - first_sim) if first_sim is not None and end_sim is not None else 0.0
    wall_span = max((wall1 or 0) - (wall0 or 0), 1e-6)
    lost = sum(1 for r in robots if loc.get(r) is False)
    return {
        "delivered": agg["delivered"], "failed": agg["failed"],
        "unfinished": agg["unfinished"], "unassigned": agg["unassigned"],
        "makespan_s": _rnd(agg["makespan_s"]),
        "wait_mean_s": _rnd(agg["wait_mean_s"]),
        "wait_max_s": _rnd(agg["wait_max_s"]),
        "total_mean_s": _rnd(agg["total_mean_s"]),
        "distance_m": _rnd(distance),
        "closest_m": (None if (not ok_gt or safety.closest_m == math.inf)
                      else round(safety.closest_m, 3)),
        "closest_pair": "" if not ok_gt else (safety.closest_pair or ""),
        "contacts": "" if not ok_gt else safety.contacts,
        "lost_robots": lost,
        "sim_rtf": round(sim_span / wall_span, 3) if sim_span else "",
        "note": "; ".join(n for n in notes if n),
    }


def check_csv_header(path: str) -> None:
    """Exit if an existing CSV header disagrees with CSV_COLUMNS."""
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, newline="") as f:
        existing = next(csv.reader(f), [])
    if existing and existing != list(CSV_COLUMNS):
        raise SystemExit(
            f"CSV header mismatch in {path}:\n  file: {existing}\n  need: {list(CSV_COLUMNS)}")


def main(args=None):
    """Run the observer; always write a row and exit 0 (unless CSV header mismatch)."""
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from std_msgs.msg import Bool, String

    ap = argparse.ArgumentParser(description="Observe one fleet demo and append a CSV row")
    ap.add_argument("--robots", default="robot1,robot2,robot3")
    ap.add_argument("--jobs", default="demo", choices=["demo", "eight"])
    ap.add_argument("--gap", type=float, default=1.0, help="SIM seconds between requests")
    ap.add_argument("--ready", type=float, default=180.0, help="wall seconds to wait for ready")
    ap.add_argument("--timeout", type=float, default=1500.0, help="sim seconds after first send")
    ap.add_argument("--coordination", default="central")
    ap.add_argument("--allocation", default="greedy")
    ap.add_argument("--algorithm", default="astar")
    ap.add_argument("--mover_patience", default="8.0")
    ap.add_argument("--label", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--batch-index", type=int, default=0)
    ap.add_argument("--stamp", default="", help="run-start stamp (default: first request time)")
    ap.add_argument("--output", default=os.path.expanduser(
        "~/factory_ws/results/assignment2/fleet_trials.csv"))
    ap.add_argument("--jobs-csv", default=os.path.expanduser("~/factory_ws/results/jobs.csv"))
    argv = list(args) if args is not None else None
    if argv is None:
        import sys
        argv, raw, i = [], sys.argv[1:], 0
        while i < len(raw):
            if raw[i] == "--ros-args":
                i += 1
                while i < len(raw) and raw[i] != "--":
                    i += 1
                if i < len(raw) and raw[i] == "--":
                    i += 1
                continue
            if raw[i] == "--":
                i += 1
                continue
            argv.append(raw[i]); i += 1
    a, ros_args = ap.parse_known_args(argv)
    robots = [r.strip() for r in a.robots.split(",") if r.strip()]
    jobs_spec = job_list(a.jobs)
    want = len(jobs_spec)
    label = a.label or f"{a.coordination}_{a.allocation}_{a.jobs}"
    check_csv_header(a.output)
    run_stamp = a.stamp or ""  # filled at first request if empty

    def base_row(note):
        return {
            "stamp": run_stamp or time.strftime("%Y-%m-%dT%H:%M:%S"),
            "batch_index": a.batch_index,
            "label": label, "robots": len(robots), "coordination": a.coordination,
            "allocation": a.allocation, "algorithm": a.algorithm,
            "mover_patience": a.mover_patience, "jobs": a.jobs, "note": note,
        }

    rclpy.init(args=ros_args)
    node = Node("fleet_trial",
                parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    loc = {r: None for r in robots}
    truth = {r: None for r in robots}
    truth_t = {r: None for r in robots}
    fleet = {}
    safety = SafetyTracker()
    meters = {r: DriveMeter() for r in robots}
    tracked = {}

    for r in robots:
        node.create_subscription(
            Bool, f"/{r}/localization_ok",
            lambda m, r=r: loc.__setitem__(r, bool(m.data)), 10)
        node.create_subscription(
            Odometry, f"/{r}/ground_truth",
            lambda m, r=r: _on_truth(truth, truth_t, meters, r, m, node), 50)
    def _on_fleet(m):
        fleet.clear()
        fleet.update(json.loads(m.data))

    node.create_subscription(String, "/fleet/state", _on_fleet, 10)
    req_pub = node.create_publisher(String, "/delivery_request", 10)

    def sim_now():
        return node.get_clock().now().nanoseconds * 1e-9

    def spin_once(timeout=0.05):
        rclpy.spin_once(node, timeout_sec=timeout)
        now = sim_now()
        if tracked:
            ingest_fleet_by_uid(tracked, fleet, now)
        for r in robots:
            meters[r].tick_coverage(truth.get(r), now, bool(tracked))
        poses = poses_for_safety(truth, truth_t, robots, now)
        if len(poses) >= 2:
            safety.update(poses, now)

    def spin_wall(seconds):
        end = time.time() + seconds
        while time.time() < end:
            spin_once(0.05)

    def spin_sim_gap(gap_s, wall_cap=30.0):
        """Sleep gap_s of SIM time (wall-capped)."""
        t0 = sim_now()
        wall_end = time.time() + wall_cap
        while sim_now() - t0 < gap_s and time.time() < wall_end:
            spin_once(0.05)

    # --- ready ---
    t_ready0 = time.time()
    if not run_stamp:
        run_stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    missing = "timeout"
    while time.time() - t_ready0 < a.ready:
        spin_wall(0.5)
        missing = ready_missing(fleet, loc, robots, a.coordination,
                                req_pub.get_subscription_count())
        if not missing:
            break
    else:
        row = base_row("not ready: " + missing)
        _blank_job_metrics(row)
        append_row(a.output, row)
        node.get_logger().error(f"fleet_trial not ready: {missing}")
        node.destroy_node(); rclpy.try_shutdown()
        return 0

    ready_wall = time.time() - t_ready0
    node.get_logger().info(
        f"ready after {ready_wall:.1f}s wall "
        f"(map_paused={fleet.get('map_paused')!r}, listeners={req_pub.get_subscription_count()})")

    safety.closest_m, safety.closest_pair, safety.contacts = math.inf, None, 0
    safety._active.clear()
    for m in meters.values():
        m.distance_m, m.anchor, m.samples = 0.0, None, 0
        m.missing_ticks, m.total_ticks = 0, 0

    # --- send jobs in SIM time ---
    first_sim = None
    wall0 = time.time()
    run_stamp = time.strftime("%Y-%m-%dT%H:%M:%S")  # wall time of first request
    for pickup, dropoff, priority in jobs_spec:
        uid = uuid.uuid4().hex[:12]
        t = sim_now()
        if first_sim is None:
            first_sim = t
        tracked[uid] = {
            "id": uid, "pickup": pickup, "dropoff": dropoff, "priority": priority,
            "sent": t, "assigned": None, "finished": None, "state": "WAITING",
            "wait_s": None, "total_s": None, "robot": "", "finish_from": None,
        }
        req_pub.publish(String(data=json.dumps(
            {"pickup": pickup, "dropoff": dropoff, "priority": priority, "uid": uid, "id": uid})))
        node.get_logger().info(f"sent {priority} {pickup}->{dropoff} uid={uid}")
        spin_sim_gap(a.gap)

    # --- watch only THIS run's uids; poll jobs.csv about once per wall second ---
    end_sim = None
    timed_out = False
    last_csv_wall = 0.0
    last_sim_seen = sim_now()
    last_sim_wall = time.time()
    clock_stalled = False
    while True:
        spin_once(0.05)
        now = sim_now()
        if now > last_sim_seen + 1e-6:
            last_sim_seen = now
            last_sim_wall = time.time()
        elif time.time() - last_sim_wall > 30.0:
            node.get_logger().warn("fleet_trial: sim clock stalled")
            end_sim = now
            timed_out = True
            clock_stalled = True
            break
        if time.time() - last_csv_wall >= 1.0:
            last_csv_wall = time.time()
            apply_jobs_csv(tracked, _load_job_rows(a.jobs_csv, set(tracked)), now,
                           allow_complete=True)
        done = sum(j["state"] in ("DELIVERED", "FAILED") for j in tracked.values())
        if done >= want:
            end_sim = max(j["finished"] for j in tracked.values()
                          if j.get("finished") is not None)
            break
        if first_sim is not None and now - first_sim >= a.timeout:
            node.get_logger().warn("fleet_trial: sim timeout")
            end_sim = now
            timed_out = True
            break

    wall1 = time.time()
    # Re-read jobs.csv until every DELIVERED uid has a row (3 s sim, 10 s wall).
    t_poll0 = sim_now()
    t_poll_wall = time.time()
    csv_rows = {}
    while sim_now() - t_poll0 < 3.0 and time.time() - t_poll_wall < 10.0:
        csv_rows = _load_job_rows(a.jobs_csv, set(tracked))
        apply_jobs_csv(tracked, csv_rows, end_sim, allow_complete=not timed_out)
        if delivered_uids_have_csv(tracked, csv_rows):
            break
        spin_once(0.05)

    extra = [a.note] if a.note else []
    if clock_stalled:
        extra.append("sim clock stalled")
    metrics = build_metric_fields(
        list(tracked.values()), meters, robots, safety, loc,
        first_sim, end_sim, wall0, wall1,
        extra_notes=extra,
        timed_out=timed_out)
    row = base_row(metrics.pop("note"))
    row.update(metrics)
    append_row(a.output, row)
    node.get_logger().info(
        f"wrote {a.output}: delivered={row['delivered']} makespan={row['makespan_s']}")
    node.destroy_node()
    rclpy.try_shutdown()
    return 0


def _on_truth(truth, truth_t, meters, robot, msg, node):
    xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
    t = node.get_clock().now().nanoseconds * 1e-9
    truth[robot] = xy
    truth_t[robot] = t
    meters[robot].sample(xy, t)


if __name__ == "__main__":
    raise SystemExit(main())
