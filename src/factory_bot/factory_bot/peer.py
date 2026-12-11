# AI-assisted (Assignment 2): per-robot peer node for auction jobs and local traffic rules.
"""peer: one node per robot. No fleet_manager / traffic_manager — robots agree on /swarm."""

import csv
import json
import math
import os
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Path
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from factory_bot.map_source import resolve_map_yaml


from factory_bot.planners import plan
from factory_bot.planning_grid import PlanningGrid
from factory_bot.protocol import (
    AuctionState,
    Bid,
    Claim,
    Done,
    Intent,
    Task,
    Yield,
    blocked_s_from,
    decode,
    encode,
    intent_to_view,
    reset_stale_backup_owner,
    should_republish_traffic,
    state_publisher_name,
    task_id_for,
    update_blocked_since,
)
from factory_bot.scheduler import Job, waiting_in_order
from factory_bot.traffic import MOVING, TrafficRules, remaining_route


CSV_COLUMNS = [
    "id",
    "priority",
    "pickup",
    "dropoff",
    "robot",
    "state",
    "allocation",
    "created",
    "assigned",
    "picked",
    "delivered",
    "wait_s",
    "to_pickup_s",
    "to_dropoff_s",
    "total_s",
    "distance_m",
    "attempts",
    "interrupted",
]

class Peer(Node):
    """Coordinate one robot through shared auctions and locally evaluated traffic rules."""

    def __init__(self):
        super().__init__("peer")
        share = get_package_share_directory("factory_bot")
        for n, v in (
            ("robot", "robot1"),
            ("robots", ["robot1", "robot2", "robot3"]),
            ("map_yaml", os.path.join(share, "maps", "factory_map.yaml")),
            ("algorithm", "astar"),
            ("dwell_s", 3.0),
            ("return_after_s", 10.0),
            ("results_csv", os.path.expanduser("~/factory_ws/results/jobs.csv")),
            ("intent_hz", 4.0),
            ("peer_silence_s", 2.5),
        ):
            self.declare_parameter(n, v)
        get = self.get
        self.robot, self.names = get("robot"), list(get("robots"))
        map_yaml = resolve_map_yaml(get("map_yaml"))
        self.grid = PlanningGrid.from_files(
            map_yaml,
            os.path.join(share, "config", "planning.yaml"),
            os.path.join(share, "config", "zones.yaml"),
        )
        self.map_yaml = map_yaml
        with open(os.path.join(share, "config", "stations.yaml")) as stations_file:
            self.stations = yaml.safe_load(stations_file)["stations"]
        named = "HOME_" + self.robot.replace("robot", "")
        self.home = named if named in self.stations else "HOME_1"
        self.auction = AuctionState(silence_s=float(get("peer_silence_s")))
        self.jobs, self.mine = {}, None
        self.state, self.target, self.sent_seq = "IDLE", None, 0
        self.until, self.idle_since, self.leg_m = 0.0, 0.0, 0.0
        self.status, self.path, self.intents = None, [], {}
        self.rules = TrafficRules(self.grid)
        self.traffic_sent, self.traffic_last, self.blocked_since = {}, -math.inf, None
        r = self.robot
        self.swarm_pub = self.create_publisher(String, "/swarm", 20)
        self.state_pub = self.create_publisher(String, "/fleet/state", 10)
        self.goto_pub = self.create_publisher(String, f"/{r}/goto", 10)
        self.traffic_pub = self.create_publisher(String, f"/{r}/traffic", 10)
        self.create_subscription(String, "/swarm", self.on_swarm, 20)
        self.create_subscription(String, "/delivery_request", self.on_request, 10)
        self.create_subscription(
            String,
            "/emergency_call",
            lambda m: self.get_logger().warn("peer mode: /emergency_call ignored"),
            10,
        )
        self.create_subscription(String, f"/{r}/nav_status", self.on_status, 10)
        plan_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(Path, f"/{r}/plan", self.on_path, plan_qos)
        self.create_timer(0.5, self.step)
        self.create_timer(1.0 / max(get("intent_hz"), 1.0), self.broadcast_intent)
        self.create_timer(0.25, self.traffic_tick)
        self.create_timer(1.0, self.publish_state, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f"peer {r}: auction+local traffic, map {map_yaml}")

    def get(self, name):
        """Read a configured ROS parameter at the point of use."""
        return self.get_parameter(name).value

    def now(self):
        """Read simulation time so auction and dwell deadlines match the navigators."""
        return self.get_clock().now().nanoseconds * 1e-9

    def emit(self, msg):
        """Broadcast a protocol message and apply it immediately to the local auction."""
        self.swarm_pub.publish(String(data=encode(msg)))
        self.auction.ingest(msg, self.now())

    def on_status(self, msg):
        """Cache this robot's navigator status for job progress and Intent broadcasts."""
        self.status = json.loads(msg.data)

    def on_path(self, msg):
        """Cache this robot's planned route for peer traffic prediction."""
        self.path = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]

    def on_request(self, msg):
        """Validate a delivery and announce its shared ID and receive time."""
        try:
            req = json.loads(msg.data)
            pickup, dropoff, priority = (
                req["pickup"],
                req["dropoff"],
                req.get("priority", "routine"),
            )
            if pickup not in self.stations or dropoff not in self.stations:
                raise ValueError(f"unknown station in {pickup} -> {dropoff}")
            if not all(self.stations[s].get("cargo", True) for s in (pickup, dropoff)):
                raise ValueError("Parking-only homes cannot transfer cargo")
            if priority not in ("routine", "urgent"):
                raise ValueError(f"priority must be routine or urgent, not {priority!r}")
        except (ValueError, KeyError) as e:
            self.get_logger().error(f"bad delivery request {msg.data!r}: {e}")
            return
        if not req.get("uid") and req.get("id") in (None, ""):
            self.get_logger().warn(
                "peer mode: request has neither uid nor id — identical requests cannot be told apart"
            )
        tid = task_id_for(pickup, dropoff, priority, req.get("uid", ""), req.get("id"))
        created = self.now()
        if tid in self.jobs:
            self.jobs[tid].created = min(self.jobs[tid].created, created)
            if tid in self.auction.tasks:
                self.auction.tasks[tid].created = min(self.auction.tasks[tid].created, created)
            return
        self.jobs[tid] = Job(tid, pickup, dropoff, priority, created=created)
        self.emit(Task(tid, pickup, dropoff, priority, created))
        self.get_logger().info(f"task {tid}: {priority} {pickup} -> {dropoff}")

    def on_swarm(self, msg):
        """Apply remote progress to the auction book and the dashboard job table."""
        try:
            m = decode(msg.data)
        except ValueError:
            return
        now = self.now()
        if isinstance(m, Intent) and m.robot == self.robot:
            self.intents[m.robot] = m
            return
        self.auction.ingest(m, now)
        if isinstance(m, Task):
            if m.id not in self.jobs:
                self.jobs[m.id] = Job(m.id, m.pickup, m.dropoff, m.priority, created=m.created)
            else:
                self.jobs[m.id].created = min(self.jobs[m.id].created, m.created)
        elif isinstance(m, Intent):
            self.intents[m.robot] = m
            if m.job and m.job in self.jobs:
                job = self.jobs[m.job]
                if job.state == "WAITING":
                    job.state, job.robot, job.assigned = "ASSIGNED", m.robot, now
                if m.picked and job.state in ("ASSIGNED", "WAITING"):
                    job.state = "PICKED"
            self._sync_claims_from_book(now)
            self._abort_if_lost_claim(now)
        elif isinstance(m, Claim):
            self._sync_claims_from_book(now)
            self._abort_if_lost_claim(now)
        elif isinstance(m, Done):
            job = self.jobs.get(m.task)
            if m.state == "RELEASED":
                if job and job.state != "PICKED":
                    job.state, job.robot = "WAITING", ""
                    job.attempts = max(job.attempts, m.attempts)
                if self.mine and self.mine.id == m.task and m.robot != self.robot:
                    self.mine, self.state, self.idle_since = None, "IDLE", now
                return
            if job and job.state not in ("DELIVERED", "FAILED"):
                job.state, job.robot = m.state, m.robot
                job.attempts = max(job.attempts, m.attempts)
            if (
                self.mine
                and self.mine.id == m.task
                and m.robot != self.robot
                and self.mine.state != "PICKED"
            ):
                self.mine, self.state, self.idle_since = None, "IDLE", now

    def _sync_claims_from_book(self, now):
        for tid, owner in self.auction.claims.items():
            job = self.jobs.get(tid)
            if not job:
                continue
            if job.state == "WAITING":
                job.state, job.robot, job.assigned = "ASSIGNED", owner, now
            elif job.state == "ASSIGNED":
                job.robot = owner
            if tid in self.auction.picked_tasks and job.state == "ASSIGNED":
                job.state = "PICKED"
        # Intent.job=None release / tick reopen: clear stale ASSIGNED (not self.mine / PICKED).
        for tid, job in self.jobs.items():
            if (
                job.state == "ASSIGNED"
                and tid not in self.auction.claims
                and tid not in self.auction.done
            ):
                if not self.mine or self.mine.id != tid:
                    job.state, job.robot = "WAITING", ""

    def _abort_if_lost_claim(self, now):
        if not self.mine or self.mine.state == "PICKED":
            return
        owner = self.auction.claims.get(self.mine.id)
        if owner and owner != self.robot:
            self.mine.state, self.mine.robot = "WAITING", ""
            self.mine, self.state, self.idle_since = None, "IDLE", now

    def pose(self):
        """Return the latest navigator pose, or None until localization is available."""
        return (self.status or {}).get("pose")

    def send_goto(self, station):
        """Start a station leg, recording the old goal sequence to reject stale results."""
        goal = (self.status or {}).get("goal") or {}
        self.sent_seq, self.target = goal.get("seq", 0), station
        req = {
            "goal": station,
            "algorithm": self.get("algorithm"),
            "priority": self.mine.priority if self.mine else "routine",
        }
        self.goto_pub.publish(String(data=json.dumps(req)))

    def leg_result(self):
        """Accept only a newer result for the current station leg."""
        status, goal = self.status or {}, (self.status or {}).get("goal") or {}
        if goal.get("seq", 0) <= self.sent_seq or goal.get("name") != self.target:
            return None
        if status.get("state") in ("ARRIVED", "FAILED"):
            self.leg_m = goal.get("driven_m") or goal.get("path_m") or 0.0
            return status["state"]
        return None

    def cost_to_pickup(self, job):
        """Bid the reachable A* distance to pickup, or infinity when no route exists."""
        pose = self.pose()
        if pose is None:
            return math.inf
        s = self.stations[job.pickup]
        allow = self.grid.restricted_access(pose[:2], (s["x"], s["y"]))
        result = plan(self.grid, pose[:2], (s["x"], s["y"]), "astar", allow_restricted=allow)
        return result.length_m if result.success else math.inf

    def fleet_snapshot(self):
        """Collect pickup occupancy; ignore remote Intents whose claims were reopened."""
        out = {}
        for name in self.names:
            if name == self.robot:
                j = self.mine
                out[name] = {"state": self.state, "pickup": j.pickup if j else None}
            else:
                intent = self.intents.get(name)
                pickup = None
                # Only a live claim owner blocks the pickup (stale Intent after reopen must not).
                if (
                    intent
                    and intent.job
                    and self.auction.claims.get(intent.job) == name
                    and intent.job in self.jobs
                ):
                    j = self.jobs[intent.job]
                    if j.state in ("ASSIGNED", "WAITING") or intent.fleet_state in (
                        "TO_PICKUP",
                        "LOADING",
                    ):
                        pickup = j.pickup
                out[name] = {"state": intent.fleet_state if intent else "IDLE", "pickup": pickup}
        return out

    def step(self):
        """Advance the owned job and auctions, returning home after an idle interval."""
        now = self.now()
        self._run_job(now)
        self._auction(now)
        if (
            self.state == "IDLE"
            and self.mine is None
            and self.pose() is not None
            and now - self.idle_since > self.get("return_after_s")
            and not self.at_home()
        ):
            self.state = "RETURNING"
            self.send_goto(self.home)
        elif self.state == "RETURNING" and self.leg_result() in ("ARRIVED", "FAILED"):
            self.state, self.idle_since = "IDLE", now

    def _finish(self, job, state, now):
        job.state = state
        if state == "DELIVERED":
            job.delivered = now
        self.save(job)
        self.emit(Done(self.robot, job.id, state, attempts=job.attempts))
        self.mine, self.state, self.idle_since = None, "IDLE", now

    def _run_job(self, now):
        job = self.mine
        if job is None:
            return
        if self.state == "TO_PICKUP":
            result = self.leg_result()
            if result == "ARRIVED":
                job.distance_m += self.leg_m
                self.state, self.until = "LOADING", now + self.get("dwell_s")
            elif result == "FAILED":
                self._fail_leg(now)
        elif self.state == "LOADING" and now >= self.until:
            job.state, job.picked = "PICKED", now
            self.auction.picked_tasks.add(job.id)
            self.state = "TO_DROPOFF"
            self.send_goto(job.dropoff)
        elif self.state == "TO_DROPOFF":
            result = self.leg_result()
            if result == "ARRIVED":
                job.distance_m += self.leg_m
                self.state, self.until = "UNLOADING", now + self.get("dwell_s")
            elif result == "FAILED":
                self._fail_leg(now)
        elif self.state == "UNLOADING" and now >= self.until:
            self._finish(job, "DELIVERED", now)

    def _fail_leg(self, now):
        job = self.mine
        job.attempts += 1
        if job.attempts >= 3:
            self._finish(job, "FAILED", now)
        elif job.state == "PICKED":
            self.send_goto(job.dropoff)
        else:
            job.state, job.robot = "WAITING", ""
            self.emit(Done(self.robot, job.id, "RELEASED", attempts=job.attempts))
            self.mine, self.state, self.idle_since = None, "IDLE", now

    def _auction(self, now):
        if self.pose() is None:
            return
        busy = self.auction.busy_pickups(self.fleet_snapshot(), self.jobs)
        winners, reauct = self.auction.tick(now)
        # Silent ASSIGNED owner (not PICKED / not self.mine): re-queue. PICKED stays with owner.
        for tid in reauct:
            job = self.jobs.get(tid)
            if job and job.state == "ASSIGNED" and (not self.mine or self.mine.id != tid):
                job.state, job.robot = "WAITING", ""
        if self.state in ("IDLE", "RETURNING") and self.mine is None:
            seen = set()
            for job in waiting_in_order(list(self.jobs.values())):
                tid = job.id
                if (
                    tid in self.auction.claims
                    or tid in self.auction.done
                    or tid not in self.auction.tasks
                ):
                    continue
                if job.priority != "emergency" and (job.pickup in busy or job.pickup in seen):
                    continue
                seen.add(job.pickup)
                if self.robot in self.auction.bids.get(tid, {}):
                    continue
                c = self.cost_to_pickup(job)
                if not math.isinf(c):
                    self.emit(Bid(self.robot, tid, c))
            winners, _ = self.auction.tick(now)
        for job in waiting_in_order(list(self.jobs.values())):
            tid = job.id
            if tid not in winners or tid in self.auction.claims or tid in self.auction.done:
                continue
            if winners[tid] != self.robot or self.mine or self.state not in ("IDLE", "RETURNING"):
                continue
            if job.priority != "emergency" and job.pickup in busy:
                continue
            cost = self.auction.bids.get(tid, {}).get(self.robot, 0.0)
            self.emit(Claim(self.robot, tid, cost=cost))
            job.state, job.robot, job.assigned = "ASSIGNED", self.robot, now
            self.mine, self.state = job, "TO_PICKUP"
            self.send_goto(job.pickup)
            self.get_logger().info(f"{tid} claimed by {self.robot}")
            break

    def at_home(self):
        """Check the home tolerance before issuing another return leg."""
        pose, home = self.pose(), self.stations[self.home]
        return pose is not None and math.hypot(pose[0] - home["x"], pose[1] - home["y"]) < 0.3

    def broadcast_intent(self):
        """Share navigation and cargo progress for traffic and lost-Claim recovery."""
        st, pose, now = self.status or {}, self.pose(), self.now()
        nav = st.get("state") or "IDLE"
        self.blocked_since = update_blocked_since(nav, self.blocked_since, now)
        active = nav in MOVING
        route = remaining_route(self.path, pose) if active and pose else []
        job = self.mine
        msg = Intent(
            robot=self.robot,
            nav_state=nav,
            route=[list(p) for p in route],
            fleet_state=self.state,
            pose=list(pose) if pose else None,
            job_priority=job.priority if job else None,
            blocked_s=blocked_s_from(self.blocked_since, now),
            stopped=bool(st.get("stopped")),
            recovery=st.get("recovery") if nav == "RECOVERING" else None,
            traffic_hold=st.get("traffic_hold"),
            target=self.target,
            job=job.id if job else None,
            picked=bool(job and job.state == "PICKED"),
            t=now,
        )
        self.intents[self.robot] = msg
        self.swarm_pub.publish(String(data=encode(msg)))
        self.auction.ingest(msg, now)

    def traffic_tick(self):
        """Evaluate shared traffic rules locally and refresh this robot's command lease."""
        now = self.now()
        silence = self.get("peer_silence_s")
        backup_fresh = 0.6 + 1.0 / max(self.get("intent_hz"), 1.0)
        views = {
            n: v
            for n in self.names
            if (v := intent_to_view(self.intents.get(n), now, silence, backup_fresh))
        }
        if self.robot not in views:
            return
        reset_stale_backup_owner(self.rules, self.intents, self.robot)
        cmd = self.rules.update(views, now).get(
            self.robot, {"cmd": "go", "because": None, "rule": None, "spot": None}
        )
        msg = {k: cmd[k] for k in ("cmd", "because", "rule")}
        if cmd.get("spot") is not None:
            msg["spot"] = [round(cmd["spot"][0], 2), round(cmd["spot"][1], 2)]
        for k in ("backup_granted", "backup_id", "backup_hold"):
            if k in cmd:
                msg[k] = cmd[k]
        changed = msg != self.traffic_sent
        if should_republish_traffic(msg, self.traffic_sent, self.traffic_last, now):
            self.traffic_pub.publish(String(data=json.dumps(msg)))
            self.traffic_sent, self.traffic_last = msg, now
            if changed and msg["cmd"] in ("wait", "aside"):
                self.emit(
                    Yield(
                        self.robot,
                        msg.get("because") or "",
                        msg.get("rule") or "",
                        msg.get("spot"),
                    )
                )

    def save(self, job):
        """Append this robot's completed job using the central results CSV schema."""
        if job.robot != self.robot:
            return
        path = self.get("results_csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new = not os.path.exists(path)
        span = lambda a, b: round(b - a, 1) if None not in (a, b) else None  # noqa: E731
        rnd = lambda t: round(t, 1) if t is not None else None  # noqa: E731
        row = {
            "id": job.id,
            "priority": job.priority,
            "pickup": job.pickup,
            "dropoff": job.dropoff,
            "robot": job.robot,
            "state": job.state,
            "allocation": "auction",
            "created": rnd(job.created),
            "assigned": rnd(job.assigned),
            "picked": rnd(job.picked),
            "delivered": rnd(job.delivered),
            "wait_s": span(job.created, job.assigned),
            "to_pickup_s": span(job.assigned, job.picked),
            "to_dropoff_s": span(job.picked, job.delivered),
            "total_s": span(job.created, job.delivered),
            "distance_m": round(job.distance_m, 2),
            "attempts": job.attempts,
            "interrupted": job.interrupted,
        }
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)

    def publish_state(self):
        """Publish the shared fleet/dashboard view only when this peer is elected."""
        now = self.now()
        if (
            state_publisher_name(self.names, self.intents, now, self.get("peer_silence_s"))
            != self.robot
        ):
            return
        robots = {}
        for name in self.names:
            if name == self.robot:
                j = self.mine
                robots[name] = {
                    "state": self.state,
                    "job": j.id if j else None,
                    "priority": j.priority if j else None,
                    "suspended": None,
                    "target": self.target,
                    "pose": self.pose(),
                    "nav": (self.status or {}).get("state"),
                }
                continue
            intent = self.intents.get(name)
            claimed = (
                intent.job
                if intent and intent.job
                else next((t for t, r in self.auction.claims.items() if r == name), None)
            )
            robots[name] = {
                "state": intent.fleet_state if intent else "IDLE",
                "job": claimed,
                "priority": intent.job_priority if intent else None,
                "suspended": None,
                "target": intent.target if intent else None,
                "pose": intent.pose if intent else None,
                "nav": intent.nav_state if intent else None,
            }
        waiting = [
            j
            for j in waiting_in_order(list(self.jobs.values()))
            if j.id not in self.auction.claims and j.id not in self.auction.done
        ]
        cargo = [j for j in self.jobs.values() if j.state in ("ASSIGNED", "PICKED")]
        cargo += [j for j in self.jobs.values() if j.state in ("DELIVERED", "FAILED")][-16:]
        self.state_pub.publish(
            String(
                data=json.dumps(
                    {
                        "robots": robots,
                        "map_yaml": self.map_yaml,
                        "map_paused": False,
                        "queue": [
                            {
                                "id": j.id,
                                "priority": j.priority,
                                "pickup": j.pickup,
                                "dropoff": j.dropoff,
                                "waiting_s": round(now - j.created, 1),
                            }
                            for j in waiting
                        ],
                        "delivered": sum(j.state == "DELIVERED" for j in self.jobs.values()),
                        "failed": sum(j.state == "FAILED" for j in self.jobs.values()),
                        "cargo_jobs": [
                            {
                                "id": j.id,
                                "robot": j.robot,
                                "pickup": j.pickup,
                                "dropoff": j.dropoff,
                                "created": j.created,
                                "state": j.state,
                            }
                            for j in cargo
                        ],
                    }
                )
            )
        )


def main(args=None):
    """Run one ROS peer node and clean up on shutdown."""
    rclpy.init(args=args)
    node = Peer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
