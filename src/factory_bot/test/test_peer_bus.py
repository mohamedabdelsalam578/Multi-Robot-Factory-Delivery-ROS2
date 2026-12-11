# AI-assisted (Assignment 2): drive real Peer nodes on a stubbed rclpy / fake /swarm bus.
"""ROS-free peer integration via stubbed rclpy + delayed/lossy fake /swarm bus."""

import heapq
import json
import math
import os
import sys
import types

PKG = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PKG)


def _stub_ros():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class _Node:
        def __init__(self, *a, **k):
            pass

    class _String:
        def __init__(self, data=""):
            self.data = data

    class _Any:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, n):
            return _Any()

    if "rclpy" not in sys.modules:
        mod("rclpy", init=lambda **k: None, ok=lambda: True, spin=None, try_shutdown=lambda: None)
        mod("rclpy.node", Node=_Node)
        mod("rclpy.clock", Clock=_Any, ClockType=_Any())
        mod("rclpy.qos", DurabilityPolicy=_Any(), QoSProfile=_Any, ReliabilityPolicy=_Any())
        mod("std_msgs")
        mod("std_msgs.msg", String=_String)
        mod("nav_msgs")
        mod("nav_msgs.msg", Path=_Any)
        mod("std_srvs")
        mod("std_srvs.srv", SetBool=_Any)
        mod("nav2_msgs")
        mod("nav2_msgs.srv", LoadMap=_Any)
        mod("ament_index_python")
        mod("ament_index_python.packages", get_package_share_directory=lambda p: PKG)


_stub_ros()
import yaml  # noqa: E402
from factory_bot import peer as P  # noqa: E402
from factory_bot.protocol import (  # noqa: E402
    AuctionState,
    Claim,
    Done,
    Intent,
    decode,
)

STATIONS = yaml.safe_load(open(os.path.join(PKG, "config", "stations.yaml")))["stations"]


def _msg(data):
    return types.SimpleNamespace(data=data)


class Bus:
    def __init__(self, results_csv, names=("robot1", "robot2", "robot3"), silence_s=2.0):
        self.t, self.q, self.seq = 0.0, [], 0
        self.peers, self.claims, self.dones, self.traffic = {}, [], [], []
        self.states = []
        self.params = dict(
            algorithm="astar",
            dwell_s=0.4,
            return_after_s=100.0,
            results_csv=str(results_csv),
            intent_hz=4.0,
            peer_silence_s=silence_s,
        )
        self.drop = self.fail_leg = None
        for n in names:
            self._add(n, names, silence_s)

    def _add(self, n, names, silence_s):
        p = P.Peer.__new__(P.Peer)
        bus = self
        p.get = lambda k, b=bus: b.params[k]
        p.robot, p.names = n, list(names)
        p.stations, p.map_yaml = STATIONS, "x"
        named = "HOME_" + n.replace("robot", "")
        p.home = named if named in STATIONS else "HOME_1"
        p.auction = AuctionState(silence_s=silence_s, bid_window_s=1.0, claim_timeout_s=2.0)
        p.jobs, p.mine = {}, None
        p.state, p.target, p.sent_seq = "IDLE", None, 0
        p.until, p.idle_since, p.leg_m = 0.0, 0.0, 0.0
        p.path, p.intents = [], {}
        p.rules = types.SimpleNamespace(
            backup_owner=None,
            cmd={},
            update=lambda views, now: {
                p.robot: {"cmd": "wait", "because": "robot1", "rule": "give way", "spot": None}
            },
        )
        p.traffic_sent, p.traffic_last, p.blocked_since = {}, -math.inf, None
        h = STATIONS[p.home]
        p.status = {
            "state": "IDLE",
            "pose": [h["x"], h["y"], 0.0],
            "goal": {"seq": 0, "name": None},
        }
        p.now = lambda: bus.t
        p.get_logger = lambda: types.SimpleNamespace(
            info=lambda *a, **k: None, warn=lambda *a, **k: None, error=lambda *a, **k: None
        )
        p.swarm_pub = types.SimpleNamespace(publish=lambda m, src=n: bus._bcast(src, m.data))
        p.state_pub = types.SimpleNamespace(
            publish=lambda m, src=n: bus.states.append((bus.t, src, json.loads(m.data)))
        )
        p.goto_pub = types.SimpleNamespace(publish=lambda m, src=n: bus._goto(src, m.data))
        p.traffic_pub = types.SimpleNamespace(
            publish=lambda m, src=n: bus.traffic.append((bus.t, src, json.loads(m.data)))
        )
        p.cost_to_pickup = lambda job, p=p: bus._cost(p, job)
        p.online, p.dead, p._nav_seq = True, False, 0
        self.peers[n] = p
        self._every(p, 0.05, 0.5, lambda: p.step())
        self._every(p, 0.1, 0.25, lambda: p.broadcast_intent())
        self._every(p, 0.15, 0.25, lambda: p.traffic_tick())

    def _at(self, t, fn):
        self.seq += 1
        heapq.heappush(self.q, (t, self.seq, fn))

    def _every(self, p, t0, period, fn):
        def tick():
            if p.online and not p.dead:
                fn()
            self._at(self.t + period, tick)

        self._at(t0, tick)

    def _bcast(self, src, data):
        m = decode(data)
        if isinstance(m, Claim):
            self.claims.append((self.t, src, m))
        if isinstance(m, Done):
            self.dones.append((self.t, src, m))
        for n, p in self.peers.items():
            if self.drop and self.drop(src, n, m):
                continue
            self._at(
                self.t + 0.002,
                lambda p=p, data=data: p.online and not p.dead and p.on_swarm(_msg(data)),
            )

    def _cost(self, p, job):
        pose, s = p.pose(), STATIONS[job.pickup]
        return round(math.hypot(pose[0] - s["x"], pose[1] - s["y"]), 3)

    def _goto(self, src, data):
        req, p = json.loads(data), self.peers[src]
        p._nav_seq += 1
        seq = p._nav_seq
        st = STATIONS[req["goal"]]
        d = math.hypot(p.status["pose"][0] - st["x"], p.status["pose"][1] - st["y"])
        p.status = {
            "state": "DRIVING",
            "pose": list(p.status["pose"]),
            "goal": {"seq": seq, "name": req["goal"], "path_m": d},
        }
        fail = self.fail_leg and self.fail_leg(src, req["goal"])

        def arrive():
            if p.status["goal"]["seq"] != seq:
                return
            if fail:
                p.status = {
                    "state": "FAILED",
                    "pose": list(p.status["pose"]),
                    "goal": {"seq": seq, "name": req["goal"], "path_m": d},
                }
            else:
                p.status = {
                    "state": "ARRIVED",
                    "pose": [st["x"], st["y"], 0.0],
                    "goal": {"seq": seq, "name": req["goal"], "path_m": d, "driven_m": d},
                }

        self._at(self.t + (0.25 if fail else max(0.35, d / 2.5)), arrive)

    def request(self, req):
        for p in self.peers.values():
            self._at(self.t + 0.001, lambda p=p: p.on_request(_msg(json.dumps(req))))

    def kill(self, name):
        self.peers[name].dead = True
        self.peers[name].online = False

    def run(self, until):
        while self.q and self.q[0][0] <= until:
            t, _, fn = heapq.heappop(self.q)
            self.t = t
            fn()
        self.t = until


def test_numeric_id_one_task_one_claim(tmp_path):
    bus = Bus(tmp_path / "jobs.csv")
    bus.request({"pickup": "STORES", "dropoff": "ASSEMBLY_A", "priority": "routine", "id": 7})
    bus.run(8.0)
    assert {tid for p in bus.peers.values() for tid in p.jobs} == {"7"}
    owners = {p.auction.claims.get("7") for p in bus.peers.values() if "7" in p.auction.claims}
    assert len(owners) == 1 and owners.pop() in bus.peers


def test_silent_claim_owner_task_rerun_by_another(tmp_path):
    bus = Bus(tmp_path / "jobs.csv")
    bus.request(
        {"pickup": "TOOL_CRIB", "dropoff": "ASSEMBLY_B", "priority": "routine", "uid": "a1"}
    )
    bus.run(1.2)  # claim placed, still TO_PICKUP (not PICKED)
    assert bus.claims, "expected an initial claim"
    claimant = bus.claims[0][2].robot
    bus.kill(claimant)
    bus.run(25.0)
    survivors = [n for n in bus.peers if n != claimant]
    assert any(c.robot in survivors for _, _, c in bus.claims[1:]) or any(
        d.state == "DELIVERED" and d.robot in survivors for _, _, d in bus.dones
    )


def test_silent_bidder_does_not_block(tmp_path):
    bus = Bus(tmp_path / "jobs.csv")
    bus.request(
        {"pickup": "TOOL_CRIB", "dropoff": "ASSEMBLY_B", "priority": "routine", "uid": "b1"}
    )
    bus.run(0.7)  # bids in; still inside bid window
    bus.kill("robot1")
    bus.run(14.0)
    assert any(c.robot != "robot1" for _, _, c in bus.claims) or any(
        d.state == "DELIVERED" and d.robot != "robot1" for _, _, d in bus.dones
    )


def test_lost_claim_not_run_twice(tmp_path):
    """A Claim lost to one peer is repaired by Intent.job; only one robot delivers."""
    bus = Bus(tmp_path / "jobs.csv")
    lost = []

    def drop(src, dst, msg):
        if isinstance(msg, Claim) and src == "robot1" and dst == "robot3":
            lost.append(msg)
            return True
        return False

    bus.drop = drop
    bus.request({"pickup": "STORES", "dropoff": "ASSEMBLY_A", "priority": "urgent", "uid": "c1"})
    bus.run(1.4)  # Claim lost to robot3; a later Intent must repair it.
    assert len(lost) == 1
    tid = lost[0].task  # hashed id (not the request uid string)
    assert tid != "c1"
    assert bus.peers["robot3"].auction.claims.get(tid) == "robot1"
    assert bus.peers["robot3"].jobs[tid].state == "ASSIGNED"
    bus.run(45.0)
    delivered = [d for _, _, d in bus.dones if d.state == "DELIVERED" and d.task == tid]
    assert len(delivered) == 1 and delivered[0].robot == "robot1"
    assert all(p.jobs[tid].state == "DELIVERED" for p in bus.peers.values())
    assert {c.robot for _, _, c in bus.claims if c.task == tid} == {"robot1"}


def test_lost_release_repaired_by_intent_without_job(tmp_path):
    bus = Bus(tmp_path / "jobs.csv")
    blocked = set()
    base = bus._cost
    bus._cost = lambda p, job: (
        math.inf if (p.robot in blocked or p.robot == "robot3") and job.pickup == "STORES" else base(p, job)
    )
    for p in bus.peers.values():
        p.cost_to_pickup = lambda job, p=p: bus._cost(p, job)
    bus.fail_leg = lambda src, goal: src == "robot1" and goal == "STORES"
    lost = {"n": 0}

    def drop(src, dst, m):
        if isinstance(m, Done) and m.state == "RELEASED":
            blocked.add(m.robot)
            if dst == "robot2" and lost["n"] < 1:
                lost["n"] += 1
                return True
        return False

    bus.drop = drop
    bus.request({"pickup": "STORES", "dropoff": "QC_LAB", "priority": "routine", "uid": "d1"})
    bus.run(35.0)
    assert lost["n"] == 1
    assert any(c.robot == "robot2" for _, _, c in bus.claims)
    assert [d.robot for _, _, d in bus.dones if d.state == "DELIVERED"] == ["robot2"]


def test_blocked_s_grows_in_broadcast_intent(tmp_path):
    bus = Bus(tmp_path / "jobs.csv")
    p = bus.peers["robot1"]
    p.status = {"state": "BLOCKED", "pose": [1.0, 1.0, 0.0], "goal": {"seq": 0}}
    for _ in range(12):
        bus.run(bus.t + 0.25)
        p.broadcast_intent()
    assert p.intents["robot1"].blocked_s >= 2.0


def test_traffic_republish_wait_and_backup_via_peer(tmp_path):
    """Drive Peer.traffic_tick: wait ≤1.0 s, backup keys ≤0.25 s (not a helper-only loop)."""
    bus = Bus(tmp_path / "jobs.csv")
    p = bus.peers["robot2"]
    p.status = {"state": "DRIVING", "pose": [2.0, 2.0, 0.0], "goal": {"seq": 1, "name": "STORES"}}
    # Fresh intents for every name so traffic_tick builds a full view set.
    for name, peer in bus.peers.items():
        pose = list(peer.status["pose"])
        peer.intents[name] = Intent(
            name, "DRIVING", [pose[:2]], "TO_PICKUP", pose=pose + [0.0], t=0.0
        )
    p.traffic_sent, p.traffic_last = {}, -math.inf
    bus.traffic.clear()
    wait_times = []
    for i in range(25):
        bus.t = i * 0.25
        for name, peer in bus.peers.items():
            peer.intents[name] = Intent(
                name,
                "DRIVING",
                [list(peer.status["pose"][:2])],
                "TO_PICKUP",
                pose=list(peer.status["pose"]),
                t=bus.t,
            )
        before = len(bus.traffic)
        p.traffic_tick()
        if len(bus.traffic) > before and bus.traffic[-1][2].get("cmd") == "wait":
            wait_times.append(bus.traffic[-1][0])
    assert len(wait_times) >= 5
    assert all(b - a <= 1.0 + 1e-9 for a, b in zip(wait_times, wait_times[1:]))

    backup = {
        "cmd": "go",
        "because": None,
        "rule": None,
        "backup_hold": "robot1:1",
        "spot": None,
    }
    p.rules.update = lambda views, now: {p.robot: backup}
    p.traffic_sent, p.traffic_last = {}, -math.inf
    bus.traffic.clear()
    bak_times = []
    for i in range(40):
        bus.t = 10.0 + i * 0.05
        for name, peer in bus.peers.items():
            peer.intents[name] = Intent(
                name,
                "DRIVING",
                [list(peer.status["pose"][:2])],
                "TO_PICKUP",
                pose=list(peer.status["pose"]),
                t=bus.t,
            )
        before = len(bus.traffic)
        p.traffic_tick()
        if len(bus.traffic) > before and "backup_hold" in bus.traffic[-1][2]:
            bak_times.append(bus.traffic[-1][0])
    assert len(bak_times) >= 5
    assert all(b - a <= 0.25 + 1e-9 for a, b in zip(bak_times, bak_times[1:]))
