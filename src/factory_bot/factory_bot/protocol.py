# AI-assisted (Assignment 2): peer swarm message types, encode/decode, and auction rules.
"""Peer coordination protocol (ROS-free): messages, auction book, traffic helpers."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from factory_bot.traffic import MOVING, RobotView


def task_id_for(pickup, dropoff, priority, uid="", explicit=None):
    """Give every peer the same ID; a request UID distinguishes identical deliveries."""
    if explicit not in (None, ""):
        return str(explicit)
    return "T-" + hashlib.sha1(f"{pickup}|{dropoff}|{priority}|{uid}".encode()).hexdigest()[:10]


@dataclass
class Task:
    """Announce a delivery and its creation time for priority/FIFO ordering."""

    id: str
    pickup: str
    dropoff: str
    priority: str
    created: float
    type: str = "task"


@dataclass
class Bid:
    """Offer pickup cost so every peer can compute the same winner."""

    robot: str
    task: str
    cost: float
    type: str = "bid"


@dataclass
class Claim:
    """Announce ownership with its bid cost to settle simultaneous claims."""

    robot: str
    task: str
    cost: float = 0.0
    type: str = "claim"


@dataclass
class Intent:
    """Broadcast navigation and job progress for local traffic rules and claim repair."""

    robot: str
    nav_state: str
    route: list
    fleet_state: str
    pose: Optional[list] = None
    job_priority: Optional[str] = None
    blocked_s: float = 0.0
    stopped: bool = False
    recovery: Optional[dict] = None
    traffic_hold: Optional[str] = None
    target: Optional[str] = None
    job: Optional[str] = None
    picked: bool = False
    t: float = 0.0
    type: str = "intent"


@dataclass
class Yield:
    """Announce a traffic hold for observers; peers act on local TrafficRules instead."""

    robot: str
    other: str
    rule: str
    spot: Optional[list] = None
    type: str = "yield"


@dataclass
class Done:
    """Report completion or release, sharing attempts across pickup retries."""

    robot: str
    task: str
    state: str
    attempts: int = 0
    type: str = "done"


_CLASSES = {
    "task": Task,
    "bid": Bid,
    "claim": Claim,
    "intent": Intent,
    "yield": Yield,
    "done": Done,
}
_REQUIRED = {
    "task": {"id": str, "pickup": str, "dropoff": str, "priority": str, "created": (int, float)},
    "bid": {"robot": str, "task": str, "cost": (int, float)},
    "claim": {"robot": str, "task": str},
    "intent": {
        "robot": str,
        "nav_state": str,
        "route": list,
        "fleet_state": str,
        "t": (int, float),
    },
    "yield": {"robot": str, "other": str, "rule": str},
    "done": {"robot": str, "task": str, "state": str},
}


def encode(msg) -> str:
    """Serialize a known protocol dataclass to the shared JSON wire format."""
    if not hasattr(msg, "type") or msg.type not in _CLASSES:
        raise ValueError(f"unknown message type {getattr(msg, 'type', None)!r}")
    return json.dumps(asdict(msg), separators=(",", ":"))


def decode(raw: str):
    """Validate required fields and reconstruct a message, ignoring unknown fields."""
    try:
        data = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as e:
        raise ValueError(f"invalid JSON: {e}") from e
    if not isinstance(data, dict) or data.get("type") not in _CLASSES:
        raise ValueError(
            f"unknown message type {data.get('type') if isinstance(data, dict) else None!r}"
        )
    kind = data["type"]
    for key, types in _REQUIRED[kind].items():
        if key not in data:
            raise ValueError(f"{kind} missing field {key!r}")
        if not isinstance(data[key], types):
            raise ValueError(f"{kind}.{key} has wrong type")
    allowed = {f.name for f in _CLASSES[kind].__dataclass_fields__.values()}  # type: ignore[attr-defined]
    return _CLASSES[kind](**{k: v for k, v in data.items() if k in allowed})


def auction_winner(bids: Dict[str, float]) -> Optional[str]:
    """Choose the lowest pickup cost, breaking ties by robot name."""
    if not bids:
        return None
    best = min(bids.values())
    return min(r for r, c in bids.items() if c == best)


def _claim_score(bids, robot, claim_cost=None):
    c = float(claim_cost) if claim_cost is not None else float(bids.get(robot, math.inf))
    return (c, robot)


@dataclass
class AuctionState:
    """Track bids and ownership; retain picked cargo even if its owner goes silent."""

    bid_window_s: float = 1.0
    claim_timeout_s: float = 3.0
    silence_s: float = 4.0
    tasks: Dict[str, Task] = field(default_factory=dict)
    bids: Dict[str, Dict[str, float]] = field(default_factory=dict)
    claims: Dict[str, str] = field(default_factory=dict)
    opened_at: Dict[str, float] = field(default_factory=dict)
    claimed_at: Dict[str, float] = field(default_factory=dict)
    done: Dict[str, Done] = field(default_factory=dict)
    last_intent: Dict[str, float] = field(default_factory=dict)
    picked_tasks: Set[str] = field(default_factory=set)
    # Claim time bounds races; confirmation time detects a lost release independently.
    confirmed_at: Dict[str, float] = field(default_factory=dict)

    def _reopen(self, tid, now):
        self.claims.pop(tid, None)
        self.claimed_at.pop(tid, None)
        self.picked_tasks.discard(tid)
        self.confirmed_at.pop(tid, None)
        self.bids[tid] = {}
        self.opened_at[tid] = now

    def _drop_robot_bids(self, robot, keep_task=None):
        for tid, book in self.bids.items():
            if tid != keep_task:
                book.pop(robot, None)

    def _accept_claim(self, robot, tid, now, cost=None):
        self.claims[tid] = robot
        self.claimed_at[tid] = now
        self.confirmed_at[tid] = now
        self._drop_robot_bids(robot, keep_task=tid)
        if cost is not None:
            self.bids.setdefault(tid, {})[robot] = float(cost)

    def ingest(self, msg, now: float) -> None:
        """Apply one message locally; Yield is advisory and changes no auction state."""
        if isinstance(msg, Task):
            if msg.id in self.done:
                return
            if msg.id not in self.tasks:
                self.tasks[msg.id] = msg
                self.bids[msg.id] = {}
                self.opened_at[msg.id] = now
            elif msg.created < self.tasks[msg.id].created:
                self.tasks[msg.id].created = msg.created
        elif isinstance(msg, Bid):
            if (
                msg.task in self.tasks
                and msg.task not in self.done
                and msg.task not in self.claims
            ):
                book = self.bids.setdefault(msg.task, {})
                # A task that waited without bids must still allow a full bid window.
                if not book and now - self.opened_at.get(msg.task, now) >= self.bid_window_s:
                    self.opened_at[msg.task] = now
                book[msg.robot] = float(msg.cost)
        elif isinstance(msg, Claim):
            self._ingest_claim(msg.robot, msg.task, now, msg.cost, picked=False)
        elif isinstance(msg, Intent):
            self.last_intent[msg.robot] = msg.t if msg.t else now
            if msg.job and msg.job in self.tasks and msg.job not in self.done:
                # Job progress repairs a missed Claim; pickup prevents reassignment.
                self._ingest_claim(msg.robot, msg.job, now, None, picked=bool(msg.picked))
                self.confirmed_at[msg.job] = now
            for tid, owner in list(self.claims.items()):
                if owner != msg.robot or tid in self.picked_tasks or msg.job == tid:
                    continue
                # A live owner reporting a different/no job repairs a missed RELEASED.
                if (
                    now - self.confirmed_at.get(tid, self.claimed_at.get(tid, now))
                    >= self.silence_s
                ):
                    self._reopen(tid, now)
        elif isinstance(msg, Done):
            if msg.state == "RELEASED":
                if self.claims.get(msg.task) == msg.robot:
                    self._reopen(msg.task, now)
            else:
                self.done[msg.task] = msg
                self.claims.pop(msg.task, None)
                self.bids.pop(msg.task, None)
                self.picked_tasks.discard(msg.task)
                self.confirmed_at.pop(msg.task, None)

    def _ingest_claim(self, robot, tid, now, cost, picked):
        """Accept ownership, resolving only unpicked claims inside the race window."""
        if tid not in self.tasks or tid in self.done:
            return
        owner = self.claims.get(tid)
        if owner is None:
            # The task is unclaimed, including recovery from a missed Claim.
            self._accept_claim(robot, tid, now, cost)
        elif owner != robot:
            if tid in self.picked_tasks:
                return  # Cargo already loaded on the recorded owner cannot be stolen.
            if not picked:
                if now - self.claimed_at.get(tid, now) > self.claim_timeout_s:
                    return  # Outside a race, retain the established owner.
                book = self.bids.get(tid, {})
                if not (_claim_score(book, robot, cost) < _claim_score(book, owner)):
                    return  # During a race, lower (cost, robot name) wins.
            # Picked progress beats an unpicked owner, regardless of cost or deadline.
            self._accept_claim(robot, tid, now, cost)
        if picked:
            self.picked_tasks.add(tid)

    def tick(self, now: float) -> Tuple[Dict[str, str], List[str]]:
        """Return eligible winners and reopened tasks after expiring stale ownership/bids."""
        winners, reauct = {}, []
        for tid in list(self.tasks):
            if tid in self.done:
                continue
            if tid in self.claims:
                owner = self.claims[tid]
                if tid in self.picked_tasks:  # Loaded cargo stays with a silent owner.
                    continue
                heard = self.last_intent.get(owner, self.claimed_at.get(tid, now))
                silent = now - heard >= self.silence_s
                no_intent_deadline = (
                    now - self.claimed_at.get(tid, now) >= self.claim_timeout_s
                    and owner not in self.last_intent
                )
                if silent or no_intent_deadline:
                    self._reopen(tid, now)
                    reauct.append(tid)
                continue
            opened = self.opened_at.get(tid, now)
            if now - opened < self.bid_window_s:
                continue
            book = self.bids.setdefault(tid, {})
            previous_winner = auction_winner(book)
            for robot in list(book):
                if robot in self.last_intent and now - self.last_intent[robot] >= self.silence_s:
                    book.pop(robot)
            winner = auction_winner(book)
            # New winner after silent-bid drop gets a full claim_timeout_s.
            if winner is not None and winner != previous_winner:
                self.opened_at[tid] = now - self.bid_window_s
                opened = self.opened_at[tid]
            # Even a live winner must claim by its deadline or yield to the next bidder.
            if winner is not None and now - opened >= self.bid_window_s + self.claim_timeout_s:
                book.pop(winner, None)
                self.opened_at[tid] = now - self.bid_window_s
                winner = auction_winner(book)
            if winner is not None:
                winners[tid] = winner
            elif now - opened >= self.claim_timeout_s:
                # No usable bids: reopen so idle peers can bid again.
                self._reopen(tid, now)
                reauct.append(tid)
        return winners, reauct

    def busy_pickups(self, fleet_by_robot: Dict[str, dict], jobs=None) -> set:
        """Reserve pickups from claims immediately, before the next Intent arrives."""
        busy = {
            rec["pickup"]
            for rec in fleet_by_robot.values()
            if rec.get("state") in ("TO_PICKUP", "LOADING") and rec.get("pickup")
        }
        for tid in self.claims:
            task = self.tasks.get(tid)
            if not task:
                continue
            job = (jobs or {}).get(tid)
            if job is not None and job.state in ("PICKED", "DELIVERED", "FAILED"):
                continue
            busy.add(task.pickup)
        return busy


def update_blocked_since(nav, blocked_since, now):
    """Keep the start of a continuous BLOCKED period across status updates."""
    if nav == "BLOCKED":
        return blocked_since if blocked_since is not None else now
    return None


def blocked_s_from(blocked_since, now):
    """Measure time spent blocked; a timestamp of zero is valid sim time."""
    return (now - blocked_since) if blocked_since is not None else 0.0


def should_republish_traffic(msg, sent, last_at, now):
    """Refresh holds before navigator expiry, with shorter backup leases."""
    repeat = 0.25 if any(k in msg for k in ("backup_id", "backup_hold")) else 1.0
    return msg != sent or now - last_at >= repeat


def reset_stale_backup_owner(rules, intents, self_robot):
    """Re-elect waiting backup requests locally; preserve grants and active backing."""
    o = rules.backup_owner
    if not o:
        return
    name = o[0]
    oi = intents.get(name)
    keep = (oi and oi.recovery and oi.recovery.get("phase") == "backing") or (
        name == self_robot and rules.cmd.get(name, {}).get("backup_granted")
    )
    if not keep:
        rules.backup_owner = None


def intent_to_view(intent, now, silence_s, backup_fresh_s):
    """Map live Intents to traffic views; use a tighter freshness limit for backups."""
    if not intent or not intent.pose or len(intent.pose) != 3:
        return None
    age = now - (intent.t or 0.0)
    live, backup_fresh = age <= silence_s, age <= backup_fresh_s
    active = live and intent.nav_state in MOVING
    if live:
        fleet, prio, stopped = (
            intent.fleet_state or "IDLE",
            intent.job_priority,
            bool(intent.stopped),
        )
        route = [tuple(p) for p in intent.route] if active else []
        blocked, recovery = intent.blocked_s, intent.recovery
    else:
        fleet, prio, stopped, route, blocked, recovery = "IDLE", None, False, [], 0.0, None
        active = False
    return RobotView(
        intent.robot,
        tuple(intent.pose),
        active,
        route,
        fleet,
        prio,
        blocked,
        recovery,
        backup_fresh,
        stopped,
        intent.traffic_hold,
    )


def state_publisher_name(names, intents, now, silence_s):
    """Choose one fleet-state publisher by the lowest fresh peer name."""
    live = [n for n in names if n in intents and now - (intents[n].t or 0.0) <= silence_s]
    return min(live) if live else min(names)
