# AI-assisted (Assignment 2): ROS-free protocol/auction and traffic-helper tests.
"""Auction book + traffic helpers. Peer wiring is covered in test_peer_bus.py."""

import math

import numpy as np
import pytest

from factory_bot.planning_grid import PlanningGrid
from factory_bot.protocol import (
    AuctionState,
    Bid,
    Claim,
    Done,
    Intent,
    Task,
    Yield,
    auction_winner,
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
from factory_bot.traffic import RobotView, TrafficRules

RES = 0.05


def hall():
    occ = np.zeros((80, 200), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    return PlanningGrid(occ, np.zeros_like(occ), RES, (0.0, 0.0))


def test_message_round_trips_and_rejects_bad():
    samples = [
        Task("T1", "STORES", "ASSEMBLY_A", "routine", 1.0),
        Bid("robot1", "T1", 3.5),
        Claim("robot2", "T1", cost=2.0),
        Intent(
            "robot1",
            "DRIVING",
            [[1.0, 2.0]],
            "TO_PICKUP",
            pose=[1.0, 2.0, 0.0],
            job="T1",
            picked=True,
            t=10.0,
        ),
        Yield("robot2", "robot1", "give way"),
        Done("robot1", "T1", "RELEASED", attempts=1),
    ]
    for msg in samples:
        assert decode(encode(msg)) == msg
    with pytest.raises(ValueError):
        decode('{"type":"nope"}')


def test_uids_and_numeric_id():
    assert task_id_for("A", "B", "routine", "u1") != task_id_for("A", "B", "routine", "u2")
    assert task_id_for("A", "B", "routine", "u", explicit=7) == "7"


def test_silent_claim_owner_reaucations_and_silent_bidder_timeout():
    book = AuctionState(bid_window_s=1.0, claim_timeout_s=2.0, silence_s=3.0)
    book.ingest(Task("Tx", "STORES", "QC_LAB", "urgent", 0.0), 0.0)
    book.ingest(Bid("robot2", "Tx", 1.0), 0.1)
    book.ingest(Claim("robot2", "Tx", cost=1.0), 1.2)
    _, reauct = book.tick(1.2 + 3.0)
    assert "Tx" in reauct and "Tx" not in book.claims

    book = AuctionState(bid_window_s=1.0, claim_timeout_s=2.0, silence_s=3.0)
    book.ingest(Task("Ty", "A", "B", "routine", 0.0), 0.0)
    book.ingest(Bid("robot1", "Ty", 1.0), 0.1)
    book.ingest(Bid("robot2", "Ty", 2.0), 0.1)
    book.last_intent["robot1"] = 0.1
    book.last_intent["robot2"] = 0.1
    book.tick(1.2)
    # robot1 Intents stop → bid dropped; robot2 gets a fresh claim window
    book.last_intent["robot2"] = 3.5
    winners, _ = book.tick(3.5)
    assert winners.get("Ty") == "robot2"
    # Live winner that never claims is dropped after claim_timeout_s
    book2 = AuctionState(bid_window_s=1.0, claim_timeout_s=2.0, silence_s=3.0)
    book2.ingest(Task("Tz", "A", "B", "routine", 0.0), 0.0)
    book2.ingest(Bid("robot1", "Tz", 1.0), 0.1)
    book2.ingest(Bid("robot2", "Tz", 2.0), 0.1)
    book2.last_intent["robot1"] = book2.last_intent["robot2"] = 5.0
    assert book2.tick(1.2)[0].get("Tz") == "robot1"
    assert book2.tick(1.0 + 2.0 + 0.05)[0].get("Tz") == "robot2"


def test_intent_job_repairs_claim_and_picked_blocks_steal():
    book = AuctionState(claim_timeout_s=3.0)
    book.ingest(Task("U", "STORES", "ASSEMBLY_B", "urgent", 0.0), 0.0)
    book.ingest(Claim("robot1", "U", cost=9.8), 1.0)
    # Missed Claim repaired by Intent.job
    book2 = AuctionState()
    book2.ingest(Task("U", "STORES", "ASSEMBLY_B", "urgent", 0.0), 0.0)
    book2.ingest(Intent("robot1", "DRIVING", [], "TO_PICKUP", pose=[1, 2, 0], job="U", t=1.1), 1.1)
    assert book2.claims["U"] == "robot1"
    # After pickup, cheaper Claim cannot steal
    book.ingest(
        Intent("robot1", "DRIVING", [], "TO_DROPOFF", pose=[1, 2, 0], job="U", picked=True, t=5.0),
        5.0,
    )
    book.ingest(Claim("robot3", "U", cost=1.0), 6.0)
    assert book.claims["U"] == "robot1"


def test_owner_reporting_no_job_releases_unpicked_claim():
    book = AuctionState(silence_s=2.0)
    book.ingest(Task("Tz", "STORES", "QC_LAB", "routine", 0.0), 0.0)
    book.ingest(Claim("robot1", "Tz", cost=1.0), 1.0)
    book.ingest(Intent("robot1", "IDLE", [], "IDLE", pose=[0, 0, 0], job=None, t=1.5), 1.5)
    book.ingest(Intent("robot1", "IDLE", [], "IDLE", pose=[0, 0, 0], job=None, t=3.5), 3.5)
    assert "Tz" not in book.claims


def test_claim_clears_other_bids():
    book = AuctionState(bid_window_s=1.0)
    for tid, pu in (("T1", "STORES"), ("T2", "TOOL_CRIB")):
        book.ingest(Task(tid, pu, "X", "routine", 0.0), 0.0)
        book.ingest(Bid("robot1", tid, 1.0), 0.1)
        book.ingest(Bid("robot2", tid, 5.0 if tid == "T1" else 2.0), 0.1)
    book.tick(1.2)
    book.ingest(Claim("robot1", "T1", cost=1.0), 1.3)
    assert "robot1" not in book.bids.get("T2", {})
    assert book.tick(1.4)[0].get("T2") == "robot2"


def test_double_claim_race_and_bid_window_restart():
    book = AuctionState()
    book.ingest(Task("Tx", "A", "B", "urgent", 0.0), 0.0)
    book.ingest(Bid("robot2", "Tx", 4.5), 0.1)
    book.ingest(Bid("robot3", "Tx", 5.2), 0.1)
    book.ingest(Claim("robot3", "Tx", cost=5.2), 1.2)
    book.ingest(Claim("robot2", "Tx", cost=4.5), 1.21)
    assert book.claims["Tx"] == "robot2"
    book = AuctionState(bid_window_s=1.0)
    book.ingest(Task("Ty", "A", "B", "routine", 0.0), 0.0)
    book.ingest(Bid("robot1", "Ty", 3.0), 5.0)
    assert "Ty" not in book.tick(5.5)[0]
    assert book.tick(6.1)[0].get("Ty") == "robot1"


def test_blocked_s_grows_across_repeated_updates():
    since = None
    for t in np.arange(0.0, 2.6, 0.25):
        since = update_blocked_since("BLOCKED", since, t)
    assert blocked_s_from(since, 2.5) >= 2.0
    since = update_blocked_since("DRIVING", since, 2.6)
    assert since is None


def test_live_intent_preserves_route_and_blocked_s():
    intent = Intent(
        "robot1",
        "BLOCKED",
        [[1.0, 2.0], [1.5, 2.0]],
        "TO_PICKUP",
        pose=[1.0, 2.0, 0.0],
        blocked_s=2.5,
        t=10.0,
    )
    view = intent_to_view(intent, now=10.1, silence_s=2.5, backup_fresh_s=0.85)
    assert view.blocked_s == 2.5 and view.route == [(1.0, 2.0), (1.5, 2.0)]
    # Mid-age: still active for traffic, but backup freshness is false.
    view2 = intent_to_view(intent, now=11.0, silence_s=2.5, backup_fresh_s=0.85)
    assert view2.active and view2.fresh is False


def test_wait_and_backup_republish_cadence():
    wait = {"cmd": "wait", "because": "robot1", "rule": "give way"}
    sent, last, pubs = {}, -math.inf, []
    for t in [i * 0.25 for i in range(21)]:
        if should_republish_traffic(wait, sent, last, t):
            pubs.append(t)
            sent, last = dict(wait), t
    assert pubs[0] == 0.0 and all(b - a <= 1.0 + 1e-9 for a, b in zip(pubs, pubs[1:]))
    bak = {"cmd": "go", "because": None, "rule": None, "backup_id": "x", "backup_granted": True}
    sent, last, pubs = {}, -math.inf, []
    for t in [i * 0.05 for i in range(30)]:
        if should_republish_traffic(bak, sent, last, t):
            pubs.append(t)
            sent, last = dict(bak), t
    assert len(pubs) >= 5 and all(b - a <= 0.25 + 1e-9 for a, b in zip(pubs, pubs[1:]))


def test_backup_owner_reset_and_keep_branch():
    rules = TrafficRules(hall())
    rules.backup_owner = ("robot2", "id2")
    rules.cmd = {}
    # Stale waiting request → drop
    reset_stale_backup_owner(
        rules,
        {
            "robot2": Intent(
                "robot2",
                "RECOVERING",
                [],
                "TO_PICKUP",
                recovery={"phase": "waiting", "id": "id2"},
                t=0,
            )
        },
        "robot3",
    )
    assert rules.backup_owner is None
    rules.backup_owner = ("robot2", "id2")
    reset_stale_backup_owner(
        rules,
        {
            "robot2": Intent(
                "robot2",
                "RECOVERING",
                [],
                "TO_PICKUP",
                recovery={"phase": "backing", "id": "id2"},
                t=0,
            )
        },
        "robot3",
    )
    assert rules.backup_owner == ("robot2", "id2")
    rules.backup_owner = ("robot1", "id1")
    rules.cmd = {"robot1": {"backup_granted": True}}
    reset_stale_backup_owner(rules, {}, "robot1")
    assert rules.backup_owner == ("robot1", "id1")


def test_stale_intent_idle_and_publisher():
    intent = Intent(
        "robot3",
        "IDLE",
        [],
        "UNLOADING",
        pose=[5.0, 2.0, 0.0],
        job_priority="routine",
        stopped=True,
        t=0.0,
    )
    view = intent_to_view(intent, now=10.0, silence_s=2.5, backup_fresh_s=0.85)
    assert view.fleet_state == "IDLE" and not view.stopped
    intents = {
        "robot1": Intent("robot1", "IDLE", [], "IDLE", t=1.0),
        "robot2": Intent("robot2", "IDLE", [], "IDLE", t=10.0),
    }
    assert state_publisher_name(["robot1", "robot2", "robot3"], intents, 10.0, 2.5) == "robot2"


def test_auction_winner_tie():
    assert auction_winner({"robot2": 3.0, "robot1": 3.0}) == "robot1"
