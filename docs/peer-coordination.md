# Peer coordination

Start with `ros2 launch factory_bot demo.launch.py coordination:=peer`
(`coordination` defaults to `central`). Each robot runs one `peer` node on
`/swarm`; there is no `fleet_manager` or `traffic_manager`. Allocation is a
first-price auction. Traffic uses the same `TrafficRules` as central mode,
evaluated locally from broadcast Intents. One peer (lowest name with a fresh
Intent within `peer_silence_s`, default 2.5 s) publishes `/fleet/state`.

## Messages (`/swarm` JSON)

| type | fields |
|------|--------|
| Task | id, pickup, dropoff, priority, created |
| Bid | robot, task, cost |
| Claim | robot, task, cost |
| Intent | robot, nav_state, route, fleet_state, pose, job_priority, blocked_s, stopped, recovery, traffic_hold, target, job, picked, t |
| Yield | robot, other, rule, spot |
| Done | robot, task, state (`DELIVERED`/`FAILED`/`RELEASED`), attempts |

Delivery requests use `/delivery_request` JSON with `pickup`, `dropoff`,
`priority` (`routine` or `urgent`), and preferably `uid` or `id` (without either,
identical requests cannot be told apart and merge).

## Auction

Idle peers bid cost-to-pickup on waiting tasks (urgent before routine; at most
one robot heading to a given pickup at a time). After a 1 s bid window the
lowest cost wins (name tie-break). The winner must Claim within 3 s; bids from
robots silent longer than `peer_silence_s` are dropped and the next bidder
gets a fresh claim deadline. Intent.job repairs a lost Claim; Intent.picked
keeps loaded cargo with its owner. A claim owner silent for `peer_silence_s`
(and not yet picked) is re-auctioned. Owner Intents that keep reporting no job
release an unpicked claim (repairs a lost Done(RELEASED)).

## Traffic

Each peer builds `RobotView`s from Intents (at `intent_hz`, default 4 Hz) and
calls `TrafficRules.update`. Wait commands re-publish every 1 s; messages with
`backup_id` / `backup_hold` every 0.25 s.

## Limits

- All peers must be running before jobs are sent; a peer that starts late or
  restarts does not learn earlier tasks.
- If a peer process dies its robot is treated as parked and backup manoeuvres
  of the others are refused until it returns.
- Clearance at junctions is decided by the same traffic rules as central mode.
- Emergency calls (`/emergency_call`) are handled only in central mode; peer
  mode logs a warning and ignores them.
